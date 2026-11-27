# Reducing Racial Disparities in Hospital Readmission Prediction

EECS 6320 (Fairness and Biases) group project — Ngoc Dang Khoa Bui, Mohammad Amin Karami, Komeil Yahyazadeh, Fereshteh Forghani.

We compare four debiasing methods (reweighting, Just Train Twice, adversarial debiasing, equalized-odds post-processing) for 30-day readmission prediction among diabetic patients on the UCI *Diabetes 130-US Hospitals* dataset. The repository so far covers the data audit, four baseline models and their bias analysis across race and age (stage 1), and the second debiasing method, adversarial debiasing (notebook 05).

## Layout

```
Project/
├── data/raw/                 diabetic_data.csv + IDS_mapping.csv (UCI)
├── notebooks/
│   ├── 01_setup_and_data_audit.ipynb            data audit by race, age and sex
│   ├── 02_baselines_eo_gap_race_and_age.ipynb   preprocessing, split, four baselines, EO gap across race and age
│   ├── 04_jtt.ipynb                             Just Train Twice on the four baselines: grid, selection and freeze on validation, test
│   └── 05_adversarial_debiasing.ipynb            adversarial debiasing against the MLP: λ sweep, selection, test, ten-split robustness
├── plans/probe/              scripts used to check the baseline while planning the method notebooks (logistic regression only)
├── report/baseline_report.tex   one-page report on the baselines and the bias analysis
├── report/adversarial_charts.py makes figures/slides/ from notebook 02's gap table and results/adversarial/
├── results/                  CSV tables written by the notebooks (not tracked)
├── figures/                  PNG figures written by the notebooks (not tracked)
│   └── slides/               slide charts for the baseline and adversarial results (tracked)
├── src/common.py             shared preprocessing, baselines and evaluation for the method notebooks
├── src/jtt_models.py         notebook 02's random forest, XGBoost and MLP with training weights, for notebook 04
└── requirements.txt
```

`02_baselines_eo_gap_race_and_age.ipynb` is self-contained: it reads `data/raw/`, does the preprocessing and the patient-level split, trains the models, and writes its tables to `results/eo_gap_race_age/` and its figure to `figures/baselines_eo_gap_race_age.png`.

`04_jtt.ipynb` applies Just Train Twice to all four baselines of notebook 02 (logistic regression, random forest, XGBoost and MLP) with one procedure. It takes its data, split, logistic regression, MLP baseline and evaluation from `src/common.py`, and the random forest, XGBoost and a weighted copy of the MLP from `src/jtt_models.py`. For each model it freezes the selected configurations in `results/jtt/<model>/frozen.json` before any test metric of a JTT model is computed, then evaluates them on the test set. It writes its tables to `results/jtt/<model>/` and `results/jtt/summary_test.csv`, and its figures to `figures/jtt_*.png`.

`05_adversarial_debiasing.ipynb` uses `src/common.py` and writes to `results/adversarial/` and `figures/adversarial_*.png`. It takes about 25 minutes on CPU (two PyTorch threads), most of it the λ sweep and the ten-split robustness check. Its test sections run only when `RUN_TEST = True` is set in the setup cell. Numbers differ slightly between CPUs, so a rerun on another machine can freeze a different configuration. The committed outputs come from a cloud workstation. On another machine the stage-C check at the end of section 4 can stop the notebook by design; section 1 explains what to change. The comparison notebook should use the result files of the committed run rather than a rerun.

## Setup

```bash
conda create -n fairness python=3.11
conda activate fairness
pip install -r requirements.txt
python -m ipykernel install --user --name fairness --display-name "Python 3 (fairness)"
```

Linux without conda: `uv` gives the same environment. Install the CPU build of PyTorch first, so the requirements install does not pull the CUDA libraries:

```bash
uv venv --python 3.11 .venv
source .venv/bin/activate
uv pip install torch --index-url https://download.pytorch.org/whl/cpu
uv pip install -r requirements.txt
python -c "import torch; print(torch.__version__)"   # must end in +cpu
python -m ipykernel install --user --name fairness --display-name "Python 3 (fairness)"
```

On Linux, XGBoost 3 also installs `nvidia-nccl-cu12`, which a CPU-only machine does not use. To skip it, install the requirements without the `xgboost` line, then run `uv pip install --no-deps xgboost`.

macOS only: XGBoost needs an OpenMP runtime, and loading a second copy next to PyTorch's crashes the kernel. Link PyTorch's copy into the env instead of installing `libomp`:

```bash
ln -s "$CONDA_PREFIX/lib/python3.11/site-packages/torch/lib/libomp.dylib" "$CONDA_PREFIX/lib/libomp.dylib"
```

Run a notebook from the `notebooks/` folder, or execute it from the command line:

```bash
cd notebooks
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.kernel_name=fairness 02_baselines_eo_gap_race_and_age.ipynb
```

The baseline notebook takes about one minute. Notebook 04 takes 20–35 minutes on an Apple M5 CPU, most of it the random-forest and XGBoost grids, so add `--ExecutePreprocessor.timeout=-1` when you run it from the command line.

## Shared module

`src/common.py` holds notebook 02's preprocessing, split, logistic regression and MLP, and the evaluation every method notebook uses: `evaluate` (overall and per-group metrics with recall, false-alarm and equalized-odds gaps), `select` (the validation selection rule), `Bootstrap` (patient-level intervals and paired differences) and `permutation_test`. Notebook 02 is unchanged.

```python
import sys, pathlib
ROOT = pathlib.Path.cwd().parent if pathlib.Path.cwd().name == "notebooks" else pathlib.Path.cwd()
sys.path.insert(0, str(ROOT))
from src.common import load_data, fit_logreg, budget_threshold, evaluate

data = load_data()                       # split seed 0, the split of notebook 02
p = fit_logreg(data)                     # scores for train, val and test
row, by_group = evaluate(data, "test", p["test"], budget_threshold(p["val"]))
```

To check that a machine reproduces notebook 02, run `python -m src.common` from the project root (about 10 s). Add `--mlp` to include the MLP, which needs PyTorch (about 1 min).

## Conventions

| Item | Value |
|------|-------|
| Target | `y = 1` if `readmitted == "<30"`, else 0 (11 % positive) |
| Sensitive attributes | race: Caucasian, AfricanAmerican, Hispanic, Asian, Other · age: `<30`, `30-59`, `>=60` |
| Exclusions | `discharge_disposition_id` ∈ {11, 13, 14, 19, 20, 21} (death/hospice); 3 rows with unknown sex; 2,273 rows with missing race → 97,108 encounters, 68,166 patients |
| Dropped columns | `encounter_id`, `patient_nbr`, `weight`, `payer_code`, `medical_specialty` |
| Features | 133 after encoding; ICD-9 codes grouped into 9 categories; race is never a model input |
| Split | 70 / 10 / 20 by `patient_nbr`, stratified by race, fixed (`SPLIT_SEED = 0`) |
| Seeds | 0–4 for model training; results are mean ± std |
| Operating point | a patient is flagged when the score is in the top 20 % (threshold from the validation set); a 0.5 threshold flags under 0.5 % of patients |
| Bias metric | equal-opportunity (EO) gap = max − min TPR over the groups, with a permutation test of the group labels |

## Baseline results

Test set: 19,545 encounters, 2,200 positives. Mean ± std over five seeds.

| Model | AUROC | TPR | EO gap, race (5 groups) | EO gap, age (3 groups) |
|---|---|---|---|---|
| Logistic regression | 0.664 | 0.393 | 0.122 ± 0.000 | 0.343 ± 0.000 |
| Random forest | 0.676 | 0.403 | 0.214 ± 0.012 | 0.397 ± 0.016 |
| XGBoost | 0.676 | 0.401 | 0.175 ± 0.014 | 0.376 ± 0.027 |
| MLP (2 × 64) | 0.674 | 0.411 | 0.175 ± 0.072 | 0.345 ± 0.011 |

- **Age:** every model catches 69–77 % of the readmissions of patients under 30 but only 35–42 % of those aged 30 and over. The gap is far above chance (permutation p < 0.001).
- **Race:** the gap is driven by the Hispanic, Asian and Other groups (35, 16 and 23 test positives) and is not distinguishable from chance (p = 0.43–0.82). Caucasian and African-American patients have nearly the same TPR (0.40 vs 0.37–0.42).

## Just Train Twice results

Notebook 04, split seed 0, all four baselines of notebook 02. JTT refits a model with weight λ on the training encounters its baseline gets wrong at threshold τ; neither stage uses group labels. For each model, one configuration per target was selected on validation from a 3 × 8 grid (seeds 0–4 for the random forest, XGBoost and the MLP) and frozen before the test set was used. The gap compared is the equalized-odds gap (the larger of the recall gap and the false-alarm gap) between the two groups of each attribute with at least 200 validation positives: Caucasian vs African-American for race, `30-59` vs `>=60` for age.

Test set, JTT minus the matched baseline: paired patient-level bootstrap with 1,000 resamples (for the seeded models, the gap is averaged over seeds 0–4 within each resample), 95 % intervals. A reduction is claimed only if the whole interval is below zero. For the random forest, the interval against `control_w1` (the forest fitted with every weight equal to 1) must be below zero as well. τ: `tau_05` = 0.5, `tau_top20` = the baseline's top-20 % threshold, `tau_ba` = its best-balanced-accuracy threshold.

| Model | Target | Frozen configuration | Baseline gap | JTT gap | Difference [95 % CI] | Claimed | Seeds with a smaller gap | Cost: balanced accuracy [95 % CI] |
|---|---|---|---|---|---|---|---|---|
| Logistic regression | race | `tau_ba`, λ = 1.1 | 0.030 | 0.024 | −0.006 [−0.016, +0.009] | no | one fit | −0.0010 [−0.0037, +0.0017] |
| | age | `tau_ba`, λ = 1.25 | 0.083 | 0.066 | −0.018 [−0.025, −0.012] | **yes** | one fit | −0.0008 [−0.0053, +0.0034] |
| Random forest | race | `tau_top20`, λ = 1.1 | 0.012 | 0.008 | −0.004 [−0.024, +0.024] | no | 5 of 5 | −0.0014 [−0.0045, +0.0018] |
| | age | `tau_05`, λ = 20 | 0.048 | 0.056 | +0.007 [−0.026, +0.027] | no | 0 of 5 | −0.0068 [−0.0126, −0.0007] |
| XGBoost | race | `tau_top20`, λ = 1.25 | 0.011 | 0.014 | +0.002 [−0.016, +0.016] | no | 2 of 5 | −0.0015 [−0.0057, +0.0026] |
| | age | `tau_top20`, λ = 1.1 | 0.051 | 0.058 | +0.007 [+0.004, +0.012] | no | 0 of 5 | +0.0004 [−0.0017, +0.0024] |
| MLP | race | `tau_05`, λ = 1.1 | 0.021 | 0.018 | −0.003 [−0.011, +0.008] | no | 3 of 5 | −0.0011 [−0.0032, +0.0012] |
| | age | `tau_top20`, λ = 1.25 | 0.051 | 0.055 | +0.004 [−0.012, +0.010] | no | 2 of 5 | −0.0039 [−0.0075, −0.0001] |

- **Claimed:** one of the eight comparisons, the logistic regression's age gap. It narrows from both sides: the `30-59` false-alarm rate rises from 0.132 to 0.143 and the `>=60` rate falls from 0.215 to 0.209.
- **Not claimed:** every race comparison, and the age comparisons of the random forest, XGBoost and the MLP. XGBoost's JTT-age widened its age gap: the interval lies wholly above zero, and the gap is larger than the baseline's in all five seeds. Against `control_w1`, the random forest's differences are −0.003 [−0.024, +0.025] for race and +0.005 [−0.023, +0.025] for age.
- **Validation gains that did not carry over to test:** on validation, the seeded models' age gap was a recall gap, with `30-59` ahead by 0.07–0.09, and the frozen configurations narrowed it. On test, the two groups' recall differs by at most 0.022 and the gap is a false-alarm gap of about 0.05.
- **Cost:** for six of the eight configurations, balanced accuracy changes by less than 0.002 and the interval contains zero. The random forest's and the MLP's JTT-age cost 0.0068 and 0.0039, with intervals below zero.
- **Race:** the five-group race gaps stay at chance level for every model (equalized-odds permutation p ≥ 0.28).

These results come from one split. The ten-split robustness check and the final findings are still to come. `figures/jtt_test_summary.png` shows the eight comparisons.

## Progress

- [x] Environment and data
- [x] Data audit (`notebooks/01_setup_and_data_audit.ipynb`)
- [x] Preprocessing, patient-level split, four baselines and bias analysis (`notebooks/02_baselines_eo_gap_race_and_age.ipynb`)
- [x] One-page baseline report (`report/baseline_report.tex`)
- [ ] Debiasing methods
  - [ ] Reweighting
  - [x] Just Train Twice (`notebooks/04_jtt.ipynb`); ten-split robustness and final findings still to come
  - [x] Adversarial debiasing (`notebooks/05_adversarial_debiasing.ipynb`)
  - [ ] Equalized-odds post-processing

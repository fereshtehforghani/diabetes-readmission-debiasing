# Reducing Racial Disparities in Hospital Readmission Prediction

EECS 6320 (Fairness and Biases) group project — Ngoc Dang Khoa Bui, Mohammad Amin Karami, Komeil Yahyazadeh, Fereshteh Forghani.

We compare four debiasing methods (reweighting, Just Train Twice, adversarial debiasing, equalized-odds post-processing) for 30-day readmission prediction among diabetic patients on the UCI *Diabetes 130-US Hospitals* dataset. Stage 1 (this repository so far) covers the data audit, four baseline models and their bias analysis across race and age.

## Layout

```
Project/
├── data/raw/                 diabetic_data.csv + IDS_mapping.csv (UCI)
├── notebooks/
│   ├── 01_setup_and_data_audit.ipynb            data audit by race, age and sex
│   ├── 02_baselines_eo_gap_race_and_age.ipynb   preprocessing, split, four baselines, EO gap across race and age
│   └── 04_jtt.ipynb                             Just Train Twice on the logistic regression, configurations frozen on validation
├── plans/probe/              scripts used to check the baseline while planning the method notebooks (logistic regression only)
├── report/baseline_report.tex   one-page report on the baselines and the bias analysis
├── results/                  CSV tables written by the notebooks (not tracked)
├── figures/                  PNG figures written by the notebooks (not tracked)
├── src/common.py             shared preprocessing, baselines and evaluation for the method notebooks
└── requirements.txt
```

`02_baselines_eo_gap_race_and_age.ipynb` is self-contained: it reads `data/raw/`, does the preprocessing and the patient-level split, trains the models, and writes its tables to `results/eo_gap_race_age/` and its figure to `figures/baselines_eo_gap_race_age.png`.

`04_jtt.ipynb` takes its data, split, baseline and evaluation from `src/common.py`. It freezes the selected configurations in `results/jtt/frozen.json` before any test metric of a JTT model is computed, and writes its tables to `results/jtt/` and its figures to `figures/jtt_*.png`.

## Setup

```bash
conda create -n fairness python=3.11
conda activate fairness
pip install -r requirements.txt
python -m ipykernel install --user --name fairness --display-name "Python 3 (fairness)"
```

macOS only: XGBoost needs an OpenMP runtime, and loading a second copy next to PyTorch's crashes the kernel. Link PyTorch's copy into the env instead of installing `libomp`:

```bash
ln -s "$CONDA_PREFIX/lib/python3.11/site-packages/torch/lib/libomp.dylib" "$CONDA_PREFIX/lib/libomp.dylib"
```

Run a notebook from the `notebooks/` folder, or execute it from the command line:

```bash
cd notebooks
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.kernel_name=fairness 02_baselines_eo_gap_race_and_age.ipynb
```

The baseline notebook takes about one minute, notebook 04 about 20 seconds.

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

Notebook 04, logistic regression, split seed 0. JTT refits the model with weight λ on the training encounters the baseline gets wrong at threshold τ; neither stage uses group labels. One configuration per target was selected on validation from a 3 × 8 grid and frozen before the test set was used: **JTT-race** (τ = 0.107, the baseline's best-balanced-accuracy threshold, λ = 1.1) and **JTT-age** (same τ, λ = 1.25). The gap compared is the equalized-odds gap (larger of the recall and false-alarm gaps) between the two groups of each attribute with at least 200 validation positives.

Test set, JTT minus baseline, paired patient-level bootstrap (1,000 resamples), 95 % intervals:

| Comparison | Baseline | JTT | Difference |
|---|---|---|---|
| JTT-age: gap `30-59` vs `>=60` | 0.083 | 0.066 | −0.018 [−0.025, −0.012] |
| JTT-race: gap Caucasian vs African-American | 0.030 | 0.024 | −0.006 [−0.016, +0.009] |
| JTT-age: balanced accuracy | 0.602 | 0.602 | −0.001 [−0.005, +0.003] |
| JTT-race: balanced accuracy | 0.602 | 0.601 | −0.001 [−0.004, +0.002] |

- **Age:** the whole interval is below zero, so JTT-age reduces the `30-59` vs `>=60` gap. It narrows from both sides: the `30-59` false-alarm rate rises from 0.132 to 0.143 and the `>=60` rate falls from 0.215 to 0.209. The three-group age gap barely moves (0.343 to 0.330), because it is set by the under-30 recall of 0.689, the same for all models.
- **Race:** the interval contains zero, so no reduction is claimed.
- **Cost:** the paired differences in recall, false-alarm rate and balanced accuracy all have intervals that contain zero.

## Progress

- [x] Environment and data
- [x] Data audit (`notebooks/01_setup_and_data_audit.ipynb`)
- [x] Preprocessing, patient-level split, four baselines and bias analysis (`notebooks/02_baselines_eo_gap_race_and_age.ipynb`)
- [x] One-page baseline report (`report/baseline_report.tex`)
- [ ] Debiasing methods
  - [ ] Reweighting
  - [x] Just Train Twice (`notebooks/04_jtt.ipynb`); split robustness (6.6) and findings (6.7) still to come
  - [ ] Adversarial debiasing
  - [ ] Equalized-odds post-processing

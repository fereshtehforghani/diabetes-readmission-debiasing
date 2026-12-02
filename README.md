# Reducing Racial Disparities in Hospital Readmission Prediction

EECS 6320 (Fairness and Biases) group project — Ngoc Dang Khoa Bui, Mohammad Amin Karami, Komeil Yahyazadeh, Fereshteh Forghani.

We compare four debiasing methods (reweighting, Just Train Twice, adversarial debiasing, equalized-odds post-processing) for 30-day readmission prediction among diabetic patients on the UCI *Diabetes 130-US Hospitals* dataset. The repository so far covers the data audit, four baseline models and their bias analysis across race and age (stage 1), and the first debiasing method, adversarial debiasing: on the MLP (notebook 05), and on logistic regression and XGBoost (notebook 05b).

## Layout

```
Project/
├── data/raw/                 diabetic_data.csv + IDS_mapping.csv (UCI)
├── notebooks/
│   ├── 01_setup_and_data_audit.ipynb            data audit by race, age and sex
│   ├── 02_baselines_eo_gap_race_and_age.ipynb   preprocessing, split, four baselines, EO gap across race and age
│   ├── 05_adversarial_debiasing.ipynb            adversarial debiasing against the MLP: λ sweep, selection, test, ten-split robustness
│   └── 05b_adversarial_logreg_xgboost.ipynb      the same method on logistic regression and XGBoost, and a four-model summary
├── notebooks_final/          the final baselines: real training data, max-F1 threshold
│   ├── 01_setup_and_data_audit.ipynb
│   ├── 02_baselines_max_f1_threshold.ipynb              the four baselines with the max-F1 threshold
│   ├── 03_eo_postprocessing_max_f1_baselines.ipynb      equalized-odds post-processing; its setup cell starts every method notebook
│   ├── 04_eo_postprocessing_max_f1_two_thresholds.ipynb
│   └── 07_adversarial_max_f1_baselines.ipynb            adversarial debiasing on these baselines
├── notebooks_final_SMOTE/    the same four baselines with SMOTE run on all partitions
│   ├── 02_baselines_smote_max_f1_threshold.ipynb
│   ├── 03_eo_postprocessing_smote_max_f1_baselines.ipynb
│   └── 07_adversarial_smote_max_f1_baselines.ipynb      adversarial debiasing on these baselines, also scored on the real test rows
├── plans/probe/              scripts used to check the baseline while planning the method notebooks (logistic regression only)
├── report/baseline_report.tex   one-page report on the baselines and the bias analysis
├── report/adversarial_charts.py makes figures/slides/ from notebook 02's gap table, results/adversarial/ and results/adversarial_logreg_xgboost/
├── results/                  CSV tables written by the notebooks (not tracked)
├── figures/                  PNG figures written by the notebooks (not tracked)
│   └── slides/               slide charts for the baseline and adversarial results (tracked)
├── src/common.py             shared preprocessing, baselines and evaluation for the method notebooks
├── src/eo_postprocessing.py  data, split, baselines and metrics of the final notebooks (imported as eo)
├── src/adversarial_final.py  the adversarial training of the notebooks 07
└── requirements.txt
```

`02_baselines_eo_gap_race_and_age.ipynb` is self-contained: it reads `data/raw/`, does the preprocessing and the patient-level split, trains the models, and writes its tables to `results/eo_gap_race_age/` and its figure to `figures/baselines_eo_gap_race_age.png`.

`05_adversarial_debiasing.ipynb` uses `src/common.py` and writes to `results/adversarial/` and `figures/adversarial_*.png`. It takes about 25 minutes on CPU (two PyTorch threads), most of it the λ sweep and the ten-split robustness check. Its test sections run only when `RUN_TEST = True` is set in the setup cell. Numbers differ slightly between CPUs, so a rerun on another machine can freeze a different configuration. The committed outputs come from a cloud workstation. On another machine the stage-C check at the end of section 4 can stop the notebook by design; section 1 explains what to change. The comparison notebook should use the result files of the committed run rather than a rerun.

`05b_adversarial_logreg_xgboost.ipynb` uses `src/common.py`, writes to `results/adversarial_logreg_xgboost/` and `figures/adversarial_logreg_xgboost_*.png`, and reads notebook 05's `results/adversarial/` for the four-model summary in section 10. Run notebook 05 first. The full run takes about 2 h 25 min on a cloud workstation with 8 vCPUs (two PyTorch threads, four XGBoost threads); the sections up to the freeze take about 2 h 15 min, most of it the XGBoost sweep. As in notebook 05, the test sections run only when `RUN_TEST = True`. Numbers differ slightly between CPUs, and the stage-C check in section 4 stops the notebook if the control rule picks a different setting. To check the code path quickly, set `NB05B_SMOKE=1`. This runs a reduced grid, uses validation in place of test, and writes to `..._smoke` paths. Its numbers are not results.

`notebooks_final/07_adversarial_max_f1_baselines.ipynb` and `notebooks_final_SMOTE/07_adversarial_smote_max_f1_baselines.ipynb` run adversarial debiasing on the final baselines, with the same code apart from the setup cell. That cell is the setup cell of notebook 03 in each folder, so the data, split and baselines come from `src/eo_postprocessing.py`; the adversarial training comes from `src/adversarial_final.py`. The notebooks write to `results/adversarial_max_f1/` and `results/adversarial_smote_all_partitions_max_f1/`, and to `figures/` with the same names as prefixes. `METHOD_MODELS` in the setup cell lists the models with an adversarial version.
* **Freeze, then test.** The test sections run only with `RUN_TEST = True`. Run a notebook first with `RUN_TEST = False`: it freezes the choices in `frozen.json` and keeps a copy of it and of `val_grid.csv`. Then set `RUN_TEST = True` and run it again; it stops before reading the test set unless both files are byte-identical to the freeze run.
* **Run time** on a cloud workstation with 8 vCPUs (two PyTorch threads): about 25 minutes per run in `notebooks_final` with the MLP and logistic regression, and about 1 hour in the SMOTE folder with the MLP alone (120,340 training rows).
* **Machines.** Numbers differ slightly between CPUs, and so does logistic regression, because `eo.fit_logreg` stops before it converges (section 0 of the notebooks).
* **Smoke mode.** `NB07_SMOKE=1` runs one seed and two values of λ, uses validation in place of test and writes to `..._smoke` paths in a few minutes. Its numbers are not results.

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

The baseline notebook takes about one minute.

## Shared module

`src/common.py` holds notebook 02's preprocessing, split and four baselines (`fit_logreg`, `fit_rf`, `fit_xgb`, `fit_mlp`), and the evaluation every method notebook uses: `evaluate` (overall and per-group metrics with recall, false-alarm and equalized-odds gaps), `select` (the validation selection rule), `Bootstrap` (patient-level intervals and paired differences) and `permutation_test`. Since 27 Nov it uses notebook 02's balanced split (`split_patients_balanced`, copied unchanged); see *Balanced split* below.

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
| Features | 136 after encoding; ICD-9 codes grouped into 9 categories; race is never a model input |
| Split | 70 / 10 / 20 by `patient_nbr`, balanced so that every race and age group has the same share and the same readmission rate in the three sets; fixed (`SPLIT_SEED = 0`). See *Balanced split* below |
| Seeds | 0–4 for model training; results are mean ± std |
| Operating point | a patient is flagged when the score is in the top 20 % (threshold from the validation set); a 0.5 threshold flags under 0.5 % of patients |
| Bias metric | equal-opportunity (EO) gap = max − min TPR over the groups, with a permutation test of the group labels |

## Balanced split (notebook 02, updated Nov 27)

Notebook 02 used to split patients 70 / 10 / 20 stratified by race only. That kept the group sizes equal across the sets but not the outcomes: the readmission rate of patients under 30 was 9.5 % in train, 11.7 % in validation and 16.2 % in test (three patients with 57 readmissions all fell into the test set), and the validation set had 1 Asian and 10 Hispanic readmissions.

Notebook 02 now balances the split on race, age group and readmission (`split_patients_balanced` in its data cell): patients are grouped by race × age group, sorted by their number of readmissions and handed out in random blocks of 7 train / 1 validation / 2 test; of 300 such random draws the one whose sets agree best on readmissions per group is kept. The split uses the outcome and the groups, never a model. Readmission rate per group (%):

| Group | Train | Validation | Test |
|---|---|---|---|
| Caucasian | 11.5 | 11.5 | 11.6 |
| African-American | 11.5 | 11.6 | 11.3 |
| Hispanic | 10.5 | 9.7 | 11.0 |
| Asian | 10.9 | 9.7 | 8.9 |
| Other | 9.8 | 10.1 | 9.5 |
| Under 30 | 11.2 | 11.4 | 11.2 |
| 30–59 | 10.3 | 10.4 | 10.3 |
| 60 and over | 12.0 | 11.9 | 12.0 |

**`src/common.py` uses this split since 27 Nov.** `load_data()` calls notebook 02's `split_patients_balanced`, copied unchanged, and `python -m src.common` checks the result against notebook 02's numbers on the balanced split. Notebook 05 (MLP) is rerun on it. Notebook 05b (logistic regression and XGBoost) and its committed results are still on the earlier split, and so is any branch that has not merged this change: a method notebook that calls `load_data()` gets the balanced split once it does.

## Baseline results

Balanced split. Test set: 19,410 encounters, 2,222 positives. Mean ± std over five seeds.

| Model | AUROC | TPR | EO gap, race (5 groups) | EO gap, age (3 groups) |
|---|---|---|---|---|
| Logistic regression | 0.656 | 0.373 | 0.185 ± 0.000 | 0.123 ± 0.000 |
| Random forest | 0.669 | 0.382 | 0.393 ± 0.011 | 0.270 ± 0.012 |
| XGBoost | 0.668 | 0.380 | 0.298 ± 0.043 | 0.284 ± 0.011 |
| MLP | 0.667 | 0.379 | 0.339 ± 0.029 | 0.247 ± 0.056 |

- **Age:** the models catch 49–64 % of the readmissions of patients under 30 but 35–43 % of those aged 30 and over. For random forest, XGBoost and the MLP the gap is above chance in every seed (permutation p ≤ 0.03); for logistic regression it is not (p = 0.16).
- **Race:** the gap is driven by the Hispanic and Other groups (45 and 27 test positives) and is not clearly above chance (2 of 20 runs reach p < 0.05). Caucasian and African-American patients have nearly the same TPR (0.38 vs 0.36–0.40).

Earlier split, for reference (what notebook 05b's committed results use): EO gap 0.122 / 0.214 / 0.175 / 0.175 for race and 0.343 / 0.397 / 0.376 / 0.345 for age (logistic regression / random forest / XGBoost / MLP).

## Progress

- [x] Environment and data
- [x] Data audit (`notebooks/01_setup_and_data_audit.ipynb`)
- [x] Preprocessing, patient-level split, four baselines and bias analysis (`notebooks/02_baselines_eo_gap_race_and_age.ipynb`)
- [x] One-page baseline report (`report/baseline_report.tex`)
- [x] Adversarial debiasing (`notebooks/05_adversarial_debiasing.ipynb`; logistic regression and XGBoost in `notebooks/05b_adversarial_logreg_xgboost.ipynb`)
- [x] Adversarial debiasing on the final baselines: MLP and logistic regression (`notebooks_final/07_adversarial_max_f1_baselines.ipynb`), MLP on the SMOTE baselines (`notebooks_final_SMOTE/07_adversarial_smote_max_f1_baselines.ipynb`)
- [ ] Debiasing methods: reweighting, Just Train Twice, equalized-odds post-processing

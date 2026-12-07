# Debiasing Hospital Readmission Prediction

A comparison of pre-, in- and post-processing methods. EECS 6320 (Fairness and Biases) group project, York University, Fall 2026.

**Group:** Fereshteh Forghani, Komeil Yahyazadeh, Mohammad Amin Karami, Ngoc Dang Khoa Bui.

We predict 30-day readmission of diabetic patients on the UCI *Diabetes 130-US Hospitals, 1999–2008* dataset, measure how the error rates of four baseline models differ across race and age groups, and compare four debiasing methods:

| Stage | Method | Notebook | Owner |
|---|---|---|---|
| Pre-processing | Reweighting (Kamiran and Calders, 2012) | 05 | Ngoc Dang Khoa Bui |
| In-processing | Just Train Twice (Liu et al., 2021) | 06 | Mohammad Amin Karami |
| In-processing | Adversarial debiasing (Zhang, Lemoine and Mitchell, 2018) | 07 | Komeil Yahyazadeh |
| Post-processing | Equalized-odds post-processing (Hardt, Price and Srebro, 2016) | 03, 04 | Fereshteh Forghani |

Dataset: <https://archive.ics.uci.edu/dataset/296/diabetes+130-us+hospitals+for+years+1999-2008>

## Layout

```
├── data/raw/                 diabetic_data.csv and IDS_mapping.csv (UCI)
├── notebooks_final_SMOTE/
│   ├── 01_setup_and_data_audit.ipynb                          data audit by race, age and sex
│   ├── 02_baselines_max_f1_threshold.ipynb                    the four baselines without SMOTE (the first baseline table of the presentation)
│   ├── 02_baselines_smote_max_f1_threshold.ipynb              preprocessing, split, SMOTE, four baselines, bias analysis
│   ├── 03_eo_postprocessing_smote_max_f1_baselines.ipynb      equalized-odds post-processing, one threshold per group
│   ├── 04_eo_postprocessing_smote_max_f1_two_thresholds.ipynb the same with up to two thresholds per group
│   ├── 05_reweighting_smote_max_f1_baselines.ipynb            reweighting
│   ├── 06_jtt_smote_max_f1_baselines.ipynb                    Just Train Twice
│   └── 07_adversarial_smote_max_f1_baselines.ipynb            adversarial debiasing (MLP, logistic regression, XGBoost)
├── src/
│   ├── eo_postprocessing.py  data, split, baselines, metrics and the post-processing linear program (imported as eo)
│   └── adversarial_final.py  adversarial training used by notebook 07
├── figures/slides/           the charts shown in the presentation
└── requirements.txt
```

The notebooks are committed with their outputs, so the results can be read without running anything. When run, they write their tables to `results/` and their figures to `figures/`; neither is tracked.

The notebooks compare their results with a version of the same pipeline without SMOTE, which they call `notebooks_final`. Of that version only the baseline notebook, `02_baselines_max_f1_threshold.ipynb`, is in this repository; for the methods, the numbers needed for the comparison are quoted in the notebooks.

## Setup

```bash
conda create -n fairness python=3.11
conda activate fairness
pip install -r requirements.txt
python -m ipykernel install --user --name fairness --display-name "Python 3 (fairness)"
```

macOS only: XGBoost needs an OpenMP runtime, and loading a second copy next to PyTorch's crashes the kernel. Link PyTorch's copy into the environment instead of installing `libomp`:

```bash
ln -s "$CONDA_PREFIX/lib/python3.11/site-packages/torch/lib/libomp.dylib" "$CONDA_PREFIX/lib/libomp.dylib"
```

Linux without a GPU: install the CPU build of PyTorch first (`pip install torch --index-url https://download.pytorch.org/whl/cpu`), then the requirements.

## Running

Open a notebook from `notebooks_final_SMOTE/`, or execute it from the command line:

```bash
cd notebooks_final_SMOTE
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.kernel_name=fairness 02_baselines_smote_max_f1_threshold.ipynb
```

Every notebook is self-contained: it reads `data/raw/`, rebuilds the split and the baselines, and does not need the output of another notebook.

Notebook 07 runs in two steps. With `RUN_TEST = False` it chooses its settings on the validation set and freezes them in `frozen.json`; with `RUN_TEST = True` it reads the test set, and stops if the frozen files have changed. A run takes about 2 h 15 min on 8 CPU cores. `NB07_SMOKE=1` runs a small version in a few minutes to check the code; its numbers are not results.

## Experimental setup

| Item | Value |
|------|-------|
| Target | `y = 1` if `readmitted == "<30"`, else 0 (11 % positive) |
| Sensitive attributes | race: Caucasian, African-American, Hispanic, Asian, Other · age: under 30, 30–59, 60 and over |
| Exclusions | discharge to death or hospice, unknown sex, missing race → 97,108 encounters, 68,166 patients |
| Dropped columns | `encounter_id`, `patient_nbr`, `weight`, `payer_code`, `medical_specialty` |
| Features | 136 after encoding; ICD-9 codes grouped into 9 categories; race is never a model input |
| Split | 70 / 10 / 20 by patient, balanced on race, age group and readmission rate |
| Class balance | SMOTE (5 nearest neighbours) until both classes have the same size |
| Models | logistic regression, random forest, XGBoost, MLP; five seeds, results are means |
| Decision threshold | the one that maximizes F1 on the validation set |
| Fairness metrics | equalized-odds gap: largest difference in FNR or FPR between two groups · equal-opportunity gap: largest difference in TPR |
| Limits on every method | balanced accuracy at most 0.02 below the baseline, no group's recall more than 0.05 below it (validation) |

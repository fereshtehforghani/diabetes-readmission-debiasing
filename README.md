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

**SMOTE is applied to all rows before the split**, following papers that report F1 above 0.9 on this dataset. The test set therefore contains synthetic rows (15,022 of 34,432) built mostly from training patients, and its scores are inflated. Every notebook also reports its results on the 19,410 real test rows.

## Results

Baselines without SMOTE, test set (mean over five seeds). Always predicting "not readmitted" would give 0.89 accuracy:

| Model | Accuracy | F1 | Precision | Recall | AUROC |
|---|---|---|---|---|---|
| Logistic regression | 0.752 | 0.270 | 0.203 | 0.401 | 0.656 |
| Random forest | 0.725 | 0.285 | 0.203 | 0.478 | 0.669 |
| XGBoost | 0.722 | 0.281 | 0.201 | 0.475 | 0.668 |
| MLP | 0.728 | 0.279 | 0.201 | 0.460 | 0.667 |

Baselines with SMOTE, test set (mean over five seeds); every result below uses these:

| Model | Accuracy | F1 | Precision | Recall | AUROC | F1 on real test rows |
|---|---|---|---|---|---|---|
| Logistic regression | 0.594 | 0.689 | 0.559 | 0.899 | 0.677 | 0.231 |
| Random forest | 0.925 | 0.921 | 0.972 | 0.875 | 0.962 | 0.193 |
| XGBoost | 0.935 | 0.931 | 0.995 | 0.874 | 0.957 | 0.071 |
| MLP | 0.842 | 0.841 | 0.852 | 0.829 | 0.920 | 0.282 |

Only logistic regression has a large gap (race 0.15, age 0.28); the other models start at 0.07 or less. Equalized-odds gap of logistic regression on the test set, baseline → debiased:

| Method | Race gap | Age gap |
|---|---|---|
| Reweighting | 0.15 → 0.14 | 0.28 → 0.04 |
| Just Train Twice | 0.15 → 0.09 | 0.28 → 0.12 |
| Adversarial debiasing | 0.13 → 0.08 | 0.28 → 0.06 |
| Equalized-odds post-processing (one threshold) | 0.15 → 0.11 | 0.28 → 0.07 |

- **Age:** every method shrinks the gap. The gap is in false positives, and several methods close it by raising the false alarms of younger patients to the level of the oldest group.
- **Race:** no method closes the gap; the best result is 0.08. Post-processing fails on the small race groups, whose thresholds are fitted on few validation patients.
- **Tree models:** Just Train Twice and post-processing reach small gaps on random forest and XGBoost partly by flagging almost no real patients.
- **Cost:** accuracy changes by at most 0.02. The cost is in who gets flagged.

## Limitations

- Small groups: Asian patients are 0.6 % of encounters and patients under 30 are 2.5 %, so their gaps are noisy.
- SMOTE before the split leaks training information into the test set; the results on real test rows are the ones that describe actual patients.
- The records are from US hospitals in 1999–2008, with five recorded race labels and ten-year age bands.
- The label is a return to hospital within 30 days, not need for care, and there is no income or social data.

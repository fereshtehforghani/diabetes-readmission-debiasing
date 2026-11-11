# Reducing Racial Disparities in Hospital Readmission Prediction

EECS 6320 (Fairness and Biases) group project — Ngoc Dang Khoa Bui, Mohammad Amin Karami, Komeil Yahyazadeh, Fereshteh Forghani.

We compare four debiasing methods (reweighting, Just Train Twice, adversarial debiasing, equalized-odds post-processing) for 30-day readmission prediction among diabetic patients, measuring equalized-odds gaps across all five race groups in the data (Caucasian, African-American, Hispanic, Asian, Other). See the two proposal PDFs in this folder for the full plan.

## Layout

```
Project/
├── data/raw/                 diabetic_data.csv + IDS_mapping.csv (UCI, downloaded by notebook 01)
├── data/processed/           created by notebook 02: fixed patient-level splits, fitted preprocessing
├── notebooks/
│   ├── 01_setup_and_data_audit.ipynb      Stage 1 — data audit (done)
│   ├── 02_preprocessing_and_splits.ipynb  Stage 1 — exclusions, ICD-9 grouping, encoding, 70/10/20 split
│   ├── 03_baselines.ipynb                 Stage 1 — LR + MLP baselines, shared evaluation code
│   └── 04–07_<method>.ipynb               Stage 2 — one notebook per member
├── results/audit/            CSV tables produced by notebook 01
├── figures/                  PNG figures
└── requirements.txt
```

## Setup

Local (conda):

```bash
conda create -n fairness python=3.11
conda activate fairness
pip install -r requirements.txt
python -m ipykernel install --user --name fairness --display-name "Python 3 (fairness)"
```

Colab: open a notebook and run the first cell; it installs the missing packages and downloads the data.

Run notebooks from the `notebooks/` folder (or the project root); the first cell finds the project root automatically.

## Shared conventions (fixed in notebook 01, reused everywhere)

| Item | Value |
|------|-------|
| Target | `y = 1` if `readmitted == "<30"`, else 0 |
| Primary sensitive attribute | `race` ∈ {Caucasian, AfricanAmerican, Hispanic, Asian, Other}; all five groups compared. Gaps reported as worst-case (max − min over groups) and pairwise vs Caucasian (reference) |
| Secondary attributes | `age_group` (<60 / ≥60), `gender` |
| Exclusions | `discharge_disposition_id` ∈ {11, 13, 14, 19, 20, 21} (death/hospice); 3 rows with unknown sex; 2,273 rows with missing race |
| Dropped columns | `encounter_id`, `patient_nbr` (IDs), `weight`, `payer_code`, `medical_specialty` |
| Split | 70 / 10 / 20 by `patient_nbr`, stratified by race so small groups appear in val/test |
| Seeds | 0, 1, 2, 3, 4 — report mean ± std |
| Race in model inputs | never (baseline = fairness through unawareness); race is passed to methods and to the evaluation function as a separate array |

## Stage 1 progress

- [x] Environment, data download, shared constants
- [x] Data audit (`results/audit/`, `figures/audit_*.png`)
- [ ] Preprocessing and patient-level splits
- [ ] Baselines (logistic regression, MLP) and shared evaluation code

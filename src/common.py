"""Shared data, baselines and evaluation for the method notebooks.

The preprocessing, split, four baselines, top-20 % threshold, bootstrap and
permutation test are lifted from notebooks/02_baselines_eo_gap_race_and_age.ipynb, which
stays unchanged. Additions: the split seed is an argument, group labels and patient ids are
kept for all three splits, `fit_logreg` takes sample weights, `fit_mlp` returns the model at
its best epoch, `fit_xgb` returns the fitted model, and `evaluate` / `select` / `Bootstrap` give
every notebook the same metrics, selection rule and intervals.

    import sys, pathlib
    ROOT = pathlib.Path.cwd().parent if pathlib.Path.cwd().name == "notebooks" else pathlib.Path.cwd()
    sys.path.insert(0, str(ROOT))
    from src.common import load_data, fit_logreg, budget_threshold, evaluate

    data = load_data()                                   # split seed 0, the project's split
    p = fit_logreg(data)                                 # {"train": scores, "val": ..., "test": ...}
    row, by_group = evaluate(data, "test", p["test"], budget_threshold(p["val"]))

Check this machine against notebook 02:  python -m src.common   (add --mlp to include the MLP)
"""
from __future__ import annotations

import copy
import functools
import pathlib
import warnings
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = pathlib.Path(__file__).resolve().parents[1]
DATA_RAW, RESULTS, FIGURES = ROOT / "data" / "raw", ROOT / "results", ROOT / "figures"

SEEDS = [0, 1, 2, 3, 4]
SPLIT = {"train": 0.70, "val": 0.10, "test": 0.20}
SPLIT_SEED = 0
RACE_GROUPS = ["Caucasian", "AfricanAmerican", "Hispanic", "Asian", "Other"]
AGE_GROUPS = ["<30", "30-59", ">=60"]
SEX_GROUPS = ["Female", "Male"]
ATTRIBUTES = {"race": RACE_GROUPS, "age": AGE_GROUPS, "sex": SEX_GROUPS}
RACE2 = ["Caucasian", "AfricanAmerican"]               # the two focal race groups of the Project Plan
DEATH_HOSPICE_DISPOSITIONS = [11, 13, 14, 19, 20, 21]
BUDGET = 0.20                                          # flag the top 20 % of scores
N_BOOT, BOOT_SEED, N_PERM, PERM_SEED = 1000, 12345, 2000, 2026
MIN_SEL_POSITIVES = 200                                # a group guides selection only with this many validation positives
LIMITS = {"max_bal_acc_drop": 0.01, "max_recall_drop": 0.05}   # relative to the matched baseline, on validation
COMMON_COLS = ["method", "target", "config", "seed", "split"]  # first columns of every results CSV

# ----------------------------------------------------------------------------- preprocessing (notebook 02)
NUM_COLS = ["age_mid", "time_in_hospital", "num_lab_procedures", "num_procedures", "num_medications",
            "number_outpatient", "number_emergency", "number_inpatient", "number_diagnoses"]
BIN_COLS = ["gender_male", "change_any", "diabetes_med"]
ID_CAT, DIAG, LAB = ["admission_type_id", "discharge_disposition_id", "admission_source_id"], ["diag_1", "diag_2", "diag_3"], ["max_glu_serum", "A1Cresult"]


def icd9_group(code):
    # ICD-9 code -> one of 9 groups (Strack et al. 2014); missing -> Unknown
    if pd.isna(code):
        return "Unknown"
    s = str(code)
    if s[0] in "VE":
        return "Other"
    n = int(float(s))
    if n == 250:                         return "Diabetes"
    if 390 <= n <= 459 or n == 785:      return "Circulatory"
    if 460 <= n <= 519 or n == 786:      return "Respiratory"
    if 520 <= n <= 579 or n == 787:      return "Digestive"
    if 800 <= n <= 999:                  return "Injury"
    if 710 <= n <= 739:                  return "Musculoskeletal"
    if 580 <= n <= 629 or n == 788:      return "Genitourinary"
    if 140 <= n <= 239:                  return "Neoplasms"
    return "Other"


@functools.lru_cache(maxsize=2)
def _cohort_and_features(data_raw: str):
    """Cohort and unencoded features; independent of the split, so cached across load_data calls."""
    df = pd.read_csv(pathlib.Path(data_raw) / "diabetic_data.csv", na_values=["?"], low_memory=False)
    df["y"] = (df["readmitted"] == "<30").astype(int)
    df["race_group"] = df["race"].where(df["race"].isin(RACE_GROUPS))
    df["age_lower"] = df["age"].str.extract(r"\[(\d+)-")[0].astype(int)
    df["age_band"] = np.where(df["age_lower"] < 30, "<30", np.where(df["age_lower"] < 60, "30-59", ">=60"))
    excl = (df["discharge_disposition_id"].isin(DEATH_HOSPICE_DISPOSITIONS) | (df["gender"] == "Unknown/Invalid") | df["race_group"].isna())
    cohort = df[~excl].reset_index(drop=True)

    not_meds = {"encounter_id", "patient_nbr", "race", "gender", "age", "weight", "payer_code", "medical_specialty", "time_in_hospital",
                "num_lab_procedures", "num_procedures", "num_medications", "number_outpatient", "number_emergency", "number_inpatient",
                "number_diagnoses", "change", "diabetesMed", "readmitted", "y", "race_group", "age_lower", "age_band", *ID_CAT, *DIAG, *LAB}
    med_cols = [c for c in df.columns if c not in not_meds]
    feat = pd.DataFrame(index=cohort.index)
    feat["age_mid"] = cohort["age_lower"] + 5
    for c in NUM_COLS[1:]:
        feat[c] = cohort[c]
    feat["gender_male"] = (cohort["gender"] == "Male").astype(int)
    feat["change_any"] = (cohort["change"] == "Ch").astype(int)
    feat["diabetes_med"] = (cohort["diabetesMed"] == "Yes").astype(int)
    for c in ID_CAT:
        feat[c] = cohort[c].astype(int).astype(str)
    for c in DIAG:
        feat[c] = cohort[c].map(icd9_group)
    for c in LAB:
        feat[c] = cohort[c].fillna("NotMeasured").astype(str)
    for c in med_cols:
        feat[c] = cohort[c].astype(str)
    return cohort, feat, ID_CAT + DIAG + LAB + med_cols


@dataclass
class Data:
    split_seed: int
    X: dict            # split -> float32 feature matrix
    y: dict            # split -> 0/1 labels
    groups: dict       # split -> DataFrame with columns race, age, sex (one row per encounter)
    patient: dict      # split -> patient_nbr per encounter
    features: list
    sel_groups: dict   # attribute -> groups that guide selection (>= MIN_SEL_POSITIVES validation positives)

    def codes(self, split, attribute):
        """Integer group codes in the order of ATTRIBUTES[attribute], e.g. as adversary targets."""
        return pd.Categorical(self.groups[split][attribute], categories=ATTRIBUTES[attribute]).codes.astype(np.int64)


# Notebook 02's split function (commit 4fd4ebd), copied unchanged.
def split_patients_balanced(cohort, group_cols, seed, n_candidates=300, pattern=("train",) * 7 + ("val",) + ("test",) * 2):
    pat = cohort.groupby("patient_nbr").agg(n_enc=("y", "size"), n_pos=("y", "sum"))
    pat["stratum"] = cohort.groupby("patient_nbr")[group_cols].first().astype(str).agg("|".join, axis=1)   # race x age group of the patient
    pat_of_row = cohort["patient_nbr"].to_numpy()
    names = sorted(set(pattern)); frac = np.array([pattern.count(n) / len(pattern) for n in names]); pattern = np.array(pattern)
    cells = [(cohort[c].to_numpy() == g) & (cohort["y"].to_numpy() == k) for c in group_cols for g in sorted(cohort[c].unique()) for k in (0, 1)]
    strata = [grp for _, grp in pat.groupby("stratum", sort=True)]
    rng = np.random.default_rng(seed); best, best_score = None, np.inf
    for _ in range(n_candidates):
        assigned = pd.Series(index=pat.index, dtype=object)
        for grp in strata:
            # patients sorted by number of readmissions, then every block of 10 is handed out at random as 7 / 1 / 2
            order = grp.iloc[rng.permutation(len(grp))].sort_values(["n_pos", "n_enc"], ascending=False, kind="stable").index
            assigned[order] = np.concatenate([rng.permutation(pattern) for _ in range(len(order) // len(pattern) + 1)])[:len(order)]
        split = assigned.reindex(pat_of_row).to_numpy()
        score = 0.0                                               # how far the counts per group and outcome are from 70 / 10 / 20 %
        for cell in cells:
            got = np.array([(cell & (split == n)).sum() for n in names]); want = frac * cell.sum()
            score += ((got - want) ** 2 / np.maximum(want, 1)).sum()
        if score < best_score:
            best, best_score = split, score                       # keep the best-balanced of the random draws
    return best


def load_data(split_seed: int = SPLIT_SEED, sel_groups: dict | None = None, data_raw=DATA_RAW) -> Data:
    """Patient-level 70/10/20 split balanced on race, age group and readmission (notebook 02's split_patients_balanced),
    encoders fit on train. split_seed=0 is notebook 02's split. sel_groups defaults to the groups with
    >= MIN_SEL_POSITIVES validation positives; pass the split-seed-0 groups to keep them fixed in robustness runs on
    other splits."""
    cohort, feat, cat_cols = _cohort_and_features(str(data_raw))
    split = split_patients_balanced(cohort, ["race_group", "age_band"], split_seed)
    idx = {s: np.flatnonzero(split == s) for s in ("train", "val", "test")}

    ohe = OneHotEncoder(min_frequency=100, handle_unknown="infrequent_if_exist", sparse_output=False).fit(feat.iloc[idx["train"]][cat_cols])
    scaler = StandardScaler().fit(feat.iloc[idx["train"]][NUM_COLS])
    def encode(rows):
        f = feat.iloc[rows]
        return np.hstack([scaler.transform(f[NUM_COLS]), f[BIN_COLS].to_numpy(float), ohe.transform(f[cat_cols])]).astype(np.float32)
    X = {s: encode(idx[s]) for s in idx}
    features = NUM_COLS + BIN_COLS + list(ohe.get_feature_names_out(cat_cols))
    keep = X["train"].std(axis=0) > 0
    X = {s: X[s][:, keep] for s in X}; features = [f for f, k in zip(features, keep) if k]
    assert not any("race" in f.lower() for f in features)                          # race is never an input

    rows = {s: cohort.iloc[idx[s]].reset_index(drop=True) for s in idx}
    y = {s: r["y"].to_numpy() for s, r in rows.items()}
    groups = {s: pd.DataFrame({"race": r["race_group"].to_numpy(dtype=object), "age": r["age_band"].to_numpy(dtype=object),
                               "sex": r["gender"].to_numpy(dtype=object)}) for s, r in rows.items()}
    patient = {s: r["patient_nbr"].to_numpy() for s, r in rows.items()}
    if sel_groups is None:
        sel_groups = {}
        for a, order in ATTRIBUTES.items():
            n_pos = groups["val"][a][y["val"] == 1].value_counts()
            sel_groups[a] = [g for g in order if n_pos.get(g, 0) >= MIN_SEL_POSITIVES]
            if len(sel_groups[a]) < 2:
                warnings.warn(f"split_seed={split_seed}: fewer than two {a} groups have {MIN_SEL_POSITIVES} validation positives; sel_gap_{a} is NaN")
    return Data(split_seed, X, y, groups, patient, features, {a: list(g) for a, g in sel_groups.items()})


# ----------------------------------------------------------------------------- baselines (notebook 02)
def fit_logreg(data: Data, sample_weight=None, C: float = 1.0, return_model: bool = False):
    """Notebook 02's logistic regression (L2, C = 1). Returns scores for train, val and test (and the model)."""
    m = LogisticRegression(C=C, max_iter=3000).fit(data.X["train"], data.y["train"], sample_weight=sample_weight)
    scores = {s: m.predict_proba(data.X[s])[:, 1] for s in data.X}
    return (scores, m) if return_model else scores


def fit_mlp(data: Data, seed: int, max_epochs: int = 40, patience: int = 6, batch: int = 256):
    """Notebook 02's MLP (2 x 64 ReLU, Adam, early stopping on validation loss).
    Returns (scores, model): scores for train, val and test from the weights of the best validation epoch, and the
    model with those weights loaded (model.best_epoch). PyTorch is imported here only."""
    import torch
    import torch.nn as nn
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(seed); gen = torch.Generator().manual_seed(seed)
    Xtr, ytr = torch.tensor(data.X["train"]), torch.tensor(data.y["train"], dtype=torch.float32).unsqueeze(1)
    Xva, yva = torch.tensor(data.X["val"]), torch.tensor(data.y["val"], dtype=torch.float32).unsqueeze(1)
    model = nn.Sequential(nn.Linear(Xtr.shape[1], 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 1))
    criterion = nn.BCEWithLogitsLoss(); optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    best = dict(loss=np.inf)
    for epoch in range(1, max_epochs + 1):
        model.train(); perm = torch.randperm(len(Xtr), generator=gen)
        for i in range(0, len(Xtr), batch):
            b = perm[i:i + batch]
            optimizer.zero_grad(); loss = criterion(model(Xtr[b]), ytr[b]); loss.backward(); optimizer.step()
        model.eval()
        with torch.no_grad():
            val_loss = criterion(model(Xva), yva).item()
        if val_loss < best["loss"] - 1e-5:
            best = dict(loss=val_loss, epoch=epoch, state=copy.deepcopy(model.state_dict()))
        elif epoch - best["epoch"] >= patience:
            break
    model.load_state_dict(best["state"]); model.eval(); model.best_epoch = best["epoch"]
    with torch.no_grad():
        scores = {s: torch.sigmoid(model(torch.tensor(data.X[s]))).squeeze(1).numpy() for s in data.X}
    return scores, model


def fit_xgb(data: Data, seed: int, n_jobs: int = 4):
    """Notebook 02's XGBoost (depth-4 trees, learning rate 0.03, early stopping on validation log-loss).
    Returns (scores, model): scores for train, val and test from the best iteration, and the fitted XGBClassifier
    (model.best_iteration). xgboost is imported here only."""
    from xgboost import XGBClassifier
    m = XGBClassifier(n_estimators=3000, learning_rate=0.03, max_depth=4, subsample=0.8, colsample_bytree=0.8, min_child_weight=5,
                      tree_method="hist", eval_metric="logloss", early_stopping_rounds=100, random_state=seed, n_jobs=n_jobs)
    m.fit(data.X["train"], data.y["train"], eval_set=[(data.X["val"], data.y["val"])], verbose=False)
    return {s: m.predict_proba(data.X[s])[:, 1] for s in data.X}, m


def fit_rf(data: Data, seed: int, n_jobs: int = -1):
    """Notebook 02's random forest (500 trees, at least 25 rows per leaf). Returns scores for train, val and test."""
    from sklearn.ensemble import RandomForestClassifier
    m = RandomForestClassifier(n_estimators=500, min_samples_leaf=25, max_features="sqrt", n_jobs=n_jobs, random_state=seed)
    m.fit(data.X["train"], data.y["train"])
    return {s: m.predict_proba(data.X[s])[:, 1] for s in data.X}


def budget_threshold(val_scores, budget: float = BUDGET) -> float:
    # score above which the top 20 % of the VALIDATION set lies
    return float(np.quantile(val_scores, 1 - budget))


def tpr(y_true, y_pred, mask):
    # True positive rate within the rows selected by `mask` (Homework 1)
    pos = mask & (y_true == 1)
    return y_pred[pos].mean() if pos.sum() > 0 else float("nan")


# ----------------------------------------------------------------------------- evaluation
def _gap(values) -> float:
    v = np.asarray(values, float); v = v[~np.isnan(v)]
    return float(v.max() - v.min()) if len(v) >= 2 else float("nan")


def _eqodds(tpr_gap, fpr_gap) -> float:
    v = [x for x in (tpr_gap, fpr_gap) if not np.isnan(x)]
    return float(max(v)) if v else float("nan")


def _decisions(scores, threshold, decisions):
    if decisions is not None:
        return np.asarray(decisions, float)
    if scores is None or threshold is None:
        raise ValueError("pass scores and threshold, or decisions")
    return (np.asarray(scores) > threshold).astype(float)          # strict, as in notebook 02


def evaluate(data: Data, split: str, scores=None, threshold=None, decisions=None):
    """Metrics of one model on one split. Flags score > threshold, or takes `decisions` directly: 0/1, or expected
    decisions in [0, 1] for a randomized rule (AUROC and PR-AUC still need scores).
    Returns (row, by_group): row is a flat dict (overall metrics, three gaps per attribute, race2 gaps, sel_gap per
    attribute, TPR_<attr>_<group> and FPR_<attr>_<group>); by_group has n, n_pos, n_neg, share_flagged, TPR, FPR, FNR."""
    y = data.y[split]; d = _decisions(scores, threshold, decisions)
    row = dict(n=int(len(y)), n_pos=int(y.sum()),
               AUROC=float(roc_auc_score(y, scores)) if scores is not None else float("nan"),
               PR_AUC=float(average_precision_score(y, scores)) if scores is not None else float("nan"),
               share_flagged=float(d.mean()), TPR=float(d[y == 1].mean()), FPR=float(d[y == 0].mean()))
    row["bal_acc"] = 0.5 * (row["TPR"] + 1 - row["FPR"])
    tables = []
    for a, order in ATTRIBUTES.items():
        g = data.groups[split][a].to_numpy()
        recs = []
        for k in order:
            m = g == k; pos, neg = m & (y == 1), m & (y == 0)
            recs.append(dict(attribute=a, group=k, n=int(m.sum()), n_pos=int(pos.sum()), n_neg=int(neg.sum()),
                             share_flagged=float(d[m].mean()) if m.any() else np.nan,
                             TPR=float(d[pos].mean()) if pos.any() else np.nan, FPR=float(d[neg].mean()) if neg.any() else np.nan))
        t = pd.DataFrame(recs).set_index("group"); t["FNR"] = 1 - t["TPR"]
        tables.append(t)
        subsets = {a: order, f"sel_{a}": data.sel_groups[a]} | ({"race2": RACE2} if a == "race" else {})
        for name, sub in subsets.items():
            tg, fg = _gap(t.loc[sub, "TPR"]), _gap(t.loc[sub, "FPR"])
            if name.startswith("sel_"):
                row[f"sel_gap_{a}"] = _eqodds(tg, fg)
            else:
                row[f"{name}_tpr_gap"], row[f"{name}_fpr_gap"], row[f"{name}_eqodds_gap"] = tg, fg, _eqodds(tg, fg)
        for k in order:
            row[f"TPR_{a}_{k}"], row[f"FPR_{a}_{k}"] = float(t.loc[k, "TPR"]), float(t.loc[k, "FPR"])
    by_group = pd.concat(tables).reset_index().set_index(["attribute", "group"])
    return row, by_group


def select(val_table: pd.DataFrame, target: str, data: Data, baseline: str = "baseline", strength: str | None = None,
           limits: dict = LIMITS, tie: float = 0.005) -> dict:
    """Selection rule on validation. val_table: one row per config (and seed) with a 'config' column and the
    columns of evaluate(); rows are averaged over seeds per config. A config is eligible when its balanced accuracy
    and the recall of every selection group (all attributes) stay within `limits` of the baseline and its AUROC is
    not <= 0.5. The eligible config with the smallest sel_gap_<target> wins; configs within `tie` of it go to the
    smallest `strength` (e.g. the weight). If none is eligible or none beats the baseline, the baseline is carried
    forward. Returns a JSON-ready dict for frozen.json."""
    gap = f"sel_gap_{target}"
    mean = val_table.groupby("config", sort=False)[list(val_table.select_dtypes("number").columns)].mean()
    if baseline not in mean.index:
        raise KeyError(f"baseline config {baseline!r} not in val_table")
    base = mean.loc[baseline]
    recall_cols = [f"TPR_{a}_{g}" for a, gs in data.sel_groups.items() for g in gs]
    ok = (mean["bal_acc"] >= base["bal_acc"] - limits["max_bal_acc_drop"] - 1e-12) & ~(mean["AUROC"] <= 0.5)
    for c in recall_cols:
        ok &= mean[c] >= base[c] - limits["max_recall_drop"] - 1e-12
    cand = mean[ok & (mean.index != baseline)]
    cols = [gap, "bal_acc", "AUROC", *recall_cols]
    out = dict(target=target, baseline=baseline, selection_groups=data.sel_groups[target], limit_recall_columns=recall_cols,
               limits=dict(limits), tie=tie, n_configs=int(len(mean) - 1), n_within_limits=int(len(cand)),
               baseline_val={c: float(base[c]) for c in cols})
    if len(cand) == 0 or cand[gap].min() >= base[gap]:
        why = "no configuration within the limits" if len(cand) == 0 else "no configuration within the limits has a smaller gap than the baseline"
        return out | dict(selected=None, frozen_config=baseline, reason=why)
    near = cand[cand[gap] <= cand[gap].min() + tie]
    pick = near[strength].idxmin() if strength is not None else near[gap].idxmin()
    return out | dict(selected=pick, frozen_config=pick, reason=f"smallest {gap} within the limits",
                      selected_val={c: float(mean.loc[pick, c]) for c in cols})


class Bootstrap:
    """Patient-level bootstrap of notebook 02: n_boot resamples of the patients of one split (seed 12345), so the
    repeat encounters of a patient stay together. Decisions may be 0/1 or expected decisions in [0, 1]."""

    def __init__(self, data: Data, split: str = "test", n_boot: int = N_BOOT, seed: int = BOOT_SEED):
        self.data, self.split, self.y = data, split, data.y[split]
        codes, _ = pd.factorize(data.patient[split])
        n_pat = codes.max() + 1
        self.W = np.random.default_rng(seed).multinomial(n_pat, np.full(n_pat, 1 / n_pat), size=n_boot)[:, codes].astype(np.float32)

    def _rates(self, decisions, attribute, groups, W):
        g = self.data.groups[self.split][attribute].to_numpy(); groups = ATTRIBUTES[attribute] if groups is None else groups
        P = np.stack([(g == k) & (self.y == 1) for k in groups], 1).astype(np.float32)
        N = np.stack([(g == k) & (self.y == 0) for k in groups], 1).astype(np.float32)
        d = np.asarray(decisions, np.float32)[:, None]
        with np.errstate(invalid="ignore", divide="ignore"):
            return (W @ (P * d)) / (W @ P), (W @ (N * d)) / (W @ N)

    def gaps(self, decisions, attribute, groups=None, W=None):
        """tpr_gap, fpr_gap and eqodds_gap for each resample (arrays of length n_boot)."""
        t, f = self._rates(decisions, attribute, groups, self.W if W is None else W)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            tg, fg = np.nanmax(t, 1) - np.nanmin(t, 1), np.nanmax(f, 1) - np.nanmin(f, 1)
        return {"tpr_gap": tg, "fpr_gap": fg, "eqodds_gap": np.fmax(tg, fg)}

    def interval(self, decisions, attribute, groups=None, level: float = 0.95):
        """Percentile intervals of each group's TPR and FPR, and of the three gaps."""
        q = [50 * (1 - level), 50 * (1 + level)]
        t, f = self._rates(decisions, attribute, groups, self.W)
        table = pd.DataFrame(index=pd.Index(ATTRIBUTES[attribute] if groups is None else groups, name="group"))
        table["TPR_lo"], table["TPR_hi"] = np.nanpercentile(t, q, axis=0)
        table["FPR_lo"], table["FPR_hi"] = np.nanpercentile(f, q, axis=0)
        gaps = {k: tuple(float(x) for x in np.nanpercentile(v, q)) for k, v in self.gaps(decisions, attribute, groups).items()}
        return table, gaps

    def paired(self, method, baseline, attribute, gap: str = "eqodds_gap", groups=None, level: float = 0.95) -> dict:
        """Gap of the method minus gap of the baseline, resample by resample. `method` and `baseline` are one decision
        array each, or a list of arrays (one per seed); the gap is averaged over seeds within each resample.
        A reduction is claimed only when the whole interval is below zero."""
        ones = np.ones((1, len(self.y)), np.float32)
        def mean_gap(ds, W):
            ds = [ds] if np.ndim(ds) == 1 else list(ds)
            return np.mean([self.gaps(d, attribute, groups, W)[gap] for d in ds], axis=0)
        diff = mean_gap(method, self.W) - mean_gap(baseline, self.W)
        lo, hi = np.nanpercentile(diff, [50 * (1 - level), 50 * (1 + level)])
        point = float((mean_gap(method, ones) - mean_gap(baseline, ones))[0])
        return dict(attribute=attribute, groups=list(ATTRIBUTES[attribute] if groups is None else groups), gap=gap, diff=point,
                    lo=float(lo), hi=float(hi), share_below_zero=float(np.mean(diff < 0)), reduction=bool(hi < 0))


def permutation_test(data: Data, split: str, decisions, attribute: str, gap: str = "tpr_gap", n_perm: int = N_PERM, seed: int = PERM_SEED) -> dict:
    """Notebook 02's shuffled-label test: group labels shuffled across the patients of the split (one label per
    patient) n_perm times. Returns the observed gap, the chance median and 95th percentile, and the p-value."""
    y, d, order = data.y[split], np.asarray(decisions, float), ATTRIBUTES[attribute]
    pat_codes, _ = pd.factorize(data.patient[split])
    codes = pd.Categorical(data.groups[split][attribute], categories=order).codes.astype(np.int64)
    first = pd.Series(codes).groupby(pat_codes).first().to_numpy()       # one label per patient for the shuffles
    pos, neg, k = y == 1, y == 0, len(order)
    def gap_of(c):
        with np.errstate(invalid="ignore", divide="ignore"):
            t = np.bincount(c[pos], weights=d[pos], minlength=k) / np.bincount(c[pos], minlength=k)
            f = np.bincount(c[neg], weights=d[neg], minlength=k) / np.bincount(c[neg], minlength=k)
        tg, fg = _gap(t), _gap(f)
        return {"tpr_gap": tg, "fpr_gap": fg, "eqodds_gap": _eqodds(tg, fg)}[gap]
    rng = np.random.default_rng(seed)
    null = np.array([gap_of(rng.permutation(first)[pat_codes]) for _ in range(n_perm)])
    observed = gap_of(codes)                                              # each encounter's own label, as in notebook 02
    return dict(attribute=attribute, gap=gap, observed=observed, chance_median=float(np.median(null)),
                chance_95th=float(np.percentile(null, 95)), p_value=float(np.mean(null >= observed)))


# ----------------------------------------------------------------------------- self-check against notebook 02
def _self_check(mlp: bool = False) -> bool:
    import time
    t0, checks = time.time(), []
    def check(name, value, expected, tol):
        checks.append((name, float(value), expected, tol, abs(float(value) - expected) <= tol))
    # Expected values: notebook 02 at commit 4fd4ebd (balanced split), as printed in its outputs. Counts must match
    # exactly; rates get the earlier tolerances, since another CPU can move a borderline patient across the threshold.
    data = load_data()
    for s, n in (("train", 67982), ("val", 9716), ("test", 19410)):
        check(f"{s} rows", data.X[s].shape[0], n, 0)
    check("feature columns", data.X["test"].shape[1], 136, 0)
    for a, counts in (("race", {"Caucasian": 1714, "AfricanAmerican": 425, "Hispanic": 45, "Asian": 11, "Other": 27}),
                      ("age", {"<30": 55, "30-59": 613, ">=60": 1554})):
        pos = data.groups["test"][a][data.y["test"] == 1].value_counts()
        for g, n in counts.items():
            check(f"test positives {g}", pos.get(g, 0), n, 0)
    p = fit_logreg(data); thr = budget_threshold(p["val"])
    row, _ = evaluate(data, "test", p["test"], thr)
    for name, key, exp, tol in [("test AUROC", "AUROC", 0.6563, 0.001), ("test recall", "TPR", 0.3731, 0.005),
                                ("test false-alarm rate", "FPR", 0.1784, 0.005),
                                ("test recall Caucasian", "TPR_race_Caucasian", 0.376, 0.01), ("test recall AfricanAmerican", "TPR_race_AfricanAmerican", 0.362, 0.01),
                                ("test recall <30", "TPR_age_<30", 0.491, 0.02), ("test recall 30-59", "TPR_age_30-59", 0.375, 0.02),
                                ("test recall >=60", "TPR_age_>=60", 0.368, 0.02)]:
        check(name, row[key], exp, tol)
    check("share of test scores > 0.5", np.mean(p["test"] > 0.5), 0.0049, 0.001)
    check("max |weights=1 - unweighted| score", np.abs(fit_logreg(data, sample_weight=np.ones(len(data.y["train"])))["test"] - p["test"]).max(), 0, 1e-6)
    d = (p["test"] > thr).astype(float)
    race_perm, age_perm = permutation_test(data, "test", d, "race"), permutation_test(data, "test", d, "age")
    check("race chance median (nb02 0.1932)", race_perm["chance_median"], 0.1932, 0.01)
    check("age permutation p-value (nb02 0.161)", age_perm["p_value"], 0.161, 0.03)
    check("split seed 1 loads (test rows)", load_data(split_seed=1).X["test"].shape[0] > 19000, 1, 0)
    print("selection groups:", data.sel_groups)
    if mlp:
        res = []
        for s in SEEDS:
            sc, _ = fit_mlp(data, s); r, _ = evaluate(data, "test", sc["test"], budget_threshold(sc["val"])); res.append(r)
        check("MLP mean test AUROC (nb02 0.6668)", np.mean([r["AUROC"] for r in res]), 0.6668, 0.003)
        check("MLP mean test recall (nb02 0.3786)", np.mean([r["TPR"] for r in res]), 0.3786, 0.015)
        check("MLP same seed twice, max |diff|", np.abs(fit_mlp(data, 0)[0]["test"] - fit_mlp(data, 0)[0]["test"]).max(), 0, 0)
    width = max(len(c[0]) for c in checks)
    for name, value, exp, tol, ok in checks:
        print(f"{'pass' if ok else 'FAIL'}  {name:<{width}}  {value:10.4f}   expected {exp:.4f} ± {tol:g}")
    print(f"{sum(c[4] for c in checks)}/{len(checks)} checks passed in {time.time() - t0:.0f}s")
    return all(c[4] for c in checks)


if __name__ == "__main__":
    import sys
    sys.exit(0 if _self_check(mlp="--mlp" in sys.argv) else 1)

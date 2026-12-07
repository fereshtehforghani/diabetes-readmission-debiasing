"""Shared code of the notebooks: data, split, baselines, metrics and equalized-odds post-processing.

Contents
  1. data: cohort, features, patient-level split, encoding
  2. the four baselines (same settings as notebook 02)
  3. decision metrics from (expected) decisions
  4. equalized-odds post-processing (Hardt et al. 2016) as a linear program
"""
import numpy as np
import pandas as pd
import torch                      # import torch before xgboost (both use OpenMP)
import torch.nn as nn
from xgboost import XGBClassifier
from scipy.optimize import Bounds, LinearConstraint, linprog, milp
from scipy.spatial import ConvexHull, QhullError
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_curve
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler

AGE_GROUPS = ["<30", "30-59", ">=60"]
SEX_GROUPS = ["Female", "Male"]
MODELS = ["LogReg", "RandomForest", "XGBoost", "MLP"]

# --------------------------------------------------------------------------- 1. data

def icd9_group(code):
    """ICD-9 code -> one of 9 groups (Strack et al. 2014); missing -> Unknown."""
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


def load_cohort(csv_path, race_groups, excluded_dispositions):
    """Read the UCI file, add target and sensitive attributes, apply the exclusions."""
    df = pd.read_csv(csv_path, na_values=["?"], low_memory=False)
    df["y"] = (df["readmitted"] == "<30").astype(int)
    df["race_group"] = df["race"].where(df["race"].isin(race_groups))
    df["age_lower"] = df["age"].str.extract(r"\[(\d+)-")[0].astype(int)
    df["age_band"] = np.where(df["age_lower"] < 30, "<30", np.where(df["age_lower"] < 60, "30-59", ">=60"))
    excl = (df["discharge_disposition_id"].isin(excluded_dispositions) | (df["gender"] == "Unknown/Invalid") | df["race_group"].isna())
    cohort = df[~excl].reset_index(drop=True)
    return df, cohort


def build_features(df, cohort, include_age, include_race=False):
    """Feature frame before encoding. Age is a feature only if `include_age`, race only if `include_race`."""
    num_cols = (["age_mid"] if include_age else []) + ["time_in_hospital", "num_lab_procedures", "num_procedures", "num_medications",
                                                        "number_outpatient", "number_emergency", "number_inpatient", "number_diagnoses"]
    bin_cols = ["gender_male", "change_any", "diabetes_med"]
    id_cat, diag, lab = ["admission_type_id", "discharge_disposition_id", "admission_source_id"], ["diag_1", "diag_2", "diag_3"], ["max_glu_serum", "A1Cresult"]
    not_meds = {"encounter_id", "patient_nbr", "race", "gender", "age", "weight", "payer_code", "medical_specialty", "time_in_hospital",
                "num_lab_procedures", "num_procedures", "num_medications", "number_outpatient", "number_emergency", "number_inpatient",
                "number_diagnoses", "change", "diabetesMed", "readmitted", "y", "race_group", "age_lower", "age_band", *id_cat, *diag, *lab}
    med_cols = [c for c in df.columns if c not in not_meds]
    feat = pd.DataFrame(index=cohort.index)
    if include_age:
        feat["age_mid"] = cohort["age_lower"] + 5
    for c in num_cols:
        if c != "age_mid":
            feat[c] = cohort[c]
    feat["gender_male"]  = (cohort["gender"] == "Male").astype(int)
    feat["change_any"]   = (cohort["change"] == "Ch").astype(int)
    feat["diabetes_med"] = (cohort["diabetesMed"] == "Yes").astype(int)
    for c in id_cat:
        feat[c] = cohort[c].astype(int).astype(str)
    for c in diag:
        feat[c] = cohort[c].map(icd9_group)
    for c in lab:
        feat[c] = cohort[c].fillna("NotMeasured").astype(str)
    for c in med_cols:
        feat[c] = cohort[c].astype(str)
    race_col = []
    if include_race:
        feat["race"] = cohort["race_group"].astype(str); race_col = ["race"]
    return feat, num_cols, bin_cols, id_cat + diag + lab + med_cols + race_col


def split_patients(cohort, stratify_cols, seed, val=0.10, test=0.20):
    """Patient-level 70/10/20 split, stratified by the patient's first-encounter value of `stratify_cols`."""
    first = cohort.groupby("patient_nbr")[stratify_cols].first()
    strata = first.astype(str).agg("|".join, axis=1)
    p_train, p_rest = train_test_split(strata.index.to_numpy(), test_size=val + test, stratify=strata.to_numpy(), random_state=seed)
    p_val, p_test = train_test_split(p_rest, test_size=test / (val + test), stratify=strata.loc[p_rest].to_numpy(), random_state=seed)
    split_of = pd.Series("train", index=strata.index); split_of.loc[p_val] = "val"; split_of.loc[p_test] = "test"
    split = cohort["patient_nbr"].map(split_of).to_numpy()
    assert pd.Series(split).groupby(cohort["patient_nbr"].to_numpy()).nunique().max() == 1      # no patient in two splits
    return split


def split_patients_balanced(cohort, group_cols, seed, n_candidates=300, pattern=("train",) * 7 + ("val",) + ("test",) * 2):
    """Patient-level 70/10/20 split that balances group sizes AND readmission rates across the three sets.

    1. Patients are grouped by their first-encounter value of `group_cols` (e.g. race x age band).
    2. Inside each group they are sorted by their number of readmissions and cut into blocks of 10 similar
       patients. Each block is handed out at random as 7 train / 1 validation / 2 test, so every set gets the
       same mix of patients with no, one or many readmissions.
    3. Step 2 is repeated `n_candidates` times with different random draws, and the draw whose sets agree best
       on the number of readmissions and of other encounters in every group is kept (rerandomization).

    All encounters of a patient stay in one set. The split uses only the outcome and the groups, never a model.
    """
    pat = cohort.groupby("patient_nbr").agg(n_enc=("y", "size"), n_pos=("y", "sum"))
    pat["stratum"] = cohort.groupby("patient_nbr")[group_cols].first().astype(str).agg("|".join, axis=1)
    pat_of_row = cohort["patient_nbr"].to_numpy()
    names = sorted(set(pattern)); frac = np.array([pattern.count(n) / len(pattern) for n in names])
    pattern = np.array(pattern)
    # balance is checked on every single attribute in `group_cols` (per encounter), for readmissions and other encounters
    cells = [(cohort[c].to_numpy() == g) & (cohort["y"].to_numpy() == k) for c in group_cols for g in sorted(cohort[c].unique()) for k in (0, 1)]
    strata = [grp for _, grp in pat.groupby("stratum", sort=True)]
    rng = np.random.default_rng(seed)
    best, best_score = None, np.inf
    for _ in range(n_candidates):
        assigned = pd.Series(index=pat.index, dtype=object)
        for grp in strata:
            order = grp.iloc[rng.permutation(len(grp))].sort_values(["n_pos", "n_enc"], ascending=False, kind="stable").index
            labels = np.concatenate([rng.permutation(pattern) for _ in range(len(order) // len(pattern) + 1)])[:len(order)]
            assigned[order] = labels
        split = assigned.reindex(pat_of_row).to_numpy()
        score = 0.0
        for cell in cells:                                     # chi-square distance between the counts and 70 / 10 / 20 %
            got = np.array([(cell & (split == n)).sum() for n in names]); want = frac * cell.sum()
            score += ((got - want) ** 2 / np.maximum(want, 1)).sum()
        if score < best_score:
            best, best_score = split, score
    assert pd.Series(best).groupby(pat_of_row).nunique().max() == 1                             # no patient in two splits
    return best


def encode(feat, idx, num_cols, bin_cols, cat_cols):
    """One-hot + scaling, fitted on the training rows only. Returns {split: matrix}, feature names."""
    ohe = OneHotEncoder(min_frequency=100, handle_unknown="infrequent_if_exist", sparse_output=False).fit(feat.iloc[idx["train"]][cat_cols])
    scaler = StandardScaler().fit(feat.iloc[idx["train"]][num_cols])
    def enc(rows):
        f = feat.iloc[rows]
        return np.hstack([scaler.transform(f[num_cols]), f[bin_cols].to_numpy(float), ohe.transform(f[cat_cols])]).astype(np.float32)
    X = {s: enc(idx[s]) for s in idx}
    names = num_cols + bin_cols + list(ohe.get_feature_names_out(cat_cols))
    keep = X["train"].std(axis=0) > 0
    return {s: X[s][:, keep] for s in X}, [f for f, k in zip(names, keep) if k]

# --------------------------------------------------------------------------- 2. baselines (settings of notebook 02)

def fit_logreg(X, y, seed):
    m = LogisticRegression(C=1.0, max_iter=3000).fit(X["train"], y["train"])
    return m.predict_proba(X["val"])[:, 1], m.predict_proba(X["test"])[:, 1]

def fit_rf(X, y, seed):
    m = RandomForestClassifier(n_estimators=500, min_samples_leaf=25, max_features="sqrt", n_jobs=-1, random_state=seed).fit(X["train"], y["train"])
    return m.predict_proba(X["val"])[:, 1], m.predict_proba(X["test"])[:, 1]

def fit_xgb(X, y, seed):
    m = XGBClassifier(n_estimators=3000, learning_rate=0.03, max_depth=4, subsample=0.8, colsample_bytree=0.8, min_child_weight=5,
                      tree_method="hist", eval_metric="logloss", early_stopping_rounds=100, random_state=seed, n_jobs=4)
    m.fit(X["train"], y["train"], eval_set=[(X["val"], y["val"])], verbose=False)
    return m.predict_proba(X["val"])[:, 1], m.predict_proba(X["test"])[:, 1]

def fit_mlp(X, y, seed, max_epochs=40, patience=6, batch=256):
    torch.manual_seed(seed); gen = torch.Generator().manual_seed(seed)
    Xtr, ytr = torch.tensor(X["train"]), torch.tensor(y["train"], dtype=torch.float32).unsqueeze(1)
    Xva, yva, Xte = torch.tensor(X["val"]), torch.tensor(y["val"], dtype=torch.float32).unsqueeze(1), torch.tensor(X["test"])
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
            lv = model(Xva); val_loss = criterion(lv, yva).item()
            if val_loss < best["loss"] - 1e-5:
                best = dict(loss=val_loss, epoch=epoch, pv=torch.sigmoid(lv).squeeze(1).numpy(), pt=torch.sigmoid(model(Xte)).squeeze(1).numpy())
            elif epoch - best["epoch"] >= patience:
                break
    return best["pv"], best["pt"]

FITTERS = {"LogReg": fit_logreg, "RandomForest": fit_rf, "XGBoost": fit_xgb, "MLP": fit_mlp}

# --------------------------------------------------------------------------- 3. decision metrics
# `d` is the decision of every encounter: 0/1 for a threshold rule, or the probability
# of being flagged for a randomized rule (expected decision).

def best_ba_threshold(y, p):
    """Single threshold (flag when score >= t) that maximizes balanced accuracy."""
    fpr, tpr, thr = roc_curve(y, p, drop_intermediate=False)
    return float(thr[np.argmax(tpr - fpr)])

def overall_rates(y, d, w=None):
    w = np.ones(len(y)) if w is None else w
    tpr = (w * d * (y == 1)).sum() / (w * (y == 1)).sum()
    fpr = (w * d * (y == 0)).sum() / (w * (y == 0)).sum()
    return dict(balanced_accuracy=(tpr + 1 - fpr) / 2, recall=tpr, FPR=fpr, share_flagged=(w * d).sum() / w.sum())

def group_rates(y, d, groups, order):
    """Per-group sample size, recall (TPR), FNR and FPR."""
    rows = []
    for g in order:
        m = groups == g; pos, neg = m & (y == 1), m & (y == 0)
        tpr = d[pos].mean() if pos.any() else np.nan
        rows.append(dict(group=g, n=int(m.sum()), n_positive=int(pos.sum()), recall=tpr, FNR=1 - tpr, FPR=d[neg].mean() if neg.any() else np.nan))
    return pd.DataFrame(rows).set_index("group")

def tpr_gap(y, d, groups, order):
    """Equal-opportunity gap of notebook 02: max - min recall (TPR) over the groups."""
    t = group_rates(y, d, groups, order)
    return float(t["recall"].max() - t["recall"].min())

def eo_gap(y, d, groups, order):
    """Equalized-odds gap of the plan: largest FNR or FPR difference between any two groups."""
    t = group_rates(y, d, groups, order)
    return float(max(t["FNR"].max() - t["FNR"].min(), t["FPR"].max() - t["FPR"].min()))

# --------------------------------------------------------------------------- 4. equalized-odds post-processing

def _roc_vertices(y, p):
    """ROC points of one group that can be corners of its achievable (FPR, TPR) region.
    Every point of the region is a mixture of these threshold rules (Hardt et al., Fig. 2)."""
    fpr, tpr, thr = roc_curve(y, p, drop_intermediate=False)     # thr[0] = inf (flag nobody); rule: flag when score >= thr
    pts = np.column_stack([fpr, tpr])
    try:
        keep = np.sort(ConvexHull(pts).vertices)
    except QhullError:                                            # degenerate (all points on a line)
        keep = np.arange(len(thr))
    return fpr[keep], tpr[keep], thr[keep]


def _roc_grid(y, p, n_grid, include):
    """Candidate thresholds for the rules with a limited number of thresholds per group: about `n_grid`
    ROC points spread evenly over the group's sorted scores, plus the thresholds in `include`
    (the baseline threshold, so that the baseline rule stays one of the candidates)."""
    fpr, tpr, thr = roc_curve(y, p, drop_intermediate=False)     # thr is decreasing, thr[0] = inf
    keep = set(np.unique(np.linspace(0, len(thr) - 1, min(n_grid, len(thr))).round().astype(int)))
    for t in include:                                             # "score > t" equals "score >= smallest score above t"
        keep.add(int(np.sum(thr > t)) - 1)
    keep = np.array(sorted(keep))
    return fpr[keep], tpr[keep], thr[keep]


class EqualizedOddsRule:
    """Group-specific mixture of thresholds fitted on validation scores.

    For group a the rule holds thresholds t_a1..t_aK and probabilities w_a1..w_aK (sum 1): with
    probability w_ak an encounter of group a is flagged when its score >= t_ak. The LP variables are
    the w's; group TPR and FPR are linear in them, so both steps below are linear programs.

      step 1  minimize the equalized-odds gap  subject to  BA >= BA_baseline - ba_drop  and
              recall_a >= recall_baseline_a - recall_drop for every group       -> smallest gap eps*
      step 2  maximize balanced accuracy       subject to  gap <= eps*  and the same recall limits

    With `keep_flag_share` (default) both steps also require that the rule flags at most the share of
    encounters the baseline flags (the risk budget), so that the comparison is at the same operating point.
    The single baseline threshold is one of the feasible rules, so step 1 always has a solution.

    `max_thresholds` limits how many thresholds a group may use (1 = one deterministic threshold per group,
    2 = a mixture of two). The problem then has yes/no variables ("is this threshold used?") and is solved
    as a mixed-integer program over a grid of `n_grid` candidate thresholds per group; each solve stops after `time_limit` seconds and returns the
    best rule found so far (`solves_` records whether it was proven optimal). With the default
    (None) there is no limit and at most three thresholds per group are ever needed.
    """

    def __init__(self, order, ba_drop=0.02, recall_drop=0.05, max_thresholds=None, n_grid=150, time_limit=120):
        self.order, self.ba_drop, self.recall_drop = list(order), ba_drop, recall_drop
        self.max_thresholds, self.n_grid, self.time_limit = max_thresholds, n_grid, time_limit
        self.solves_ = []                # one entry per mixed-integer solve: was it proven optimal, and the remaining relative gap

    # ---- LP pieces
    def _setup(self, y, p, groups, include=()):
        self.roc_ = {}
        for g in self.order:
            m = groups == g
            assert (y[m] == 1).any() and (y[m] == 0).any(), f"group {g} needs positives and negatives in the fitting data"
            self.roc_[g] = _roc_vertices(y[m], p[m]) if self.max_thresholds is None else _roc_grid(y[m], p[m], self.n_grid, include)
        self.sizes_ = [len(self.roc_[g][0]) for g in self.order]
        self.offs_ = np.concatenate([[0], np.cumsum(self.sizes_)])
        self.nw_ = int(self.offs_[-1])
        self.share_pos_ = np.array([((groups == g) & (y == 1)).sum() for g in self.order]) / (y == 1).sum()
        self.share_neg_ = np.array([((groups == g) & (y == 0)).sum() for g in self.order]) / (y == 0).sum()
        self.frac_pos_ = np.array([((groups == g) & (y == 1)).sum() for g in self.order]) / len(y)     # share of all encounters
        self.frac_neg_ = np.array([((groups == g) & (y == 0)).sum() for g in self.order]) / len(y)

    def _solve(self, eps, base_ba, base_recall, minimize_gap, max_flag_share=None, time_limit=None):
        """Variables: [w (nw), t_lo, t_hi, f_lo, f_hi, gap]. Returns the LP result."""
        nw, K = self.nw_, len(self.order); nv = nw + 5
        T_LO, T_HI, F_LO, F_HI, GAP = nw, nw + 1, nw + 2, nw + 3, nw + 4
        A_ub, b_ub, A_eq, b_eq = [], [], [], []
        ba_row = np.zeros(nv)                                    # BA = 0.5 + ba_row @ x
        flag_row = np.zeros(nv)                                  # share flagged = flag_row @ x
        for i, g in enumerate(self.order):
            fpr, tpr, _ = self.roc_[g]; sl = slice(self.offs_[i], self.offs_[i + 1])
            r = np.zeros(nv); r[sl] = 1; A_eq.append(r); b_eq.append(1.0)                     # weights of group i sum to 1
            for vals, lo, hi in ((tpr, T_LO, T_HI), (fpr, F_LO, F_HI)):
                r = np.zeros(nv); r[sl] = vals; r[hi] = -1; A_ub.append(r); b_ub.append(0.0)    # rate_i <= hi
                r = np.zeros(nv); r[sl] = -vals; r[lo] = 1; A_ub.append(r); b_ub.append(0.0)    # rate_i >= lo
            if base_recall is not None:
                r = np.zeros(nv); r[sl] = -tpr; A_ub.append(r); b_ub.append(-(base_recall[i] - self.recall_drop))   # recall limit
            ba_row[sl] = 0.5 * (self.share_pos_[i] * tpr - self.share_neg_[i] * fpr)
            flag_row[sl] = self.frac_pos_[i] * tpr + self.frac_neg_[i] * fpr
        if max_flag_share is not None:
            A_ub.append(flag_row); b_ub.append(max_flag_share)                                 # risk budget
        for lo, hi in ((T_LO, T_HI), (F_LO, F_HI)):
            r = np.zeros(nv); r[hi] = 1; r[lo] = -1; r[GAP] = -1; A_ub.append(r); b_ub.append(0.0)   # hi - lo <= gap
        bounds = [(0, 1)] * (nw + 4) + [(0, 1) if minimize_gap else (0, eps)]
        self.ba_row_ = ba_row
        if minimize_gap:
            A_ub.append(-ba_row); b_ub.append(0.5 - (base_ba - self.ba_drop))                  # BA limit
            c = np.zeros(nv); c[GAP] = 1
        else:
            c = -ba_row
        A_ub, b_ub, A_eq, b_eq = np.array(A_ub), np.array(b_ub), np.array(A_eq), np.array(b_eq)
        if self.max_thresholds is None:
            return linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq, bounds=bounds, method="highs")
        # limited number of thresholds per group: add z_k in {0, 1} with w_k <= z_k and sum_k z_k <= max_thresholds
        pad = lambda A: np.hstack([A, np.zeros((len(A), nw))])
        link = np.hstack([np.eye(nw), np.zeros((nw, 5)), -np.eye(nw)])                         # w_k - z_k <= 0
        count = np.zeros((K, nv + nw))
        for i in range(K):
            count[i, nv + self.offs_[i]: nv + self.offs_[i + 1]] = 1
        lb, ub = np.array([b[0] for b in bounds] + [0] * nw, float), np.array([b[1] for b in bounds] + [1] * nw, float)
        res = milp(np.concatenate([c, np.zeros(nw)]), integrality=np.concatenate([np.zeros(nv), np.ones(nw)]), bounds=Bounds(lb, ub),
                   constraints=[LinearConstraint(np.vstack([pad(A_ub), link, count]), -np.inf, np.concatenate([b_ub, np.zeros(nw), np.full(K, self.max_thresholds)])),
                                LinearConstraint(pad(A_eq), b_eq, b_eq)], options=dict(time_limit=time_limit or self.time_limit, mip_rel_gap=1e-6))
        self.solves_.append(dict(step="smallest gap" if minimize_gap else "best balanced accuracy", proven_optimal=res.status == 0, mip_gap=getattr(res, "mip_gap", np.nan)))
        if res.x is not None:
            res.status = 0                                                                       # a feasible rule was found
        return res

    def _store(self, res):
        self.rule_ = {}
        for i, g in enumerate(self.order):
            w = np.clip(res.x[self.offs_[i]:self.offs_[i + 1]], 0, None); w[w < 1e-9] = 0
            if self.max_thresholds is not None:                      # keep only thresholds whose yes/no variable is "yes"
                z = res.x[self.nw_ + 5 + self.offs_[i]: self.nw_ + 5 + self.offs_[i + 1]]
                w[(z < 0.5) | (w < 1e-5)] = 0
            w = w / w.sum()
            keep = w > 0
            self.rule_[g] = (self.roc_[g][2][keep], w[keep])
        return self

    # ---- public API
    def fit(self, y, p, groups, base_threshold, keep_flag_share=True):
        """Plan rule: smallest validation gap within the limits, then the best BA at that gap.
        The baseline flags an encounter when its score is above `base_threshold`."""
        self._setup(y, p, groups, include=(base_threshold,))
        d0 = (p > base_threshold).astype(float)
        budget = float(d0.mean()) + 1e-9 if keep_flag_share else None
        base_ba = overall_rates(y, d0)["balanced_accuracy"]
        base_recall = group_rates(y, d0, groups, self.order)["recall"].to_numpy()
        if self.max_thresholds is None or self.max_thresholds == 1:
            r1 = self._solve(None, base_ba, base_recall, minimize_gap=True, max_flag_share=budget)
            assert r1.status == 0, r1.message
            self.eps_ = float(r1.x[self.nw_ + 4])
            r2 = self._solve(self.eps_ + (1e-7 if self.max_thresholds is None else 1e-6), base_ba, base_recall, minimize_gap=False, max_flag_share=budget)
            assert r2.status == 0, r2.message
            return self._store(r2)
        return self._fit_limited(base_ba, base_recall, budget)

    def _fit_limited(self, base_ba, base_recall, budget):
        """Two or more (but a limited number of) thresholds per group. The search can be slow, so:
        step 1 first runs briefly and stops if it already reaches a gap of 0 (which cannot be improved); if a search
        ends without any rule, the one-threshold rule is used instead (it is also a valid rule here); and the final
        rule is the better of the step-1 and step-2 rules, both of which respect the gap found in step 1."""
        GAP, k = self.nw_ + 4, self.max_thresholds
        gap = lambda r: float(r.x[GAP]) if r.x is not None else np.inf
        r1 = self._solve(None, base_ba, base_recall, minimize_gap=True, max_flag_share=budget, time_limit=min(20, self.time_limit))
        if gap(r1) > 1e-6:
            r1b = self._solve(None, base_ba, base_recall, minimize_gap=True, max_flag_share=budget)
            r1 = r1b if gap(r1b) < gap(r1) else r1
        self.max_thresholds = 1                                              # one-threshold rule: fast, and valid for any limit >= 1
        r1c = self._solve(None, base_ba, base_recall, minimize_gap=True, max_flag_share=budget)
        self.max_thresholds = k
        if gap(r1c) < gap(r1):
            r1 = r1c; self.solves_.append(dict(step="smallest gap", proven_optimal=False, mip_gap=np.nan, note="one-threshold rule used"))
        assert r1.x is not None, "no rule found"
        self.eps_ = max(gap(r1), 0.0)
        r2 = self._solve(self.eps_ + 1e-6, base_ba, base_recall, minimize_gap=False, max_flag_share=budget)
        ba = lambda r: float(self.ba_row_ @ r.x[:self.nw_ + 5]) if r.x is not None else -np.inf
        if ba(r1) > ba(r2):
            r2 = r1; self.solves_.append(dict(step="best balanced accuracy", proven_optimal=False, mip_gap=np.nan, note="step-1 rule kept"))
        return self._store(r2)

    def fit_bound(self, y, p, groups, eps, max_flag_share=None):
        """Best balanced accuracy subject to gap <= eps (and optionally a risk budget); used for the trade-off curve."""
        self._setup(y, p, groups)
        r = self._solve(eps, None, None, minimize_gap=False, max_flag_share=max_flag_share)
        assert r.status == 0, r.message
        self.eps_ = eps
        return self._store(r)

    def decide(self, p, groups):
        """Expected decision (probability of being flagged) of every encounter under the frozen rule."""
        d = np.zeros(len(p))
        for g, (thr, w) in self.rule_.items():
            m = groups == g
            d[m] = ((p[m][:, None] >= thr[None, :]) * w[None, :]).sum(axis=1)
        return d

    def describe(self):
        return pd.DataFrame([dict(group=g, threshold=t, probability=w) for g, (thr, ws) in self.rule_.items() for t, w in zip(thr, ws)])

# --------------------------------------------------------------------------- 5. patient-level bootstrap

def patient_bootstrap_weights(patient_ids, n_boot=1000, seed=12345):
    """Resample patients with replacement (all encounters of a patient stay together). Returns n_boot x n_rows weights."""
    codes, _ = pd.factorize(patient_ids); n = codes.max() + 1
    return np.random.default_rng(seed).multinomial(n, np.full(n, 1 / n), size=n_boot)[:, codes].astype(np.float32)

def bootstrap_gap(W, y, d, groups, order):
    """Equalized-odds gap in every bootstrap resample."""
    tpr, fpr = [], []
    for g in order:
        pos = ((groups == g) & (y == 1)).astype(np.float32); neg = ((groups == g) & (y == 0)).astype(np.float32)
        with np.errstate(invalid="ignore", divide="ignore"):
            tpr.append((W @ (pos * d)) / (W @ pos)); fpr.append((W @ (neg * d)) / (W @ neg))
    tpr, fpr = np.stack(tpr), np.stack(fpr)
    return np.maximum(np.nanmax(tpr, 0) - np.nanmin(tpr, 0), np.nanmax(fpr, 0) - np.nanmin(fpr, 0))

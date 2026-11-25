"""Planning probe: logistic regression only. Preprocessing copied verbatim from notebook 02.
Reports (a) checksum vs notebook 02, (b) group x label counts per split, (c) who the baseline flags,
(d) JTT error-set size/composition on TRAIN, (e) a small validation-only JTT probe,
(f) how far the other age groups' recall can rise if <30 recall is equalised at a fixed budget.
No debiasing result is read from the test set.
Usage, from the project root:  python plans/probe/probe_baseline.py .   (needs pandas >= 2.2 and scikit-learn >= 1.5)
"""
import pathlib, sys, time
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.metrics import roc_auc_score

ROOT = pathlib.Path(sys.argv[1])
DATA_RAW = ROOT / "data" / "raw"
pd.set_option("display.width", 200); pd.set_option("display.max_columns", 60)
pd.set_option("display.float_format", lambda v: f"{v:,.4f}")

SPLIT = {"train": 0.70, "val": 0.10, "test": 0.20}
SPLIT_SEED = 0
RACE_GROUPS = ["Caucasian", "AfricanAmerican", "Hispanic", "Asian", "Other"]
AGE_GROUPS = ["<30", "30-59", ">=60"]
DEATH_HOSPICE_DISPOSITIONS = [11, 13, 14, 19, 20, 21]
BUDGET = 0.20

# ---------------------------------------------------------------- preprocessing (verbatim from notebook 02)
df = pd.read_csv(DATA_RAW / "diabetic_data.csv", na_values=["?"], low_memory=False)
df["y"] = (df["readmitted"] == "<30").astype(int)
df["race_group"] = df["race"].where(df["race"].isin(RACE_GROUPS))
df["age_lower"] = df["age"].str.extract(r"\[(\d+)-")[0].astype(int)
df["age_band"] = np.where(df["age_lower"] < 30, "<30", np.where(df["age_lower"] < 60, "30-59", ">=60"))

excl = (df["discharge_disposition_id"].isin(DEATH_HOSPICE_DISPOSITIONS) | (df["gender"] == "Unknown/Invalid") | df["race_group"].isna())
cohort = df[~excl].reset_index(drop=True)

def icd9_group(code):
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

NUM_COLS = ["age_mid", "time_in_hospital", "num_lab_procedures", "num_procedures", "num_medications",
            "number_outpatient", "number_emergency", "number_inpatient", "number_diagnoses"]
BIN_COLS = ["gender_male", "change_any", "diabetes_med"]
ID_CAT, DIAG, LAB = ["admission_type_id", "discharge_disposition_id", "admission_source_id"], ["diag_1", "diag_2", "diag_3"], ["max_glu_serum", "A1Cresult"]
NOT_MEDS = {"encounter_id", "patient_nbr", "race", "gender", "age", "weight", "payer_code", "medical_specialty", "time_in_hospital",
            "num_lab_procedures", "num_procedures", "num_medications", "number_outpatient", "number_emergency", "number_inpatient",
            "number_diagnoses", "change", "diabetesMed", "readmitted", "y", "race_group", "age_lower", "age_band", *ID_CAT, *DIAG, *LAB}
MED_COLS = [c for c in df.columns if c not in NOT_MEDS]

feat = pd.DataFrame(index=cohort.index)
feat["age_mid"] = cohort["age_lower"] + 5
for c in NUM_COLS[1:]:
    feat[c] = cohort[c]
feat["gender_male"]  = (cohort["gender"] == "Male").astype(int)
feat["change_any"]   = (cohort["change"] == "Ch").astype(int)
feat["diabetes_med"] = (cohort["diabetesMed"] == "Yes").astype(int)
for c in ID_CAT:
    feat[c] = cohort[c].astype(int).astype(str)
for c in DIAG:
    feat[c] = cohort[c].map(icd9_group)
for c in LAB:
    feat[c] = cohort[c].fillna("NotMeasured").astype(str)
for c in MED_COLS:
    feat[c] = cohort[c].astype(str)
CAT_COLS = ID_CAT + DIAG + LAB + MED_COLS

pat_race = cohort.groupby("patient_nbr")["race_group"].first()
p_train, p_rest = train_test_split(pat_race.index.to_numpy(), test_size=SPLIT["val"] + SPLIT["test"], stratify=pat_race.to_numpy(), random_state=SPLIT_SEED)
p_val, p_test = train_test_split(p_rest, test_size=SPLIT["test"] / (SPLIT["val"] + SPLIT["test"]), stratify=pat_race.loc[p_rest].to_numpy(), random_state=SPLIT_SEED)
split_of = pd.Series("train", index=pat_race.index); split_of.loc[p_val] = "val"; split_of.loc[p_test] = "test"
cohort["split"] = cohort["patient_nbr"].map(split_of).to_numpy()
assert cohort.groupby("patient_nbr")["split"].nunique().max() == 1
idx = {s: np.flatnonzero((cohort["split"] == s).to_numpy()) for s in ("train", "val", "test")}

ohe = OneHotEncoder(min_frequency=100, handle_unknown="infrequent_if_exist", sparse_output=False).fit(feat.iloc[idx["train"]][CAT_COLS])
scaler = StandardScaler().fit(feat.iloc[idx["train"]][NUM_COLS])
def encode(rows):
    f = feat.iloc[rows]
    return np.hstack([scaler.transform(f[NUM_COLS]), f[BIN_COLS].to_numpy(float), ohe.transform(f[CAT_COLS])]).astype(np.float32)
X = {s: encode(idx[s]) for s in idx}
keep = X["train"].std(axis=0) > 0
X = {s: X[s][:, keep] for s in X}
Y = {s: cohort["y"].to_numpy()[idx[s]] for s in idx}
GRP = {s: cohort.iloc[idx[s]].reset_index(drop=True) for s in idx}
print("shapes:", {s: X[s].shape for s in X}, "| pos rate:", {s: round(float(Y[s].mean()), 4) for s in Y})

# ---------------------------------------------------------------- (a) baseline + checksum
def fit(w=None):
    t0 = time.time()
    m = LogisticRegression(C=1.0, max_iter=3000).fit(X["train"], Y["train"], sample_weight=w)
    return {s: m.predict_proba(X[s])[:, 1] for s in X}, time.time() - t0, int(m.n_iter_[0])

P, secs, iters = fit()
thr = float(np.quantile(P["val"], 1 - BUDGET))
YH = {s: (P[s] > thr).astype(int) for s in P}
print(f"\n(a) BASELINE LogReg: fit {secs:.1f}s, {iters} iters, top-20% threshold = {thr:.4f}")
yt, yh = Y["test"], YH["test"]
print(f"    TEST checksum  AUROC {roc_auc_score(yt, P['test']):.4f} (nb02 0.6636) | TPR {yh[yt==1].mean():.4f} (nb02 0.3932) | "
      f"FPR {yh[yt==0].mean():.4f} (nb02 0.1885) | flagged {yh.mean():.4f} (nb02 0.2115) | flagged@0.5 {(P['test']>0.5).mean():.4f} (nb02 0.0043)")
def by_group(split, col, order):
    g = GRP[split][col].to_numpy(); y, h = Y[split], YH[split]
    rows = []
    for k in order:
        m = g == k
        rows.append(dict(group=k, n=int(m.sum()), n_pos=int((m & (y == 1)).sum()), n_neg=int((m & (y == 0)).sum()), base_rate=y[m].mean(),
                         share_flagged=h[m].mean(), TPR=h[m & (y == 1)].mean(), FPR=h[m & (y == 0)].mean()))
    return pd.DataFrame(rows).set_index("group")
t = by_group("test", "age_band", AGE_GROUPS); print("    TEST TPR by age :", t["TPR"].round(3).to_dict(), "(nb02: 0.689 / 0.346 / 0.395)")
t = by_group("test", "race_group", RACE_GROUPS); print("    TEST TPR by race:", t["TPR"].round(3).to_dict(), "(nb02: 0.400 / 0.370 / 0.371 / 0.312 / 0.435)")

# ---------------------------------------------------------------- (b)+(c) counts and who is flagged, train + val
for split in ("train", "val"):
    y, h = Y[split], YH[split]
    ba = 0.5 * (h[y == 1].mean() + 1 - h[y == 0].mean())
    print(f"\n(b/c) {split.upper()}: n={len(y):,} pos={int(y.sum()):,}  flagged {h.mean():.4f}  TPR {h[y==1].mean():.4f}  FPR {h[y==0].mean():.4f}  bal.acc {ba:.4f}  AUROC {roc_auc_score(y, P[split]):.4f}")
    for col, order in (("age_band", AGE_GROUPS), ("race_group", RACE_GROUPS), ("gender", ["Female", "Male"])):
        t = by_group(split, col, order)
        print(t.to_string()); print(f"      -> TPR gap {t.TPR.max()-t.TPR.min():.4f}   FPR gap {t.FPR.max()-t.FPR.min():.4f}")

# max balanced accuracy threshold on validation (the Project Plan's rule)
y, p = Y["val"], P["val"]
cands = np.quantile(p, np.linspace(0.01, 0.99, 197))
bas = [0.5 * ((p > c)[y == 1].mean() + 1 - (p > c)[y == 0].mean()) for c in cands]
c = float(cands[int(np.argmax(bas))])
print(f"\n    VAL max-balanced-accuracy threshold = {c:.4f}: bal.acc {max(bas):.4f}, flags {(p>c).mean():.3f} of val, TPR {(p>c)[y==1].mean():.3f}, FPR {(p>c)[y==0].mean():.3f}")
thr_ba = c

# ---------------------------------------------------------------- (d) JTT error sets on TRAIN
y, p = Y["train"], P["train"]
gt = GRP["train"]
print("\n(d) JTT error set on TRAIN (misclassified by the identification model = baseline LogReg)")
ERR = {}
for name, tau in (("0.5", 0.5), ("top-20% thr", thr), ("max-bal-acc thr", thr_ba)):
    e = ((p > tau).astype(int) != y); ERR[name] = e
    print(f"  tau = {name} ({tau:.4f}): |E| = {int(e.sum()):,} = {e.mean():.3f} of train | positives are {y[e].mean():.3f} of E | "
          f"{e[y==1].mean():.3f} of all positives in E (FN) | {e[y==0].mean():.3f} of all negatives in E (FP)")
    for col, order in (("age_band", AGE_GROUPS), ("race_group", RACE_GROUPS)):
        g = gt[col].to_numpy()
        row = {k: f"{(g[e]==k).mean():.3f} of E vs {(g==k).mean():.3f} of train | in-E rate pos {e[(g==k)&(y==1)].mean():.2f} neg {e[(g==k)&(y==0)].mean():.2f}" for k in order}
        for k, v in row.items(): print(f"      {col:10s} {k:16s} {v}")

# ---------------------------------------------------------------- (e) small validation-only JTT probe
print("\n(e) JTT probe, VALIDATION only (fresh LogReg, error set upweighted by lam; own top-20% threshold)")
def val_row(tag, Pm):
    th = float(np.quantile(Pm["val"], 1 - BUDGET)); h = (Pm["val"] > th).astype(int); y = Y["val"]
    out = dict(config=tag, AUROC=roc_auc_score(y, Pm["val"]), TPR=h[y == 1].mean(), FPR=h[y == 0].mean())
    out["bal_acc"] = 0.5 * (out["TPR"] + 1 - out["FPR"])
    for col, order, short in (("age_band", AGE_GROUPS, "age"), ("race_group", RACE_GROUPS[:2], "race2")):
        g = GRP["val"][col].to_numpy()
        tp = [h[(g == k) & (y == 1)].mean() for k in order]; fp = [h[(g == k) & (y == 0)].mean() for k in order]
        out[f"{short}_TPRgap"] = max(tp) - min(tp); out[f"{short}_FPRgap"] = max(fp) - min(fp)
        if short == "age":
            for k, v in zip(order, tp): out[f"TPR{k}"] = v
    # selection criterion of the plans: equalized-odds gap over the groups with >= 200 validation positives
    for name, col, pair in (("sel_gap_age", "age_band", AGE_GROUPS[1:]), ("sel_gap_race", "race_group", RACE_GROUPS[:2])):
        g = GRP["val"][col].to_numpy()
        tp = [h[(g == k) & (y == 1)].mean() for k in pair]; fp = [h[(g == k) & (y == 0)].mean() for k in pair]
        out[name] = max(abs(tp[0] - tp[1]), abs(fp[0] - fp[1]))
    return out
rows = [val_row("baseline (lam=1)", P)]
for name in ("0.5", "top-20% thr"):
    for lam in (5, 20, 50):
        w = np.where(ERR[name], float(lam), 1.0)
        Pm, s, it = fit(w)
        r = val_row(f"tau={name}, lam={lam}", Pm); r["fit_s"] = s; r["iters"] = it; rows.append(r)
print(pd.DataFrame(rows).set_index("config").to_string())

# ---------------------------------------------------------------- (f) levelling-down sizing at a fixed 20% budget
print("\n(f) If <30 gets its own threshold so its TPR matches the rest, total flags fixed at the baseline count (scores unchanged)")
for split in ("train", "val"):
    y, p = Y[split], P[split]; young = (GRP[split]["age_band"] == "<30").to_numpy()
    n_flag = int((p > thr).sum())
    base_rest = (p > thr)[~young & (y == 1)].mean(); base_young = (p > thr)[young & (y == 1)].mean()
    best = None
    py = np.sort(p[young])[::-1]; pr = np.sort(p[~young])[::-1]
    for k in range(0, int(young.sum()) + 1):                     # k flags given to <30, the rest of the budget to the others
        if n_flag - k > len(pr) or n_flag - k < 1: continue
        ty = py[k - 1] if k > 0 else np.inf; tr_ = pr[n_flag - k - 1]
        tpr_y = (p[young & (y == 1)] >= ty).mean(); tpr_r = (p[~young & (y == 1)] >= tr_).mean()
        if best is None or abs(tpr_y - tpr_r) < best[0]: best = (abs(tpr_y - tpr_r), k, tpr_y, tpr_r)
    print(f"  {split}: baseline flags to <30 = {int((p>thr)[young].sum())} of {n_flag} | TPR <30 {base_young:.3f}, TPR rest {base_rest:.3f}  ->  "
          f"equalised: flags to <30 = {best[1]} | TPR <30 {best[2]:.3f}, TPR rest {best[3]:.3f}  (rest gains {best[3]-base_rest:+.4f}, <30 loses {best[2]-base_young:+.4f})")

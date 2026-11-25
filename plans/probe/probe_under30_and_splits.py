"""Follow-up probe (baseline LogReg only). Preprocessing as in notebook 02.
A. Is the under-30 TPR on the test split driven by a few repeat patients?
B. Does the age gap keep its direction under other patient-level splits (split seeds 0-9)?
C. Test TPR and FPR by group on the project's split, with and without the three heavy under-30 patients.
Usage, from the project root:  python plans/probe/probe_under30_and_splits.py .   (needs pandas >= 2.2 and scikit-learn >= 1.5)
"""
import pathlib, sys, warnings
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.metrics import roc_auc_score
warnings.filterwarnings("ignore")

ROOT = pathlib.Path(sys.argv[1])
pd.set_option("display.width", 220); pd.set_option("display.max_columns", 60)
pd.set_option("display.float_format", lambda v: f"{v:,.3f}")
SPLIT = {"train": 0.70, "val": 0.10, "test": 0.20}
RACE_GROUPS = ["Caucasian", "AfricanAmerican", "Hispanic", "Asian", "Other"]
AGE_GROUPS = ["<30", "30-59", ">=60"]
BUDGET = 0.20

df = pd.read_csv(ROOT / "data" / "raw" / "diabetic_data.csv", na_values=["?"], low_memory=False)
df["y"] = (df["readmitted"] == "<30").astype(int)
df["race_group"] = df["race"].where(df["race"].isin(RACE_GROUPS))
df["age_lower"] = df["age"].str.extract(r"\[(\d+)-")[0].astype(int)
df["age_band"] = np.where(df["age_lower"] < 30, "<30", np.where(df["age_lower"] < 60, "30-59", ">=60"))
excl = (df["discharge_disposition_id"].isin([11, 13, 14, 19, 20, 21]) | (df["gender"] == "Unknown/Invalid") | df["race_group"].isna())
cohort = df[~excl].reset_index(drop=True)

def icd9_group(code):
    if pd.isna(code): return "Unknown"
    s = str(code)
    if s[0] in "VE": return "Other"
    n = int(float(s))
    if n == 250: return "Diabetes"
    if 390 <= n <= 459 or n == 785: return "Circulatory"
    if 460 <= n <= 519 or n == 786: return "Respiratory"
    if 520 <= n <= 579 or n == 787: return "Digestive"
    if 800 <= n <= 999: return "Injury"
    if 710 <= n <= 739: return "Musculoskeletal"
    if 580 <= n <= 629 or n == 788: return "Genitourinary"
    if 140 <= n <= 239: return "Neoplasms"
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
for c in NUM_COLS[1:]: feat[c] = cohort[c]
feat["gender_male"] = (cohort["gender"] == "Male").astype(int)
feat["change_any"] = (cohort["change"] == "Ch").astype(int)
feat["diabetes_med"] = (cohort["diabetesMed"] == "Yes").astype(int)
for c in ID_CAT: feat[c] = cohort[c].astype(int).astype(str)
for c in DIAG: feat[c] = cohort[c].map(icd9_group)
for c in LAB: feat[c] = cohort[c].fillna("NotMeasured").astype(str)
for c in MED_COLS: feat[c] = cohort[c].astype(str)
CAT_COLS = ID_CAT + DIAG + LAB + MED_COLS
pat_race = cohort.groupby("patient_nbr")["race_group"].first()

def run(split_seed):
    p_train, p_rest = train_test_split(pat_race.index.to_numpy(), test_size=0.30, stratify=pat_race.to_numpy(), random_state=split_seed)
    p_val, p_test = train_test_split(p_rest, test_size=SPLIT["test"] / (SPLIT["val"] + SPLIT["test"]), stratify=pat_race.loc[p_rest].to_numpy(), random_state=split_seed)
    split_of = pd.Series("train", index=pat_race.index); split_of.loc[p_val] = "val"; split_of.loc[p_test] = "test"
    sp = cohort["patient_nbr"].map(split_of).to_numpy()
    idx = {s: np.flatnonzero(sp == s) for s in ("train", "val", "test")}
    ohe = OneHotEncoder(min_frequency=100, handle_unknown="infrequent_if_exist", sparse_output=False).fit(feat.iloc[idx["train"]][CAT_COLS])
    scaler = StandardScaler().fit(feat.iloc[idx["train"]][NUM_COLS])
    def encode(rows):
        f = feat.iloc[rows]
        return np.hstack([scaler.transform(f[NUM_COLS]), f[BIN_COLS].to_numpy(float), ohe.transform(f[CAT_COLS])]).astype(np.float32)
    X = {s: encode(idx[s]) for s in idx}
    keep = X["train"].std(axis=0) > 0
    X = {s: X[s][:, keep] for s in X}
    Y = {s: cohort["y"].to_numpy()[idx[s]] for s in idx}
    G = {s: cohort.iloc[idx[s]].reset_index(drop=True) for s in idx}
    m = LogisticRegression(C=1.0, max_iter=3000).fit(X["train"], Y["train"])
    P = {s: m.predict_proba(X[s])[:, 1] for s in X}
    thr = float(np.quantile(P["val"], 1 - BUDGET))
    H = {s: (P[s] > thr).astype(int) for s in P}
    return Y, G, P, H, dict(zip(["age_mid_coef"], [float(m.coef_[0][0])]))

def tprs(y, h, g, order):
    return [h[(g == k) & (y == 1)].mean() for k in order]

# ------------------------------------------------------------------ A. split seed 0: who are the under-30 positives?
Y, G, P, H, extra = run(0)
print("A. SPLIT_SEED = 0 (the project's split). Under-30 group, per split.  [age_mid coefficient of the LogReg: %+.3f]" % extra["age_mid_coef"])
rows = []
for s in ("train", "val", "test"):
    g = G[s]; y, h = Y[s], H[s]
    young = (g["age_band"] == "<30").to_numpy()
    d = pd.DataFrame({"pat": g["patient_nbr"].to_numpy()[young], "y": y[young], "h": h[young], "tp": (y[young] * h[young])})
    per = d.groupby("pat").agg(enc=("y", "size"), pos=("y", "sum"), tp=("tp", "sum")).sort_values("pos", ascending=False)
    n_pos = int(per.pos.sum())
    row = dict(split=s, patients=len(per), encounters=int(per.enc.sum()), enc_per_patient=per.enc.sum() / len(per), positives=n_pos, base_rate=d.y.mean(),
               patients_with_pos=int((per.pos > 0).sum()), max_pos_one_patient=int(per.pos.max()),
               top3_share_of_pos=per.pos.head(3).sum() / n_pos, top5_share_of_pos=per.pos.head(5).sum() / n_pos,
               TPR=per.tp.sum() / n_pos)
    for k in (1, 3, 5):
        rest = per.iloc[k:]; row[f"TPR_drop_top{k}"] = rest.tp.sum() / rest.pos.sum()
    pp = per[per.pos > 0]; row["TPR_patient_macro"] = (pp.tp / pp.pos).mean()
    rows.append(row)
    if s == "test":
        print("   test split, the 8 under-30 patients with most positive encounters (enc / positives / true positives):")
        print("   ", [(int(r.enc), int(r.pos), int(r.tp)) for r in per.head(8).itertuples()])
print(pd.DataFrame(rows).set_index("split").T.to_string())

print("\n   Same table for the other two age groups on TEST (reference):")
rows = []
for band in ("30-59", ">=60"):
    g = G["test"]; y, h = Y["test"], H["test"]; mk = (g["age_band"] == band).to_numpy()
    d = pd.DataFrame({"pat": g["patient_nbr"].to_numpy()[mk], "y": y[mk], "tp": (y[mk] * h[mk])})
    per = d.groupby("pat").agg(enc=("y", "size"), pos=("y", "sum"), tp=("tp", "sum")).sort_values("pos", ascending=False)
    pp = per[per.pos > 0]
    rows.append(dict(band=band, patients=len(per), positives=int(per.pos.sum()), patients_with_pos=len(pp), max_pos_one_patient=int(per.pos.max()),
                     top5_share_of_pos=per.pos.head(5).sum() / per.pos.sum(), TPR=per.tp.sum() / per.pos.sum(), TPR_patient_macro=(pp.tp / pp.pos).mean()))
print(pd.DataFrame(rows).set_index("band").T.to_string())

# ------------------------------------------------------------------ B. other patient-level splits
print("\nB. Same pipeline, 10 different patient-level split seeds (LogReg, top-20% threshold from each split's validation set)")
rows = []
pooled = {k: [0, 0] for k in AGE_GROUPS}
for seed in range(10):
    if seed > 0: Y, G, P, H, extra = run(seed)
    r = dict(split_seed=seed, AUROC=roc_auc_score(Y["test"], P["test"]))
    for s in ("val", "test"):
        g = G[s]["age_band"].to_numpy(); t = tprs(Y[s], H[s], g, AGE_GROUPS)
        r[f"{s}_n+_<30"] = int(((g == "<30") & (Y[s] == 1)).sum())
        for k, v in zip(AGE_GROUPS, t): r[f"{s}_TPR_{k}"] = v
        r[f"{s}_age_gap"] = max(t) - min(t); r[f"{s}_top"] = AGE_GROUPS[int(np.argmax(t))]; r[f"{s}_low"] = AGE_GROUPS[int(np.argmin(t))]
        if s == "test":
            for k in AGE_GROUPS:
                mk = (g == k) & (Y[s] == 1); pooled[k][0] += int(H[s][mk].sum()); pooled[k][1] += int(mk.sum())
    g2 = G["test"]["race_group"].to_numpy(); t2 = tprs(Y["test"], H["test"], g2, RACE_GROUPS[:2]); r["test_race2_TPRgap"] = abs(t2[0] - t2[1])
    rows.append(r)
out = pd.DataFrame(rows).set_index("split_seed")
print(out.to_string())
print("\n   mean over 10 splits:", {c: round(float(out[c].mean()), 3) for c in out.columns if out[c].dtype.kind == "f"})
print("   std  over 10 splits:", {c: round(float(out[c].std(ddof=1)), 3) for c in ["test_TPR_<30", "test_TPR_30-59", "test_TPR_>=60", "test_age_gap", "test_race2_TPRgap"]})
print("   test TPR pooled over the 10 test splits (overlapping patients, descriptive only):", {k: f"{a}/{b} = {a/b:.3f}" for k, (a, b) in pooled.items()})

# ------------------------------------------------------------------ C. baseline on the project's split: TPR and FPR by group on test
print("\nC. Baseline LogReg on SPLIT_SEED = 0: test TPR / FPR by group, with and without the three heavy under-30 patients")
Y, G, P, H, extra = run(0)
def table(split, col, order, drop=None):
    g = G[split]; y, h = Y[split], H[split]; keep = np.ones(len(y), bool) if drop is None else ~g["patient_nbr"].isin(drop).to_numpy()
    rows = []
    for k in order:
        m = (g[col] == k).to_numpy() & keep
        rows.append(dict(group=k, n=int(m.sum()), n_pos=int((m & (y == 1)).sum()), flagged=h[m].mean(), TPR=h[m & (y == 1)].mean(), FPR=h[m & (y == 0)].mean()))
    t = pd.DataFrame(rows).set_index("group")
    return t, t.TPR.max() - t.TPR.min(), t.FPR.max() - t.FPR.min()
y, h = Y["test"], H["test"]
print(f"TEST overall: TPR {h[y==1].mean():.4f} FPR {h[y==0].mean():.4f} bal.acc {0.5*(h[y==1].mean()+1-h[y==0].mean()):.4f}")
for col, order in (("age_band", AGE_GROUPS), ("race_group", RACE_GROUPS), ("gender", ["Female", "Male"])):
    t, a, b = table("test", col, order); print(t.to_string()); print(f"   TPR gap {a:.4f} | FPR gap {b:.4f} | equalized-odds gap {max(a,b):.4f}")
t, a, b = table("test", "race_group", RACE_GROUPS[:2]); print(f"race, Caucasian vs AfricanAmerican only: TPR gap {a:.4f} | FPR gap {b:.4f}")
g = G["test"]; young = g[g["age_band"] == "<30"]
heavy = young.assign(y=Y["test"][young.index]).groupby("patient_nbr")["y"].sum().sort_values(ascending=False).head(3).index
t, a, b = table("test", "age_band", AGE_GROUPS, drop=heavy)
print("\nTEST by age WITHOUT the three under-30 patients holding most positives:"); print(t.to_string()); print(f"   TPR gap {a:.4f} | FPR gap {b:.4f}")
c_ = cohort[cohort["age_band"] == "<30"].groupby("patient_nbr").agg(n=("y", "size"), pos=("y", "sum"))
print("under-30 patients in whole cohort:", len(c_), "| with >=10 encounters:", int((c_.n >= 10).sum()), "| positives in whole cohort:", int(c_.pos.sum()),
      "| held by the three heavy test patients:", int(c_.loc[heavy, "pos"].sum()))

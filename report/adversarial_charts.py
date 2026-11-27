"""Slide charts for the baseline and adversarial-debiasing results.

Reads the files notebook 05 writes to results/adversarial/, the baseline gap table printed by notebook 02
(copied below) and, for chart 7, notebook 05b's results/adversarial_logreg_xgboost/. Writes seven PNGs to
figures/slides/ (six if notebook 05b has not been run). Run from the project root:

    python report/adversarial_charts.py
"""
import json
import pathlib
import textwrap

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

ROOT = pathlib.Path(__file__).resolve().parent.parent
RES = ROOT / "results" / "adversarial"
OUT = ROOT / "figures" / "slides"
OUT.mkdir(parents=True, exist_ok=True)

INK, MUTED, GRID, LIGHT = "#0b0b0b", "#52514e", "#e5e7eb", "#b4b2ad"
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
plt.rcParams.update({"figure.facecolor": "white", "axes.facecolor": "white", "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                     "xtick.color": MUTED, "ytick.color": MUTED, "text.color": INK, "font.size": 12, "axes.titlesize": 13,
                     "axes.titleweight": "bold", "legend.frameon": False, "legend.fontsize": 11, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True})
SIZE, DPI = (12, 6.4), 200


def save(fig, name, note):
    fig.text(0.01, -0.02, textwrap.fill(note, 150), fontsize=9, color=MUTED, ha="left", va="top")
    fig.savefig(OUT / name, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print("wrote", OUT / name)


val = pd.read_csv(RES / "val_grid.csv")
paired = pd.read_csv(RES / "test_paired.csv")
test = pd.read_csv(RES / "test_frozen.csv")
robust = pd.read_csv(RES / "robustness_splits.csv")
fresh = pd.read_csv(RES / "fresh_audit_val.csv")
frozen = json.loads((RES / "frozen.json").read_text())
FROZEN_RACE = frozen["selection"]["race"]["frozen_config"]          # lam=3
LAM_RACE = FROZEN_RACE.split("=")[1]

# ------------------------------------------------------------------ 1. baselines: recall gap against chance (notebook 02)
# Notebook 02, cell 20 output (test set, five seeds): equal-opportunity gap = max - min recall over the groups,
# with the permutation test's chance median and 95th percentile (seed 0).
NB02 = pd.DataFrame([
    ("race", "Logistic regression", 0.1223, 0.0000, 0.1976, 0.3972), ("race", "Random forest", 0.2142, 0.0122, 0.2093, 0.4150),
    ("race", "XGBoost", 0.1745, 0.0140, 0.2050, 0.4084), ("race", "MLP", 0.1748, 0.0721, 0.2044, 0.4095),
    ("age", "Logistic regression", 0.3429, 0.0000, 0.0731, 0.1835), ("age", "Random forest", 0.3969, 0.0162, 0.0760, 0.1923),
    ("age", "XGBoost", 0.3757, 0.0274, 0.0754, 0.1892), ("age", "MLP", 0.3452, 0.0108, 0.0743, 0.1844)],
    columns=["attr", "model", "gap", "std", "chance_median", "chance_95"])
fig, axes = plt.subplots(1, 2, figsize=SIZE, sharey=True)
models = list(NB02.model.unique())[::-1]
for ax, attr, title in zip(axes, ["age", "race"], ["Age (3 groups)", "Race (5 groups)"]):
    d = NB02[NB02.attr == attr].set_index("model").loc[models]
    y = np.arange(len(models))
    ax.hlines(y, d.chance_median, d.chance_95, color=LIGHT, lw=9, zorder=1)
    ax.plot(d.chance_median, y, "|", color=MUTED, ms=14, mew=2, zorder=2)
    ax.errorbar(d.gap, y, xerr=d["std"], fmt="o", color=BLUE, ms=9, capsize=4, lw=2, zorder=3)
    for yi, g in zip(y, d.gap):
        ax.annotate(f"{g:.2f}", (g, yi), xytext=(0, 9), textcoords="offset points", ha="center", fontsize=11, color=INK)
    ax.set_yticks(y); ax.set_yticklabels(models); ax.set_xlim(0, 0.5); ax.grid(axis="y", visible=False)
    ax.set_title(title, loc="left"); ax.set_xlabel("recall gap (largest − smallest group recall), test")
fig.legend(handles=[Line2D([], [], color=BLUE, marker="o", ls="", ms=9, label="observed gap (mean ± std over 5 seeds)"),
                    Line2D([], [], color=LIGHT, lw=9, label="chance range: shuffled group labels, median to 95th percentile")],
           loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.0))
fig.suptitle("Baselines: the age gap is far above chance, the race gap is not", y=1.07, fontsize=15, fontweight="bold")
save(fig, "01_baselines_gap_vs_chance.png", "Source: notebook 02 (test set, 19,545 encounters, top 20 % flagged). The age gap comes from the under-30 group (90 positives).")

# ------------------------------------------------------------------ 2. validation trade-off
fig, axes = plt.subplots(1, 2, figsize=SIZE, gridspec_kw=dict(wspace=0.3))
for ax, target in zip(axes, ["age", "race"]):
    v = val[val.target == target]
    m = v.groupby("config", sort=False).mean(numeric_only=True)
    base = m.loc["baseline"]
    dx, gy = m.bal_acc - base.bal_acc, m[f"sel_gap_{target}"]
    main = [c for c in m.index if c.startswith("lam=") and c != "lam=0"]
    revised = [c for c in m.index if "," in c]
    ax.axvspan(-0.1, -0.01, color=GRID, alpha=0.6, zorder=0)
    ax.axvline(-0.01, color=MUTED, ls=":", lw=1.5)
    ax.axhline(base[f"sel_gap_{target}"], color=MUTED, lw=1.2, zorder=1)
    if revised:
        ax.scatter(dx[revised], gy[revised], s=55, facecolors="none", edgecolors=LIGHT, lw=1.5, zorder=2)
    ax.plot(dx[main], gy[main], "-o", color=BLUE, ms=8, lw=2, zorder=3)
    pick = frozen["selection"][target]["frozen_config"]
    for c in main:
        if c != pick:
            ax.annotate(c.split("=")[1], (dx[c], gy[c]), xytext=(6, 4), textcoords="offset points", fontsize=10, color=INK)
    ax.scatter([0], [base[f"sel_gap_{target}"]], marker="s", s=90, color=MUTED, zorder=4)
    ax.scatter([dx["lam=0"]], [gy["lam=0"]], marker="D", s=80, color=ORANGE, zorder=4)
    if pick != "baseline":
        ax.scatter([dx[pick]], [gy[pick]], s=330, facecolors="none", edgecolors=INK, lw=1.8, zorder=5)
        ax.annotate(f"frozen: λ = {pick.split('=')[1]}", (dx[pick], gy[pick]), xytext=(14, -18), textcoords="offset points", fontsize=11, fontweight="bold")
    ax.set_xlim(-0.05 if target == "age" else -0.035, 0.004)
    ax.set_xticks(np.arange(-0.05 if target == "age" else -0.03, 0.001, 0.01)); ax.xaxis.set_major_formatter(lambda v, _: f"{v:+.2f}" if abs(v) > 1e-9 else "0")
    ax.text(-0.0105, ax.get_ylim()[0], "outside the\naccuracy limit ", ha="right", va="bottom", fontsize=10, color=MUTED)
    groups = "30-59 vs >=60" if target == "age" else "Caucasian vs African-American"
    verdict = "baseline kept" if pick == "baseline" else f"λ = {pick.split('=')[1]} frozen"
    ax.set_title(f"{target.capitalize()}: {verdict}", loc="left"); ax.set_xlabel("balanced accuracy change vs baseline (validation)")
    ax.set_ylabel(f"equalized-odds gap, {groups}")
fig.legend(handles=[Line2D([], [], color=BLUE, marker="o", lw=2, ms=8, label="adversarial, λ labelled"),
                    Line2D([], [], color=LIGHT, marker="o", ls="", mfc="none", ms=8, label="revised age adversaries (section 5b)"),
                    Line2D([], [], color=MUTED, marker="s", ls="", ms=9, label="baseline MLP"),
                    Line2D([], [], color=ORANGE, marker="D", ls="", ms=8, label="λ = 0 control (extra training only)")],
           loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.0))
fig.suptitle("Validation trade-off: lower is fairer, further left costs accuracy", y=1.07, fontsize=15, fontweight="bold")
save(fig, "02_validation_tradeoff.png", "Mean over 5 seeds, validation set. Selection: smallest gap with balanced accuracy at most 0.01 and every selection-group recall at most 0.05 below the baseline.")

# ------------------------------------------------------------------ 3. test: paired differences
ROWS = [("age eqodds_gap", "Age, 3 groups"), ("age (30-59 vs >=60) eqodds_gap", "Age, 30-59 vs >=60"),
        ("race (Caucasian vs AfricanAmerican) eqodds_gap", "Race, Caucasian vs African-American"),
        ("race eqodds_gap", "Race, 5 groups"), ("sex eqodds_gap", "Sex")]
PAIRS = [("frozen − baseline", BLUE, "o", f"adversarial (λ = {LAM_RACE}) − baseline"),
         ("frozen − control", AQUA, "^", f"adversarial (λ = {LAM_RACE}) − control"),
         ("control − baseline", ORANGE, "D", "control − baseline")]
p = paired[paired.target == "race"]
fig, ax = plt.subplots(figsize=SIZE)
for i, (comp, label) in enumerate(ROWS):
    for j, (pair, color, marker, _) in enumerate(PAIRS):
        r = p[(p.comparison == comp) & (p.pair == pair)].iloc[0]
        y = len(ROWS) - 1 - i + (1 - j) * 0.22
        excl = r.lo > 0 or r.hi < 0
        ax.hlines(y, r.lo, r.hi, color=color, lw=3 if excl else 2)
        ax.plot(r["diff"], y, marker, color=color, ms=9 if excl else 8, mec=INK if excl else color, mew=1.5 if excl else 1)
        if excl:
            ax.annotate(f"{r['diff']:+.3f}  [{r.lo:+.3f}, {r.hi:+.3f}]", (r.hi, y), xytext=(8, -4), textcoords="offset points",
                        fontsize=10, fontweight="bold")
ax.axvline(0, color=INK, lw=1.2)
ax.set_yticks(range(len(ROWS))); ax.set_yticklabels([l for _, l in ROWS][::-1]); ax.grid(axis="y", visible=False)
ax.set_xlabel("← gap smaller        change in equalized-odds gap on test (95 % patient-level bootstrap interval)        gap larger →")
fig.legend(handles=[Line2D([], [], color=c, marker=mk, lw=2, ms=8, label=lab) for _, c, mk, lab in PAIRS],
           loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.0))
fig.suptitle(f"Test: the race adversary narrows no gap and widens the age gap", y=1.07, fontsize=15, fontweight="bold")
save(fig, "03_test_paired_differences.png", "Race target, frozen λ chosen on validation. Five seeds, gap averaged over seeds in each of 1,000 patient resamples. "
     "Labelled: intervals that exclude zero (2 of the 15 shown; not pre-specified, no multiplicity adjustment).")

# ------------------------------------------------------------------ 4. test: recall and false alarms by age group
AGES, NPOS = ["<30", "30-59", ">=60"], {"<30": 90, "30-59": 607, ">=60": 1503}
MODELS = [("baseline", MUTED, "s", "baseline MLP"), ("control", ORANGE, "D", "λ = 0 control"),
          (f"frozen ({FROZEN_RACE})", BLUE, "o", f"race adversary, λ = {LAM_RACE}")]
t = test[test.target == "race"].groupby("role").mean(numeric_only=True)
fig, axes = plt.subplots(1, 2, figsize=SIZE)
for ax, (metric, title) in zip(axes, [("TPR", "Recall (readmissions flagged)"), ("FPR", "False-alarm rate")]):
    x = np.arange(len(AGES))
    for k, (role, color, marker, _) in enumerate(MODELS):
        vals = [t.loc[role, f"{metric}_age_{a}"] for a in AGES]
        ax.plot(x + (k - 1) * 0.18, vals, marker, color=color, ms=10, ls="")
        if role.startswith("frozen") or role == "baseline":
            right = role.startswith("frozen")
            for xi, vi in zip(x + (k - 1) * 0.18, vals):
                ax.annotate(f"{vi:.2f}", (xi, vi), xytext=(10 if right else -10, 0), textcoords="offset points",
                            ha="left" if right else "right", va="center", fontsize=10)
    ax.set_xticks(x); ax.set_xticklabels([f"{a}\nn+ = {NPOS[a]:,}" for a in AGES]); ax.grid(axis="x", visible=False)
    ax.set_title(title, loc="left"); ax.set_ylim(0, 0.9 if metric == "TPR" else 0.3); ax.set_xlim(-0.65, len(AGES) - 0.35)
fig.legend(handles=[Line2D([], [], color=c, marker=mk, ls="", ms=10, label=lab) for _, c, mk, lab in MODELS],
           loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.0))
fig.suptitle("Test by age group: the race adversary shifts recall toward under-30 and away from 60+", y=1.07, fontsize=15, fontweight="bold")
save(fig, "04_test_rates_by_age.png", "Mean over 5 seeds, test set, top 20 % flagged. n+ = readmitted encounters in the group; under-30 recall rests on 90 of them, 57 from three repeat patients.")

# ------------------------------------------------------------------ 5. ten splits
per = robust[robust.target == "race"].groupby(["role", "split_seed"]).mean(numeric_only=True)
PANELS = [("sel_gap_race", "Race gap, Caucasian vs\nAfrican-American", "lower"), ("age_eqodds_gap", "Age gap, 3 groups", "lower"),
          ("bal_acc", "Balanced accuracy", "higher"), ("AUROC", "AUROC", "higher")]
fig, axes = plt.subplots(1, 4, figsize=SIZE)
rng = np.random.default_rng(0)
for ax, (col, title, better) in zip(axes, PANELS):
    d = (per.loc["frozen", col] - per.loc["baseline", col]).to_numpy()
    jitter = rng.uniform(-0.12, 0.12, len(d))
    worse = (d > 0) if better == "lower" else (d < 0)
    ax.scatter(jitter[~worse], d[~worse], s=60, color=BLUE, zorder=3)
    ax.scatter(jitter[worse], d[worse], s=60, facecolors="white", edgecolors=BLUE, lw=1.8, zorder=3)
    ax.axhline(0, color=INK, lw=1.2)
    ax.hlines(d.mean(), -0.3, 0.3, color=INK, lw=2.5)
    ax.set_xlim(-0.6, 0.6); ax.set_xticks([]); ax.grid(axis="x", visible=False)
    ax.set_title(title, loc="center", fontsize=12)
    ax.set_xlabel(f"worse in {int(worse.sum())} of {len(d)} splits", fontsize=11, color=INK)
axes[0].set_ylabel(f"race adversary (λ = {LAM_RACE}) − baseline, per split")
fig.legend(handles=[Line2D([], [], color=BLUE, marker="o", ls="", ms=8, label="better than baseline"),
                    Line2D([], [], color=BLUE, marker="o", ls="", ms=8, mfc="white", mew=1.8, label="worse than baseline"),
                    Line2D([], [], color=INK, lw=2.5, label="mean over splits")], loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.02))
fig.suptitle("Ten patient-level splits: the accuracy cost and the age-gap increase repeat", y=1.09, fontsize=15, fontweight="bold")
plt.tight_layout()
save(fig, "05_robustness_ten_splits.png", "Each dot: one split, mean over seeds 0-2, test set of that split, no retuning. The splits overlap, so the spread is descriptive.")

# ------------------------------------------------------------------ 6. fresh-adversary audit (validation)
fig, axes = plt.subplots(1, 2, figsize=SIZE)
for ax, target, chance in zip(axes, ["age", "race"], [1 / 3, 1 / 5]):
    f = fresh[(fresh.target == target) & ~fresh.config.str.contains(",")].groupby("config", sort=False).mean(numeric_only=True)
    lams = [c for c in f.index if c.startswith("lam=") and c != "lam=0"]
    x = [float(c.split("=")[1]) for c in lams]
    ax.plot(x, f.loc[lams, "own_adversary"], "-o", color=BLUE, lw=2, ms=8)
    ax.plot(x, f.loc[lams, "fresh_adversary"], "-^", color=AQUA, lw=2, ms=9)
    ax.axhline(f.loc["baseline", "fresh_adversary"], color=MUTED, lw=1.2)
    ax.axhline(chance, color=MUTED, lw=1.5, ls=":")
    ax.text(x[-1] * 1.3, f.loc["baseline", "fresh_adversary"], "fresh adversary\non the baseline", va="bottom", fontsize=10, color=MUTED)
    ax.text(x[-1] * 1.3, chance, "chance", va="bottom", fontsize=10, color=MUTED)
    ax.set_xscale("log"); ax.set_xticks(x); ax.set_xticklabels([f"{v:g}" for v in x]); ax.set_xlim(x[0] * 0.7, x[-1] * 4.5)
    ax.set_title(f"Target: {target}", loc="left"); ax.set_xlabel("adversarial weight λ (log scale)")
    ax.set_ylabel("balanced accuracy at recognising the group")
fig.legend(handles=[Line2D([], [], color=BLUE, marker="o", lw=2, ms=8, label="adversary trained alongside the predictor"),
                    Line2D([], [], color=AQUA, marker="^", lw=2, ms=9, label="fresh adversary trained after the fact")],
           loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.0))
fig.suptitle("Age: the predictor fools its own adversary, a fresh one still finds age", y=1.07, fontsize=15, fontweight="bold")
save(fig, "06_fresh_adversary_audit.png", "Validation set, mean over 5 seeds. The adversary sees the score and the true label; race was near chance from the start.")

# ------------------------------------------------------------------ 7. one method, four models (notebook 05b)
RES_B = ROOT / "results" / "adversarial_logreg_xgboost"
if (RES_B / "test_paired.csv").exists():
    COMP = "race (Caucasian vs AfricanAmerican) eqodds_gap"
    FOUR = [("logreg", "Logistic regression"), ("rf", "Random forest"), ("xgboost", "XGBoost"), ("mlp", "MLP")]
    frozen_b = json.loads((RES_B / "frozen.json").read_text())
    lam_of = {m: frozen_b["models"][m]["selection"]["race"]["frozen_config"].split("=")[1] for m in ("logreg", "xgboost")} | {"mlp": LAM_RACE}
    pb = pd.read_csv(RES_B / "test_paired.csv")
    pairs_all = pd.concat([pb, paired.assign(model="mlp")], ignore_index=True)
    pairs_all = pairs_all[(pairs_all.target == "race") & (pairs_all.comparison == COMP) & (pairs_all.pair == "frozen − baseline")].set_index("model")
    rb = pd.read_csv(RES_B / "robustness_splits.csv")
    rob_all = pd.concat([rb, robust.assign(model="mlp")], ignore_index=True)
    rob_all = rob_all[rob_all.target == "race"].groupby(["model", "role", "split_seed"]).sel_gap_race.mean()
    fig, axes = plt.subplots(1, 2, figsize=SIZE, sharey=True, gridspec_kw=dict(wspace=0.08))
    y = {m: len(FOUR) - 1 - i for i, (m, _) in enumerate(FOUR)}
    for ax, panel in zip(axes, ["test", "splits"]):
        for m, name in FOUR:
            if m == "rf":
                ax.text(0, y[m], "not applicable: not trained by gradients", ha="center", va="center", fontsize=11, color=MUTED,
                        bbox=dict(fc="white", ec="none", pad=2), zorder=4)
                continue
            if panel == "test":
                r = pairs_all.loc[m]; mid, lo, hi = r["diff"], r.lo, r.hi
                label = f"{mid:+.3f}  [{lo:+.3f}, {hi:+.3f}]"
            else:
                d = (rob_all.loc[(m, "frozen")] - rob_all.loc[(m, "baseline")]).to_numpy()
                mid, sd = d.mean(), d.std(ddof=1); lo, hi = mid - sd, mid + sd
                label = f"{mid:+.4f} ± {sd:.4f}, lower in {int((d < 0).sum())} of {len(d)}"
            ax.hlines(y[m], lo, hi, color=BLUE, lw=2.5)
            ax.plot(mid, y[m], "o", color=BLUE, ms=10)
            ax.annotate(label, (mid, y[m]), xytext=(0, 12), textcoords="offset points", ha="center", fontsize=10, color=INK,
                        bbox=dict(fc="white", ec="none", pad=1), zorder=4)
        ax.axvline(0, color=INK, lw=1.2)
        ax.set_xlim(-0.045, 0.045); ax.grid(axis="y", visible=False)
        ax.xaxis.set_major_formatter(lambda v, _: f"{v:+.2f}" if abs(v) > 1e-9 else "0")
        ax.set_title("Test split: 95 % patient-level bootstrap interval" if panel == "test" else "Ten splits: mean ± std of the per-split difference",
                     loc="left", fontsize=12)
        ax.set_xlabel("← gap smaller      adversarial − baseline      gap larger →")
    axes[0].set_yticks(list(y.values())); axes[0].set_yticklabels([f"{n}\n(λ = {lam_of[m]})" if m in lam_of else n for m, n in FOUR])
    axes[0].set_ylim(-0.6, len(FOUR) - 0.4)
    fig.suptitle("One method, four models: no measurable narrowing of the race gap", y=1.02, fontsize=15, fontweight="bold")
    save(fig, "07_four_models_race_gap.png", "Equalized-odds gap between Caucasian and African-American patients, the pre-specified comparison; λ frozen on validation per model "
         "(notebooks 05 and 05b). Test split: five seeds, 1,000 patient resamples. Ten splits: seeds 0-2 per split; the splits overlap. "
         "Age target: no adversarial configuration was frozen for any model, so the baseline is kept.")

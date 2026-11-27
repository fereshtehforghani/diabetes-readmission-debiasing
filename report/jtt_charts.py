"""Slide charts for the Just Train Twice results (notebook 04).

Reads only the files notebook 04 writes to results/jtt/ and writes four PNGs to figures/slides/. Computes no new test
metric: every number drawn is a value from those files, or a difference of two of them. Run from the project root:

    python report/jtt_charts.py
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
from matplotlib.patches import Patch

ROOT = pathlib.Path(__file__).resolve().parent.parent
RES = ROOT / "results" / "jtt"
OUT = ROOT / "figures" / "slides"
OUT.mkdir(parents=True, exist_ok=True)

# the style of report/adversarial_charts.py
INK, MUTED, GRID, LIGHT = "#0b0b0b", "#52514e", "#e5e7eb", "#b4b2ad"
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
SHADE = "#f1f0ec"
plt.rcParams.update({"figure.facecolor": "white", "axes.facecolor": "white", "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                     "xtick.color": MUTED, "ytick.color": MUTED, "text.color": INK, "font.size": 12, "axes.titlesize": 13,
                     "axes.titleweight": "bold", "legend.frameon": False, "legend.fontsize": 11, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True})
SIZE, DPI = (12, 6.4), 200

MODELS = ["logreg", "rf", "xgb", "mlp"]
LABEL = {"logreg": "Logistic regression", "rf": "Random forest", "xgb": "XGBoost", "mlp": "MLP"}
TARGET_C = {"race": BLUE, "age": ORANGE}                        # as in notebook 04's test figures
MODEL_C = {"logreg": "#2b2b28", "rf": AQUA, "xgb": "#7b52c7", "mlp": "#c98a00"}
MODEL_M = {"logreg": "o", "rf": "s", "xgb": "D", "mlp": "^"}
TAU_TXT = {"tau_05": "τ = 0.5", "tau_top20": "τ top-20 %", "tau_ba": "τ bal. acc."}


def save(fig, name, note):
    fig.text(0.01, -0.02, textwrap.fill(note, 150), fontsize=9, color=MUTED, ha="left", va="top")
    fig.savefig(OUT / name, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print("wrote", OUT / name)


def read(model, name):
    return pd.read_csv(RES / model / name)


def cfg_txt(cfg):
    tau, lam = cfg.rsplit("_lam", 1)
    return f"{TAU_TXT[tau]}, λ = {lam}"


def pct(v):
    return f"{100 * v:.0f} %"


def pct_range(vals):
    lo, hi = (f"{100 * v:.0f}" for v in (min(vals), max(vals)))
    return f"{lo} %" if lo == hi else f"{lo}–{hi} %"


FROZEN = {m: json.loads((RES / m / "frozen.json").read_text()) for m in MODELS}
SUMMARY = pd.read_csv(RES / "summary_test.csv").set_index(["model", "target"])

# ------------------------------------------------------------------ 1. error sets at the top-20 % threshold
size = pd.concat([read(m, "error_set_size.csv") for m in MODELS])
size = size[size.tau_name == "tau_top20"].groupby(["model", "identification"])[["share_of_positives_in_E", "share_of_negatives_in_E"]].mean()
comp = pd.concat([read(m, "error_set_composition.csv") for m in MODELS])
comp = comp[(comp.tau_name == "tau_top20") & (comp.attribute == "age")].groupby(["model", "group"])[
    ["over_representation", "share_of_group_neg_in_E"]].mean()
auc = pd.concat([read(m, "identification_auroc.csv") for m in MODELS]).groupby("model")[["train_AUROC_in_sample", "train_AUROC_oob", "val_AUROC"]].mean()

ROWS = [("logreg", "in_sample", "Logistic regression"),
        ("rf", "oob", f"Random forest, out-of-bag\n(train AUROC {auc.loc['rf', 'train_AUROC_oob']:.2f}, validation {auc.loc['rf', 'val_AUROC']:.2f})"),
        ("rf", "in_sample", f"Random forest, in-sample: not used\n(train AUROC {auc.loc['rf', 'train_AUROC_in_sample']:.2f})"),
        ("xgb", "in_sample", "XGBoost"), ("mlp", "in_sample", "MLP")]
fig, (ax, ax2) = plt.subplots(1, 2, figsize=SIZE, gridspec_kw=dict(width_ratios=[1.35, 1], wspace=0.55))
y = np.arange(len(ROWS))[::-1].astype(float)
h = 0.36
for yi, (m, ident, _) in zip(y, ROWS):
    r = size.loc[(m, ident)]
    unused = (m, ident) == ("rf", "in_sample")
    for k, (col, color) in enumerate((("share_of_positives_in_E", AQUA), ("share_of_negatives_in_E", MUTED))):
        yy = yi + (0.5 - k) * h
        ax.barh(yy, r[col], height=h * 0.92, color="white" if unused else color, edgecolor=color, hatch="///" if unused else None,
                lw=1.4, zorder=2)
        ax.text(r[col] + 0.012, yy, pct(r[col]), va="center", ha="left", fontsize=12, color=MUTED if unused else INK)
ax.set_yticks(y); ax.set_yticklabels([lab for *_, lab in ROWS], fontsize=12)
for tl, (m, ident, _) in zip(ax.get_yticklabels(), ROWS):
    tl.set_color(MUTED if (m, ident) == ("rf", "in_sample") else INK)
ax.set_xlim(0, 0.75); ax.xaxis.set_major_formatter(lambda v, _: f"{100 * v:.0f} %"); ax.grid(axis="y", visible=False)
ax.set_xlabel("share of the training class that is in E")
ax.set_title("What E holds", loc="left")

ages = [("<30", LIGHT, 8, "under 30"), ("30-59", MUTED, 8, "30-59"), (">=60", ORANGE, 11, "60 and over")]
ym = np.arange(len(MODELS))[::-1].astype(float)
ax2.axvline(1.0, color=INK, lw=1.2, zorder=1)
for yi, m in zip(ym, MODELS):
    vals = [comp.loc[(m, g), "over_representation"] for g, *_ in ages]
    ax2.hlines(yi, min(vals), max(vals), color=GRID, lw=2, zorder=1)
    for (g, color, ms, _), v in zip(ages, vals):
        ax2.plot(v, yi, "o", color=color, ms=ms, zorder=3, mec="white", mew=1)
    ax2.annotate(f"{vals[-1]:.2f}", (vals[-1], yi), xytext=(9, 0), textcoords="offset points", va="center", fontsize=12,
                 fontweight="bold", color=ORANGE)
ax2.set_yticks(ym); ax2.set_yticklabels([LABEL[m] for m in MODELS], fontsize=12)
for tl in ax2.get_yticklabels():
    tl.set_color(INK)
ax2.set_xlim(0.45, 1.3); ax2.set_ylim(-0.6, len(MODELS) + 0.45); ax2.grid(axis="y", visible=False)
ax2.set_xlabel("share of E ÷ share of the training set")
ax2.set_title("Who is in E, by age", loc="left")
ax2.text(1.0, -0.55, " in proportion", ha="left", va="bottom", fontsize=10.5, color=MUTED)
neg60 = [comp.loc[(m, ">=60"), "share_of_group_neg_in_E"] for m in MODELS]
neg3059 = [comp.loc[(m, "30-59"), "share_of_group_neg_in_E"] for m in MODELS]
ax2.text(0.47, len(MODELS) + 0.38, f"60+ through false alarms:\n{pct_range(neg60)} of their non-readmissions\nare in E, against {pct_range(neg3059)} for 30-59",
         fontsize=10.5, color=MUTED, va="top", ha="left")
fig.legend(handles=[Patch(facecolor=AQUA, label="readmissions in E (missed by the baseline)"),
                    Patch(facecolor=MUTED, label="non-readmissions in E (false alarms)"),
                    Line2D([], [], color=ORANGE, marker="o", ls="", ms=10, label="60 and over"),
                    Line2D([], [], color=MUTED, marker="o", ls="", ms=8, label="30-59"),
                    Line2D([], [], color=LIGHT, marker="o", ls="", ms=8, label="under 30")],
           loc="upper center", ncol=5, bbox_to_anchor=(0.5, 1.0), fontsize=10.5, columnspacing=1.2, handletextpad=0.5)
pos = [size.loc[(m, i), "share_of_positives_in_E"] for m, i, _ in ROWS if (m, i) != ("rf", "in_sample")]
neg = [size.loc[(m, i), "share_of_negatives_in_E"] for m, i, _ in ROWS if (m, i) != ("rf", "in_sample")]
fig.suptitle(f"Stage 1: E holds {pct_range(pos)} of the readmissions, {pct_range(neg)} of the rest, and too many patients aged 60+",
             y=1.07, fontsize=15, fontweight="bold")
save(fig, "jtt_01_error_sets.png", "Training split (67,793 encounters), error set E = training encounters the baseline gets wrong at its own top-20 % "
     "validation threshold; mean over seeds 0-4 (logistic regression: one fit). Random forest: E is built from out-of-bag scores, because "
     "in-sample forest scores are pulled towards each encounter's own label. Caucasian and African-American encounters are in E in proportion (0.96-1.04).")

# ------------------------------------------------------------------ 2. validation AUROC against λ at the top-20 % threshold
LAMS = [1.0, 1.1, 1.25, 1.5, 2.0, 3.0, 5.0, 10.0, 20.0]
fig, ax = plt.subplots(figsize=SIZE)
ax.axvspan(np.sqrt(2 * 3), 26, color=SHADE, zorder=0)
base = {}
for m in MODELS:
    v = read(m, "val_grid_summary.csv")
    v = v[(v.stat == "mean") & ((v.config == "baseline") | (v.tau_name == "tau_top20"))].set_index("lam").sort_index()
    base[m] = v.loc[1.0, "AUROC"]
    ax.plot(v.index, v.AUROC, "-", color=MODEL_C[m], lw=2.2, zorder=3)
    inv = v.AUROC < 0.5
    ax.plot(v.index[~inv], v.AUROC[~inv], MODEL_M[m], color=MODEL_C[m], ms=8, mec="white", mew=1, zorder=4)
    ax.plot(v.index[inv], v.AUROC[inv], MODEL_M[m], color=MODEL_C[m], ms=8, mfc="white", mew=1.8, zorder=4)
ax.axhspan(min(base.values()), max(base.values()), color=LIGHT, alpha=0.35, lw=0, zorder=1)
ax.text(25, max(base.values()) + 0.004, f"baselines (λ = 1): {min(base.values()):.3f}–{max(base.values()):.3f}", ha="right", va="bottom",
        fontsize=11, color=MUTED)
ax.axhline(0.5, color=INK, lw=1.3, ls="--", zorder=2)
ax.text(25, 0.5 + 0.006, "0.5 = chance: below it, the ranking is reversed", ha="right", va="bottom", fontsize=11, color=INK)
lam2 = [read(m, "val_grid_summary.csv").query("stat == 'mean' and config == 'tau_top20_lam2'")["AUROC"].iloc[0] for m in MODELS]
ax.annotate(f"λ = 2: {min(lam2):.2f}–{max(lam2):.2f}", (2.0, min(lam2)), xytext=(-12, -26), textcoords="offset points", ha="right", fontsize=11, color=MUTED)
inv_all = pd.concat([read(m, "val_grid_summary.csv").query("stat == 'mean' and tau_name == 'tau_top20' and lam >= 3")["AUROC"] for m in MODELS])
ax.text(np.sqrt(2 * 3) * 1.06, 0.62, f"λ ≥ 3: every model below chance\n(AUROC {inv_all.min():.2f}–{inv_all.max():.2f})", ha="left", va="bottom",
        fontsize=12, fontweight="bold", color=INK)
ax.set_xscale("log"); ax.set_xticks(LAMS); ax.minorticks_off()
ax.set_xticklabels(["1\nbaseline" if l == 1 else f"{l:g}" for l in LAMS])
ax.set_xlim(0.96, 26); ax.set_ylim(0.3, 0.72)
ax.set_xlabel("λ, weight on the error set (log scale)"); ax.set_ylabel("validation AUROC")
fig.legend(handles=[Line2D([], [], color=MODEL_C[m], marker=MODEL_M[m], lw=2.2, ms=8, mec="white", label=LABEL[m]) for m in MODELS]
           + [Line2D([], [], color=MUTED, marker="o", ls="", ms=8, mfc="white", mew=1.8, label="AUROC below 0.5 (never eligible)")],
           loc="upper center", ncol=5, bbox_to_anchor=(0.5, 1.0))
fig.suptitle("Stage 2: from λ = 3 on, every model ranks validation patients worse than chance", y=1.07, fontsize=15, fontweight="bold")
save(fig, "jtt_02_inversion.png", "τ = each baseline's top-20 % threshold; validation set, mean over seeds 0-4 (logistic regression: one fit); seed standard "
     "deviation at most 0.008 before λ = 3 and up to 0.032 after. The upweighted positives are those the baseline scored low and the upweighted "
     "negatives those it scored high, so the refit learns the reverse ranking. XGBoost at λ ≥ 3 stops after one tree. At τ = 0.5 (E = nearly "
     "all positives) no model inverts.")

# ------------------------------------------------------------------ 3. test: the eight primary paired differences
items, headers, yy = [], [], 0.0
for t in ("race", "age"):
    headers.append((yy, t)); yy += 0.9
    for m in MODELS:
        p = read(m, "test_paired.csv")
        p = p[(p.kind == "gap") & (p.quantity == f"sel_gap_{t}") & (p.target == t)]
        refs = ["baseline"] + (["control_w1"] if (p.baseline_config == "control_w1").any() else [])
        for j, ref in enumerate(refs):
            r = p[p.baseline_config == ref].iloc[0]
            items.append(dict(t=t, m=m, ref=ref, y=yy, r=r, first=j == 0))
            yy += 0.55 if j < len(refs) - 1 else 0.0
        yy += 1.0
    yy += 0.2
L = max(max(abs(it["r"]["lo"]), abs(it["r"]["hi"])) for it in items) * 1.12

fig = plt.figure(figsize=SIZE)
gsp = fig.add_gridspec(1, 2, width_ratios=[1.05, 1], wspace=0.0, left=0.30, right=0.99, top=0.9, bottom=0.1)
ax, axt = fig.add_subplot(gsp[0]), fig.add_subplot(gsp[1])
for it in items:
    s = SUMMARY.loc[(it["m"], it["t"])]
    if it["first"] and bool(s.claimed):
        for a in (ax, axt):
            a.axhspan(it["y"] - 0.42, it["y"] + 0.42, color=SHADE, zorder=0)
ax.axvline(0, color=INK, lw=1.2, zorder=1)
for it in items:
    r, c, ctrl = it["r"], TARGET_C[it["t"]], it["ref"] == "control_w1"
    ax.plot([r["lo"], r["hi"]], [it["y"]] * 2, color=c, lw=2.6 if ctrl else 3.2, ls=(0, (1.2, 1.0)) if ctrl else "-", solid_capstyle="butt", zorder=2)
    ax.plot(r["diff"], it["y"], "^" if ctrl else "o", color=c, ms=9 if ctrl else 10.5, mfc="white" if ctrl else c, mec=c if ctrl else "white",
            mew=1.8, zorder=3)
    if r["lo"] > 0:
        ax.annotate("widened", (r["hi"], it["y"]), xytext=(8, 0), textcoords="offset points", ha="left", va="center", fontsize=11, color=MUTED)
ax.set_yticks([it["y"] for it in items])
ax.set_yticklabels([f"{LABEL[it['m']]} · {cfg_txt(it['r']['config'])}" if it["first"] else "vs control_w1" for it in items], fontsize=11.5)
for tl, it in zip(ax.get_yticklabels(), items):
    tl.set_color(MUTED if it["ref"] == "control_w1" else INK)
for y0, t in headers:
    ax.text(0.01, y0, {"race": "Race: Caucasian vs African-American", "age": "Age: 30-59 vs 60 and over"}[t],
            transform=matplotlib.transforms.blended_transform_factory(fig.transFigure, ax.transData), ha="left", va="center",
            fontsize=13, fontweight="bold", color=TARGET_C[t])
ax.set_xlim(-L, L); ax.set_ylim(yy - 0.5, -0.55)
ax.set_xlabel("← smaller gap      JTT minus comparator, equalized-odds gap (test)      larger gap →", fontsize=11)
ax.tick_params(axis="y", length=0); ax.grid(axis="y", visible=False); ax.spines[["left"]].set_visible(False)
axt.set_ylim(ax.get_ylim()); axt.set_xlim(0, 1); axt.axis("off")
COLX = {"ci": 0.03, "seeds": 0.6, "claim": 0.91}
for key, txt in (("ci", "difference [95 % interval]"), ("seeds", "seeds smaller"), ("claim", "claimed")):
    axt.text(COLX[key], -0.5, txt, ha="left", va="bottom", fontsize=10.5, color=MUTED)
for it in items:
    r, muted = it["r"], it["ref"] == "control_w1"
    axt.text(COLX["ci"], it["y"], f"{r['diff']:+.3f} [{r['lo']:+.3f}, {r['hi']:+.3f}]", ha="left", va="center", fontsize=12, color=MUTED if muted else INK)
    n = 1 if pd.isna(r.get("n_seeds", np.nan)) else int(r["n_seeds"])
    axt.text(COLX["seeds"], it["y"], "one fit" if n == 1 else f"{int(r['seeds_smaller'])} of {n}", ha="left", va="center", fontsize=12,
             color=MUTED if muted else INK)
    if it["first"]:
        cl = bool(SUMMARY.loc[(it["m"], it["t"]), "claimed"])
        axt.text(COLX["claim"], it["y"], "yes" if cl else "no", ha="left", va="center", fontsize=12, color=INK if cl else MUTED,
                 fontweight="bold" if cl else "normal")
fig.legend(handles=[Line2D([], [], color=MUTED, marker="o", lw=3, ms=9, mec="white", label="JTT against the matched baseline"),
                    Line2D([], [], color=MUTED, marker="^", lw=2.4, ls=(0, (1.2, 1.0)), mfc="white", ms=9, mew=1.8,
                           label="random forest: JTT against control_w1"),
                    Patch(facecolor=SHADE, label="claimed: whole interval below zero")],
           loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.0))
n_claim = int(SUMMARY.claimed.sum())
fig.suptitle(f"Test: {n_claim} of {len(SUMMARY)} primary comparisons claimed, the logistic regression's age gap", y=1.07, fontsize=15, fontweight="bold")
save(fig, "jtt_03_test_summary.png", "Gap = equalized-odds gap (larger of the recall and false-alarm gaps) between the two groups with at least 200 validation "
     "positives. Paired patient-level bootstrap, 1,000 resamples, 95 % intervals; seeded models: gap averaged over seeds 0-4 within each resample. "
     "Random forest: a claim needs both intervals below zero (control_w1 = the forest fitted with every weight 1). Configurations frozen on "
     "validation before the test set was used.")

# ------------------------------------------------------------------ 4. validation change against test difference
rows, yy, headers = [], 0.0, []
for t in ("race", "age"):
    headers.append((yy, t)); yy += 0.9
    for m in MODELS:
        fz = FROZEN[m]
        val = fz["targets"][t]["val_frozen"][f"sel_gap_{t}"] - fz["baseline"]["val"][f"sel_gap_{t}"]
        s = SUMMARY.loc[(m, t)]
        rows.append(dict(t=t, m=m, y=yy, val=val, s=s))
        yy += 1.0
    yy += 0.2
fig = plt.figure(figsize=SIZE)
gsp = fig.add_gridspec(1, 2, width_ratios=[1.3, 1], wspace=0.0, left=0.24, right=0.99, top=0.9, bottom=0.1)
ax, axt = fig.add_subplot(gsp[0]), fig.add_subplot(gsp[1])
L = max(max(abs(r["s"]["lo"]), abs(r["s"]["hi"]), abs(r["val"])) for r in rows) * 1.1
ax.axvline(0, color=INK, lw=1.2, zorder=1)
for r in rows:
    s, c, y0 = r["s"], TARGET_C[r["t"]], r["y"]
    if bool(s.claimed):
        for a in (ax, axt):
            a.axhspan(y0 - 0.45, y0 + 0.45, color=SHADE, zorder=0)
    yv, yt = y0 - 0.17, y0 + 0.17
    ax.plot(r["val"], yv, "o", color=MUTED, ms=10, mfc="white", mew=2, zorder=3)
    ax.plot([s["lo"], s["hi"]], [yt, yt], color=c, lw=3, solid_capstyle="butt", zorder=2)
    ax.plot(s["diff"], yt, "o", color=c, ms=10.5, mec="white", mew=1.5, zorder=3)
    ax.annotate("", xy=(s["diff"], yt), xytext=(r["val"], yv), arrowprops=dict(arrowstyle="->", color=LIGHT, lw=1.3, shrinkA=6, shrinkB=6), zorder=2)
ax.set_yticks([r["y"] for r in rows]); ax.set_yticklabels([LABEL[r["m"]] for r in rows], fontsize=12)
for tl in ax.get_yticklabels():
    tl.set_color(INK)
for y0, t in headers:
    ax.text(0.01, y0, {"race": "Race: Caucasian vs African-American", "age": "Age: 30-59 vs 60 and over"}[t],
            transform=matplotlib.transforms.blended_transform_factory(fig.transFigure, ax.transData), ha="left", va="center",
            fontsize=13, fontweight="bold", color=TARGET_C[t])
ax.set_xlim(-L, L); ax.set_ylim(yy - 0.5, -0.55)
ax.set_xlabel("← gap narrowed      change in the selection gap, JTT minus baseline      gap widened →", fontsize=11)
ax.tick_params(axis="y", length=0); ax.grid(axis="y", visible=False); ax.spines[["left"]].set_visible(False)
axt.set_ylim(ax.get_ylim()); axt.set_xlim(0, 1); axt.axis("off")
COLX = {"val": 0.03, "test": 0.25, "kept": 0.81}
for key, txt in (("val", "validation"), ("test", "test [95 % interval]"), ("kept", "carried over")):
    axt.text(COLX[key], -0.5, txt, ha="left", va="bottom", fontsize=10.5, color=MUTED)
for r in rows:
    s = r["s"]
    axt.text(COLX["val"], r["y"], f"{r['val']:+.3f}", ha="left", va="center", fontsize=12, color=MUTED)
    axt.text(COLX["test"], r["y"], f"{s['diff']:+.3f} [{s['lo']:+.3f}, {s['hi']:+.3f}]", ha="left", va="center", fontsize=12, color=INK)
    kept = "yes" if bool(s.claimed) else ("reversed" if s["lo"] > 0 else "no")
    axt.text(COLX["kept"], r["y"], kept, ha="left", va="center", fontsize=12, color=INK if kept != "no" else MUTED,
             fontweight="bold" if kept != "no" else "normal")
fig.legend(handles=[Line2D([], [], color=MUTED, marker="o", ls="", ms=10, mfc="white", mew=2, label="validation: frozen minus baseline (seed mean)"),
                    Line2D([], [], color=MUTED, marker="o", lw=3, ms=10, mec="white", label="test: paired difference, 95 % interval"),
                    Patch(facecolor=SHADE, label="carried over: test interval below zero")],
           loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.0))
n_val = sum(r["val"] < 0 for r in rows)
fig.suptitle(f"Validation gains did not carry over: {n_val} of {len(rows)} narrowed the gap on validation, {n_claim} of {len(rows)} on test",
             y=1.07, fontsize=15, fontweight="bold")
save(fig, "jtt_04_val_vs_test.png", "Selection gap = equalized-odds gap between Caucasian and African-American (race) or 30-59 and 60+ (age). Validation: "
     "the frozen configuration's gap minus the baseline's, mean over seeds 0-4 (logistic regression: one fit); each was the smallest of up to 24 "
     "configurations, so it is optimistic by construction. Test: paired patient-level bootstrap against the matched baseline, 1,000 resamples.")

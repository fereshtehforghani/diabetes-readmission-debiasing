"""Slide charts for the adversarial-debiasing results, written to be read without the notebooks.

Reads notebook 05's results/adversarial/ (MLP) and notebook 05b's results/adversarial_logreg_xgboost/ (logistic
regression and XGBoost), plus notebook 02's per-group recall table, copied below. Writes six PNGs to
figures/slides/. Run notebooks 05 and 05b with RUN_TEST = True first, then, from the project root:

    python report/adversarial_charts.py

Before saving, each chart checks the numbers it shows against the notebooks' Findings sections. Rates and gaps
are in percentage points (1 point = 0.01 in the notebooks' tables); AUROC keeps its 0-1 scale.
"""
import json
import pathlib
import sys
import textwrap

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = pathlib.Path(__file__).resolve().parent.parent
RES_A = ROOT / "results" / "adversarial"                  # notebook 05: MLP
RES_B = ROOT / "results" / "adversarial_logreg_xgboost"   # notebook 05b: logistic regression and XGBoost
OUT = ROOT / "figures" / "slides"

INK, MUTED, GRID, BAND, GREY, BLUE = "#16181d", "#5f6368", "#e5e7eb", "#eef0f2", "#cfd3d8", "#2a78d6"
MODELS = [("logreg", "Logistic regression"), ("xgboost", "XGBoost"), ("mlp", "MLP")]
RACE_PAIR = "race (Caucasian vs AfricanAmerican) eqodds_gap"
PTS = 100          # fractions -> percentage points
MINUS = "−"


def style(bg="white"):
    plt.rcParams.update({"figure.facecolor": bg, "axes.facecolor": bg, "savefig.facecolor": bg, "axes.edgecolor": MUTED,
                         "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": INK, "text.color": INK,
                         "font.size": 14, "axes.titlesize": 15, "axes.titleweight": "bold", "axes.titlelocation": "left",
                         "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
                         "grid.linewidth": 0.8, "axes.axisbelow": True})


def num(v, fmt="+.1f"):
    return format(v, fmt).replace("-", MINUS)


def check(label, got, want, tol):
    if abs(got - want) > tol:
        raise AssertionError(f"{label}: got {got:.4f}, the notebook's Findings say {want}")


BARE = False       # True: no title, subtitle or note (for slides that carry their own)


def frame(fig, title, subtitle, note, right=0.97, bottom_in=1.3):
    """Reserve space for a title and subtitle above the axes and a note below them."""
    if BARE:
        fig.subplots_adjust(right=right)
        return
    w, h = fig.get_size_inches()
    fig.subplots_adjust(top=1 - 1.6 / h, bottom=bottom_in / h, right=right)
    fig.text(0.01, 1 - 0.1 / h, title, ha="left", va="top", fontsize=21, fontweight="bold")
    fig.text(0.01, 1 - 0.55 / h, textwrap.fill(subtitle, int(w * 10)), ha="left", va="top", fontsize=13.5, color=MUTED)
    fig.text(0.01, 0.2 / h, textwrap.fill(note, int(w * 12.5)), ha="left", va="top", fontsize=11, color=MUTED)


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / name, dpi=200, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)
    print("wrote", OUT / name)


def load():
    need = [RES_A / "test_paired.csv", RES_B / "test_paired.csv"]
    missing = [str(p.relative_to(ROOT)) for p in need if not p.exists()]
    if missing:
        sys.exit(f"missing {', '.join(missing)}: run notebooks 05 and 05b with RUN_TEST = True first")

    def both(name):
        return pd.concat([pd.read_csv(RES_B / name), pd.read_csv(RES_A / name).assign(model="mlp")], ignore_index=True)

    fa, fb = (json.loads((r / "frozen.json").read_text()) for r in (RES_A, RES_B))
    sel = {"mlp": fa["selection"], "logreg": fb["models"]["logreg"]["selection"], "xgboost": fb["models"]["xgboost"]["selection"]}
    return dict(val=both("val_grid.csv"), paired=both("test_paired.csv"), robust=both("robustness_splits.csv"),
                fresh=both("fresh_audit_test.csv"), sel=sel)


def per_split(d, col):
    """Race-target model minus original model, one value per patient split (mean over the split's seeds)."""
    r = d["robust"][d["robust"].target == "race"].groupby(["model", "role", "split_seed"])[col].mean()
    return {m: (r.loc[(m, "frozen")] - r.loc[(m, "baseline")]).to_numpy() for m, _ in MODELS}


def strip(ax, values, rows, lower_word, higher_word, avg_fmt, counts=True):
    """One dot per split for each model, a black tick at the mean and, on the right, how many splits fell each way."""
    rng = np.random.default_rng(0)
    for m, v in values.items():
        y = rows[m]
        ax.scatter(v, y + rng.uniform(-0.14, 0.14, len(v)), s=62, color=BLUE, alpha=0.8, edgecolors="white", linewidths=0.8, zorder=3)
        ax.vlines(v.mean(), y - 0.3, y + 0.3, color=INK, lw=2.6, zorder=4)
        if counts:
            k = int((v < 0).sum())
            word, n = (lower_word, k) if k >= len(v) - k else (higher_word, len(v) - k)
            ax.annotate(f"{word} in {n} of {len(v)}\naverage {avg_fmt(v.mean())}", (1.02, y), xycoords=("axes fraction", "data"),
                        va="center", fontsize=12.5, color=INK, annotation_clip=False)


# ------------------------------------------------------------------------------------------------------------ 1
# Notebook 02, cells 14 and 17 (test set, seed 0): recall per group with a 95 % patient-level bootstrap interval,
# models in the order logistic regression, random forest, XGBoost, MLP.
NB02 = {
    "Age": [("Under 30", 90, [(0.689, 0.39, 0.83), (0.767, 0.57, 0.87), (0.733, 0.47, 0.86), (0.722, 0.48, 0.85)]),
            ("30–59", 607, [(0.346, 0.30, 0.39), (0.405, 0.35, 0.45), (0.374, 0.33, 0.42), (0.418, 0.37, 0.46)]),
            ("60 and over", 1503, [(0.395, 0.36, 0.42), (0.383, 0.35, 0.41), (0.387, 0.36, 0.42), (0.386, 0.35, 0.42)])],
    "Race": [("Caucasian", 1680, [(0.400, 0.37, 0.44), (0.404, 0.37, 0.44), (0.397, 0.37, 0.43), (0.405, 0.37, 0.44)]),
             ("African-American", 446, [(0.370, 0.31, 0.43), (0.413, 0.35, 0.47), (0.408, 0.35, 0.46), (0.419, 0.36, 0.47)]),
             ("Hispanic", 35, [(0.371, 0.22, 0.54), (0.314, 0.14, 0.51), (0.343, 0.16, 0.53), (0.343, 0.16, 0.53)]),
             ("Asian", 16, [(0.312, 0.07, 0.58), (0.312, 0.09, 0.50), (0.250, 0.04, 0.47), (0.438, 0.12, 0.70)]),
             ("Other", 23, [(0.435, 0.25, 0.62), (0.522, 0.25, 0.75), (0.391, 0.15, 0.61), (0.565, 0.26, 0.80)])]}


def who_gets_caught(d):
    fig, axes = plt.subplots(2, 1, figsize=(12, 9.2), gridspec_kw=dict(height_ratios=[3, 5], hspace=0.42), sharex=True)
    heads = {"Age": "Age: under-30 readmissions are caught about twice as often",
             "Race": "Race: the two large groups are about equal; the small groups are too uncertain to tell"}
    offsets = [0.27, 0.09, -0.09, -0.27]
    for ax, (attr, groups) in zip(axes, NB02.items()):
        for i, (name, npos, rows) in enumerate(groups):
            y = len(groups) - 1 - i
            for off, (r, lo, hi) in zip(offsets, rows):
                ax.hlines(y + off, lo * PTS, hi * PTS, color=BLUE, lw=2.2, alpha=0.75)
                ax.plot(r * PTS, y + off, "o", color=BLUE, ms=6)
            lo_r, hi_r = (f"{v * PTS:.0f}" for v in (min(r for r, _, _ in rows), max(r for r, _, _ in rows)))
            ax.text(max(hi for _, _, hi in rows) * PTS + 2, y, f"{lo_r} %" if lo_r == hi_r else f"{lo_r}–{hi_r} %", va="center", fontsize=13)
        ax.set_yticks(range(len(groups)))
        ax.set_yticklabels([f"{n}\n{p:,} readmissions" for n, p, _ in groups][::-1], fontsize=13)
        ax.set_ylim(-0.55, len(groups) - 0.45); ax.grid(axis="y", visible=False)
        ax.set_title(heads[attr], fontsize=15)
    axes[1].set_xlim(0, 100); axes[1].set_xticks(range(0, 101, 20))
    axes[1].xaxis.set_major_formatter(lambda v, _: f"{v:.0f} %")
    axes[1].set_xlabel("share of the group's readmissions that the model flags")
    frame(fig, "Who the original models catch",
          "Share of each group's readmissions that a model flags as high risk (the top 20 % of risk scores). Each group "
          "shows four lines, one per model: the dot is the estimate and the line its 95 % range. A long line means too "
          "few patients to be sure.",
          "Notebook 02, test set, seed 0. Lines in each group, top to bottom: logistic regression, random forest, XGBoost, "
          "MLP. Shuffling the group labels never produces the age gap (p < 0.001 for every model) but often produces the "
          "race gap over five groups (p = 0.43–0.82). 57 of the 90 under-30 readmissions come from three patients.")
    return fig


# ------------------------------------------------------------------------------------------------------------ 2
def score_reveals_group(d):
    f = d["fresh"][d["fresh"].config == "baseline"].groupby(["target", "model"]).fresh_adversary.mean()
    for (t, m), want in {("race", "logreg"): 0.222, ("race", "xgboost"): 0.226, ("race", "mlp"): 0.228,
                         ("age", "logreg"): 0.460, ("age", "xgboost"): 0.482}.items():
        check(f"fresh adversary, {t}, {m}", f.loc[(t, m)], want, 0.0006)
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.6), sharey=True, gridspec_kw=dict(wspace=0.12))
    heads = {"race": "Race: barely better than a blind guess", "age": "Age: well above a blind guess"}
    for ax, (target, chance) in zip(axes, [("race", 1 / 5), ("age", 1 / 3)]):
        for i, (m, name) in enumerate(MODELS):
            y, v = len(MODELS) - 1 - i, f.loc[(target, m)]
            ax.barh(y, chance * PTS, height=0.55, color=GREY)
            ax.barh(y, (v - chance) * PTS, left=chance * PTS, height=0.55, color=BLUE)
            ax.text(v * PTS + 1, y, f"{v * PTS:.0f} %  (+{(v - chance) * PTS:.0f} points)", va="center", fontsize=13)
        ax.axvline(chance * PTS, color=INK, lw=1.3, ls="--")
        ax.text(chance * PTS + 1, len(MODELS) - 0.45, f"blind guess: {chance * PTS:.0f} %", ha="left", va="bottom", fontsize=12, color=MUTED)
        ax.set_xlim(0, 70); ax.xaxis.set_major_formatter(lambda v, _: f"{v:.0f} %")
        ax.set_ylim(-0.6, len(MODELS) - 0.1); ax.grid(axis="y", visible=False)
        ax.set_title(heads[target], fontsize=15); ax.set_xlabel("correct guesses (balanced over the groups)")
    axes[0].set_yticks(range(len(MODELS))); axes[0].set_yticklabels([n for _, n in MODELS][::-1])
    frame(fig, "The risk score gives away age, but almost nothing about race",
          "A second model learns to guess each patient's group from the original model's risk score and the true "
          "outcome. Grey: what a blind guess gets. Blue: the extra the score gives away. Little to give away means "
          "little for the fix to remove.",
          "Test set, original models, mean over five seeds (notebooks 05 and 05b, section 8). Correct guesses are "
          "averaged over the groups, so a blind guess scores 1 in 5 for race and 1 in 3 for age. Age is a model input; "
          "race is not. The random forest has no adversarial version and was not audited.", bottom_in=1.4)
    return fig


# ------------------------------------------------------------------------------------------------------------ 3
def age_tradeoff(d):
    fig, axes = plt.subplots(1, 3, figsize=(13, 6), sharey=True, gridspec_kw=dict(wspace=0.1))
    for ax, (m, name) in zip(axes, MODELS):
        v = d["val"][(d["val"].model == m) & (d["val"].target == "age")]
        bad = v.collapsed.astype(bool) | (v.share_flagged < 0.15) | (v.share_flagged > 0.25)   # notebook rule: excluded configs
        flags = bad.groupby(v.config).any()
        mean = v.groupby("config", sort=False).mean(numeric_only=True)
        s = d["sel"][m]["age"]; lim = s["limits"]; base = mean.loc["baseline"]
        ok = (mean.bal_acc >= base.bal_acc - lim["max_bal_acc_drop"] - 1e-12) & (mean.AUROC > 0.5) & ~flags.reindex(mean.index)
        for c in s["limit_recall_columns"]:
            ok &= mean[c] >= base[c] - lim["max_recall_drop"] - 1e-12
        cand = [c for c in mean.index if c not in ("baseline", "lam=0")]
        allowed = [c for c in cand if ok[c]]
        if len(cand) != s["n_configs"] or len(allowed) != s["n_within_limits"]:
            raise AssertionError(f"{m}: {len(cand)} settings, {len(allowed)} allowed; frozen.json says {s['n_configs']} and {s['n_within_limits']}")
        if not (mean.loc[allowed, "sel_gap_age"] > base.sel_gap_age).all():
            raise AssertionError(f"{m}: an allowed setting has a smaller age gap than the original model")
        x = (mean.bal_acc - base.bal_acc) * PTS
        y = mean.sel_gap_age * PTS
        left = min(x[cand].min() - 0.4, -2.5)
        ax.axvspan(left, -lim["max_bal_acc_drop"] * PTS, color=BAND, zorder=0)
        if m == MODELS[0][0]:
            ax.text(left + 0.15, 0.97, "grey area: loses more\nthan 1 point of accuracy", transform=ax.get_xaxis_transform(), va="top", fontsize=11.5, color=MUTED)
        ax.axhline(base.sel_gap_age * PTS, color=INK, lw=1.5, zorder=2)
        ax.text(0.3, base.sel_gap_age * PTS, "original\nmodel", va="center", ha="left", fontsize=11.5, color=INK)
        out = [c for c in cand if not ok[c]]
        ax.scatter(x[out], y[out], s=55, facecolors="white", edgecolors=MUTED, lw=1.4, zorder=3)
        ax.scatter(x[allowed], y[allowed], s=70, color=BLUE, edgecolors="white", lw=0.8, zorder=4)
        ax.set_xlim(left, 1.6); ax.grid(axis="x", visible=False)
        ax.xaxis.set_major_formatter(lambda t, _: num(t, "+.0f") if abs(t) > 1e-9 else "0")
        ax.set_title(name, fontsize=15, pad=26)
        ax.text(0, 1.02, f"{len(allowed)} of {len(cand)} allowed, all above the line", transform=ax.transAxes, fontsize=12.5, color=MUTED)
        ax.set_xlabel("accuracy change (points)")
    axes[0].set_ylabel("age gap, 30–59 vs 60+ (points)")
    axes[0].yaxis.set_major_formatter(lambda t, _: f"{t:.0f}")
    frame(fig, "Age: every allowed setting made the gap wider",
          "Each dot is one setting of the fix tried on the validation set. Filled dots stay within the limits; hollow "
          "dots break one. The black line is the original model's gap, so a dot above it means a wider gap.",
          "Validation set, mean over five seeds; 21 settings per model (three adversaries, seven strengths). Limits: "
          "balanced accuracy at most 1 point lower, and no large group's catch rate more than 5 points lower; a hollow "
          "dot in the white area broke the second limit. No allowed setting beat the original, so every model keeps its "
          "original version for age. Gap = the larger of the catch-rate gap and the false-alarm gap; 1 point = 0.01.",
          bottom_in=1.45)
    return fig


# ------------------------------------------------------------------------------------------------------------ 4
def race_result(d, size=(13, 6.2)):
    p = d["paired"]
    p = p[(p.target == "race") & (p.comparison == RACE_PAIR) & (p.pair == "frozen − baseline")].set_index("model")
    for m, want in {"logreg": (-0.018, -0.034, 0.026), "xgboost": (-0.001, -0.008, 0.007), "mlp": (-0.0045, -0.027, 0.023)}.items():
        for col, w in zip(["diff", "lo", "hi"], want):
            check(f"race change, {m}, {col}", p.loc[m, col], w, 0.0006)
    splits = per_split(d, "sel_gap_race")
    for m, want, k in [("logreg", -0.002, 6), ("xgboost", -0.001, None), ("mlp", -0.0025, 6)]:
        check(f"race change over splits, {m}", splits[m].mean(), want, 0.0006)
        if k is not None and int((splits[m] < 0).sum()) != k:
            raise AssertionError(f"{m}: smaller in {(splits[m] < 0).sum()} of 10 splits, the Findings say {k}")
    rows = {"logreg": 3, "rf": 2, "xgboost": 1, "mlp": 0}
    fig, axes = plt.subplots(1, 2, figsize=size, sharey=True, gridspec_kw=dict(wspace=0.14))
    for ax, panel in zip(axes, ["test", "splits"]):
        ax.text(0, rows["rf"], "not applicable: not trained by gradients", ha="center", va="center", fontsize=12.5, color=MUTED,
                bbox=dict(fc=plt.rcParams["axes.facecolor"], ec="none", pad=2), zorder=5)
        if panel == "test":
            for m, _ in MODELS:
                mid, lo, hi = (p.loc[m, c] * PTS for c in ["diff", "lo", "hi"])
                ax.hlines(rows[m], lo, hi, color=BLUE, lw=3)
                ax.plot(mid, rows[m], "o", color=BLUE, ms=11)
                ax.annotate(f"{num(mid)}  [{num(lo)}, {num(hi)}]", (max(mid, -1.5), rows[m]), xytext=(0, 13), textcoords="offset points",
                            ha="center", fontsize=13, bbox=dict(fc=plt.rcParams["axes.facecolor"], ec="none", pad=1), zorder=5)
            ax.set_title("On our test set\ndot: estimate · line: 95 % range", fontsize=14.5)
        else:
            strip(ax, {m: splits[m] * PTS for m, _ in MODELS}, rows, "smaller", "larger", lambda v: num(v))
            ax.set_title("Repeated on 10 different patient splits\ndot: one split · black tick: average", fontsize=14.5)
        ax.axvline(0, color=INK, lw=1.4)
        ax.set_xlim(-4.5, 4.5); ax.set_xticks([-4, -2, 0, 2, 4]); ax.grid(axis="y", visible=False)
        ax.xaxis.set_major_formatter(lambda t, _: num(t, "+.0f") if abs(t) > 1e-9 else "0")
        ax.set_xlabel("← fairer     change, points     less fair →", fontsize=13)
    axes[0].set_yticks(list(rows.values())); axes[0].set_yticklabels(["Logistic regression", "Random forest", "XGBoost", "MLP"])
    axes[0].set_ylim(-0.6, 3.6)
    frame(fig, "Race: the fix made no measurable difference for any model",
          "Change in the gap between Caucasian and African-American patients after the fix (fixed model minus original). "
          "A range that crosses zero, or dots on both sides of it, means no measurable change.",
          "Gap = the larger of the catch-rate gap and the false-alarm gap, top 20 % flagged. Strength of the fix chosen "
          "on validation before the test: λ = 0.3 (logistic regression), 0.1 (XGBoost), 3 (MLP). Test set: five seeds, "
          "1,000 patient resamples. Splits: three seeds each, no retuning; the splits share patients, and split 0 uses "
          "three seeds, so its dot differs slightly from the left panel. 1 point = 0.01.", right=0.86, bottom_in=1.45)
    return fig


# ------------------------------------------------------------------------------------------------------------ 5
def accuracy_cost(d):
    splits = per_split(d, "AUROC")
    for m, want in {"logreg": -0.0018, "xgboost": -0.0012, "mlp": -0.0095}.items():
        check(f"AUROC change over splits, {m}", splits[m].mean(), want, 0.0002)
        if not (splits[m] < 0).all():
            raise AssertionError(f"{m}: AUROC is not lower in every split")
    rows = {m: len(MODELS) - 1 - i for i, (m, _) in enumerate(MODELS)}
    fig, ax = plt.subplots(figsize=(12, 5.2))
    strip(ax, splits, rows, "lower", "higher", lambda v: num(v, "+.4f"))
    ax.axvline(0, color=INK, lw=1.4)
    ax.set_xlim(-0.016, 0.004); ax.set_xticks([-0.015, -0.010, -0.005, 0]); ax.grid(axis="y", visible=False)
    ax.xaxis.set_major_formatter(lambda t, _: num(t, "+.3f") if abs(t) > 1e-9 else "0")
    ax.set_yticks(list(rows.values())); ax.set_yticklabels([n for _, n in MODELS]); ax.set_ylim(-0.6, len(MODELS) - 0.4)
    ax.set_xlabel("← worse     change in AUROC     better →", fontsize=13)
    frame(fig, "The cost: ranking quality (AUROC) fell slightly in every split",
          "Change in AUROC after the race fix, one dot per patient split. Below zero means the fixed model ranks "
          "patients slightly worse. For scale, the original models score 0.66–0.68.",
          "Ten patient-level splits, three seeds each, no retuning; the splits share patients, so the spread is "
          "descriptive. Balanced accuracy at the top-20 % cut-off was unchanged for logistic regression and XGBoost "
          "(+0.0003 on average) and fell for the MLP (−0.005).", right=0.84)
    return fig


# ------------------------------------------------------------------------------------------------------------ 6
def side_effect_age(d):
    splits = per_split(d, "sel_gap_age")
    check("age gap over splits, logreg", splits["logreg"].mean(), -0.0195, 0.0002)
    check("age gap over splits, mlp", splits["mlp"].mean(), 0.023, 0.001)
    if int((splits["logreg"] < 0).sum()) != 10 or int((splits["mlp"] > 0).sum()) != 8:
        raise AssertionError("split counts differ from the Findings (logistic regression 10 of 10 smaller, MLP 8 of 10 larger)")
    rows = {m: len(MODELS) - 1 - i for i, (m, _) in enumerate(MODELS)}
    fig, ax = plt.subplots(figsize=(12, 5.2))
    strip(ax, {m: v * PTS for m, v in splits.items()}, rows, "smaller", "larger", lambda v: num(v))
    ax.axvline(0, color=INK, lw=1.4)
    ax.set_xlim(-6, 6); ax.grid(axis="y", visible=False)
    ax.xaxis.set_major_formatter(lambda t, _: num(t, "+.0f") if abs(t) > 1e-9 else "0")
    ax.set_yticks(list(rows.values())); ax.set_yticklabels([n for _, n in MODELS]); ax.set_ylim(-0.6, len(MODELS) - 0.4)
    ax.set_xlabel("← age gap smaller     change, points     age gap larger →", fontsize=13)
    frame(fig, "Unplanned: the race fix also moved the age gap, in opposite directions",
          "Change in the gap between ages 30–59 and 60+ after the race fix, one dot per patient split. This was "
          "not a planned test: it was noticed after the test set was read.",
          "One of 42 comparisons in notebook 05b and 28 in notebook 05, with no correction for multiple comparisons. "
          "No mechanism was found: the fix removed almost no race information. Three seeds per split; the splits share "
          "patients. Gap = the larger of the catch-rate gap and the false-alarm gap; 1 point = 0.01.", right=0.84)
    return fig


CHARTS = [("01_who_gets_caught.png", who_gets_caught), ("02_what_the_score_reveals.png", score_reveals_group),
          ("03_age_every_allowed_setting_wider.png", age_tradeoff), ("04_race_no_measurable_change.png", race_result),
          ("05_cost_auroc.png", accuracy_cost), ("06_unplanned_age_side_effect.png", side_effect_age)]


def main():
    style()
    d = load()
    for name, make in CHARTS:
        save(make(d), name)


if __name__ == "__main__":
    main()

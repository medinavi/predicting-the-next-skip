"""Figures for Section 5, drawn from the files in results/.

    python code/make_analysis_figures.py results overleaf/figures

Each model keeps the same color in every figure (fixed order, never by rank).
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import roc_curve  # noqa: E402

res = Path(sys.argv[1] if len(sys.argv) > 1 else "results")
out = Path(sys.argv[2] if len(sys.argv) > 2 else "overleaf/figures")
out.mkdir(parents=True, exist_ok=True)

MODELS = ["logistic", "tree", "bagging", "random_forest", "boosting"]
LABEL = {"logistic": "Logistic regression", "tree": "Classification tree", "bagging": "Bagging",
         "random_forest": "Random forest", "boosting": "Gradient boosting"}
COLOR = {"logistic": "#2a78d6", "tree": "#eb6834", "bagging": "#1baf7a",
         "random_forest": "#b07d00", "boosting": "#d55181"}
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e6e5e1"
FEATURE_LABEL = {
    "start_reason": "How the track started", "device": "Device",
    "prior_plays_artist": "Earlier plays of the artist", "session_position": "Position in session",
    "hour": "Hour of day", "shuffle": "Shuffle", "prior_plays_track": "Earlier plays of the track",
    "track history (first play, earlier plays)": "Track history (both track features)",
    "weekday": "Weekday", "offline": "Offline", "first_play_track": "First play of the track",
    "gap_min": "Gap since previous play",
    "skip_rate_artist": "Earlier skips of the artist", "skip_rate_track": "Earlier skips of the track",
    "taste (earlier skips of artist and track)": "Taste (both skip-rate features)"}

plt.rcParams.update({
    "font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "xtick.labelsize": 8,
    "ytick.labelsize": 8, "legend.fontsize": 8, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "font.family": "serif", "pdf.fonttype": 42})


def save(fig, name):
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(out / f"{name}.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("saved", out / name)


info = json.loads((res / "run_info.json").read_text())

# ---- Figure: out-of-bag AUC against the number of trees (5.3)
fig, ax = plt.subplots(figsize=(4.6, 2.6))
for name in ("bagging", "random_forest"):
    c = pd.read_csv(res / f"oob_curve_{name}.csv")
    ax.plot(c.B, c.oob_auc, color=COLOR[name], lw=2, marker="o", ms=4, label=LABEL[name])
ax.axvline(info["final_B"], color=MUTED, lw=0.8, ls="--")
ax.text(info["final_B"] - 8, ax.get_ylim()[1], f"B = {info['final_B']} used ", color=MUTED, va="top", ha="right", fontsize=8)
ax.set_xlabel("Number of trees $B$")
ax.set_ylabel("Out-of-bag AUC (training period)")
ax.legend(frameon=False, loc="center right")
save(fig, "fig_oob_curve")

# ---- Figure: test AUC with block bootstrap intervals (5.2)
met = pd.read_csv(res / "metrics_test.csv").set_index("model").loc[MODELS]
fig, ax = plt.subplots(figsize=(4.6, 2.3))
y = np.arange(len(MODELS))[::-1]
for yi, m in zip(y, MODELS):
    r = met.loc[m]
    ax.plot([r.auc_lo, r.auc_hi], [yi, yi], color=COLOR[m], lw=2, solid_capstyle="round")
    ax.plot(r.auc, yi, "o", color=COLOR[m], ms=8, mec="white", mew=1.5)
    ax.text(r.auc_hi + 0.002, yi, f"{r.auc:.3f}", va="center", color=INK, fontsize=8)
ax.set_yticks(y)
ax.set_yticklabels([LABEL[m] for m in MODELS])
ax.set_xlabel("Test AUC (95% block bootstrap interval)")
ax.grid(axis="y", visible=False)
save(fig, "fig_test_auc")

# ---- Figure: ROC curves on the test period (5.2)
pred = pd.read_csv(res / "predictions_test.csv")
fig, ax = plt.subplots(figsize=(3.6, 3.4))
ax.plot([0, 1], [0, 1], color=MUTED, lw=0.8, ls="--", label="Chance (AUC 0.5)")
for m in MODELS:
    fpr, tpr, _ = roc_curve(pred.skip, pred[f"p_{m}"])
    ax.plot(fpr, tpr, color=COLOR[m], lw=1.6, label=f"{LABEL[m]} ({met.loc[m].auc:.3f})")
ax.set_xlabel("False positive rate")
ax.set_ylabel("True positive rate")
ax.set_aspect("equal")
ax.legend(frameon=False, loc="lower right", fontsize=7)
save(fig, "fig_roc_test")

# ---- Figure: importance, random forest (5.4)
gini = pd.read_csv(res / "importance_gini_random_forest.csv", index_col=0).iloc[:, 0]
perm = pd.read_csv(res / "importance_permutation_random_forest.csv", index_col=0)
order = [f for f in perm.index if f in gini.index]           # the 13 single features
order = sorted(order, key=lambda f: perm.loc[f, "mean"])
fig, axes = plt.subplots(1, 2, figsize=(6.4, 3.0), sharey=True)
yy = np.arange(len(order))
CLIP = {0: 0.10, 1: 0.06}
for k, (ax, vals, title) in enumerate([
        (axes[0], gini.loc[order], "Mean decrease in Gini (share)"),
        (axes[1], perm.loc[order, "mean"], "Drop in test AUC when shuffled")]):
    lim = CLIP[k]
    ax.barh(yy, np.minimum(vals.values, lim), color=COLOR["random_forest"], height=0.6)
    for yi, v in zip(yy, vals.values):
        if v > lim:
            ax.text(lim, yi, f" {v:.3f} →", va="center", ha="right", color="white", fontsize=7.5,
                    fontweight="bold")
    ax.set_xlim(min(0, vals.min() * 1.2), lim)
    ax.set_title(title, color=INK)
    ax.grid(axis="y", visible=False)
axes[0].set_yticks(yy)
axes[0].set_yticklabels([FEATURE_LABEL[f] for f in order])
save(fig, "fig_importance_rf")

# ---- Figure: AUC by test month (5.5)
mon = pd.read_csv(res / "auc_by_month.csv")
fig, ax = plt.subplots(figsize=(6.4, 2.6))
x = np.arange(len(mon))
for m in MODELS:
    ax.plot(x, mon[m], color=COLOR[m], lw=1.4, label=LABEL[m])
ax.set_xticks(x[::2])
ax.set_xticklabels(mon.month[::2], rotation=45, ha="right")
ax.set_ylabel("Test AUC")
ax.legend(frameon=False, ncol=5, fontsize=7, loc="lower center", bbox_to_anchor=(0.5, 1.0))
save(fig, "fig_auc_by_month")

# ---- Figure: learning curve (5.5)
lc = pd.read_csv(res / "learning_curve.csv")
best = info["best_on_validation"]
fig, ax = plt.subplots(figsize=(4.6, 2.6))
xl = [f"{m}" if m != "all" else "all\n(2016-2023)" for m in lc.months.astype(str)]
xx = np.arange(len(lc))
ax.vlines(xx, lc.auc_lo, lc.auc_hi, color=COLOR[best], lw=2)
ax.plot(xx, lc.test_auc, "o", color=COLOR[best], ms=7, mec="white", mew=1.5)
ax.set_xticks(xx)
ax.set_xticklabels(xl)
ax.set_xlabel("Months of history before 2024 used for training")
ax.set_ylabel(f"Test AUC, {LABEL[best].lower()}")
ax.grid(axis="x", visible=False)
save(fig, "fig_learning_curve")

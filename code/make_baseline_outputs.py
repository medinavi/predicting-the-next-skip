"""Tree structure figure and logistic regression coefficients (Section 5 and Appendix).

    python code/make_baseline_outputs.py data/model_features.csv results overleaf/figures

Refits the classification tree and the logistic regression exactly as run_analysis.py
does (same data, same alpha from results/params.json, same seed), checks that the
refitted models give the same test predictions as results/predictions_test.csv, and
then writes
    results/tree_structure.txt          the whole pruned tree as text (43 leaves)
    results/tree_gini.csv               mean decrease in Gini of the tree, by feature
    results/logistic_coefficients.csv   coefficients on the scale of the predictors
    <figures>/fig_tree_top.pdf/.png     the first three levels of the tree
Nothing else in results/ is changed.
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.tree import export_text  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analysis_lib as L  # noqa: E402

data = sys.argv[1] if len(sys.argv) > 1 else "data/model_features.csv"
res = Path(sys.argv[2] if len(sys.argv) > 2 else "results")
figs = Path(sys.argv[3] if len(sys.argv) > 3 else "overleaf/figures")

d = L.load(data)
train, val, test = L.splits(d)
params = json.loads((res / "params.json").read_text())
saved = pd.read_csv(res / "predictions_test.csv")
assert (saved["session"].values == test["session"].values).all()

models = {}
for name in ("logistic", "tree"):
    m = L.fit(name, params[name], train)
    gap = np.abs(L.predict(m, name, test) - saved[f"p_{name}"].values).max()
    assert gap < 1e-9, f"{name}: refitted model differs from the saved predictions ({gap})"
    print(f"{name}: matches results/predictions_test.csv (max difference {gap:.1e})")
    models[name] = m

# ---------------------------------------------------------------- tree ----
tree = models["tree"]
cols = list(L.encode(train).columns)
(res / "tree_structure.txt").write_text(
    f"Pruned tree, alpha = {params['tree']['ccp_alpha']:.6g}, {tree.get_n_leaves()} leaves, "
    f"depth {tree.get_depth()}.\nThresholds of {', '.join(L.LOG_FEATURES)} are on the "
    "log(1 + x) scale. weights = [plays not skipped, skips] in the training period.\n\n"
    + export_text(tree, feature_names=cols, show_weights=True, decimals=3))
L.gini_importance(tree, "tree", cols).rename("gini").to_csv(res / "tree_gini.csv")

T = tree.tree_
NICE = {"start_reason=fwdbtn": "Started after\na skip",
        "device=phone": "Played on\na phone",
        "start_reason=clickrow": "Started by clicking\nthe track",
        "prior_plays_artist": "Earlier plays\nof the artist", "prior_plays_track": "Earlier plays\nof the track",
        "session_position": "Position\nin session", "hour": "Hour of day"}


def n_leaves(n):
    return 1 if T.children_left[n] < 0 else n_leaves(T.children_left[n]) + n_leaves(T.children_right[n])


def question(n):
    """Question asked at node n, with thresholds on the original scale."""
    f = cols[T.feature[n]]
    if "=" in f:
        return NICE[f] + "?"
    thr = T.threshold[n]
    if f in L.LOG_FEATURES:
        thr = np.expm1(thr)
    k = int(np.floor(thr))          # all these features are whole numbers
    return f"{NICE[f]} ≤ {k}?"


def children(n):
    """(yes child, no child), so that "yes" is always drawn on the left.

    scikit-learn sends x <= threshold to the left. For a threshold question that
    is the "yes" side, but for a 0/1 indicator (threshold 0.5) it is the "no" side.
    """
    l, r = T.children_left[n], T.children_right[n]
    return (r, l) if "=" in cols[T.feature[n]] else (l, r)


SHOW = 3                            # levels drawn below the root
INK, MUTED, EDGE = "#263443", "#405263", "#7a89a6"   # text and lines as in the report figures
# One color for the report figures that do not compare models: the blue-grey of
# the Gini bars in Figure 4 (#506e88). The boxes are tints of it, darker = more skips.
LOW, HIGH = np.array([0xf4, 0xf6, 0xf9]) / 255, np.array([0xa3, 0xb6, 0xc8]) / 255
pos = {}


def drawn_inner(n, depth):
    return T.children_left[n] >= 0 and depth < SHOW


def width(n, depth):
    if not drawn_inner(n, depth):
        return 1
    return sum(width(c, depth + 1) for c in children(n))


def layout(n, depth, x0, x1):
    pos[n] = ((x0 + x1) / 2, -depth)
    if drawn_inner(n, depth):
        yes, no = children(n)
        wy, wn = width(yes, depth + 1), width(no, depth + 1)
        mid = x0 + (x1 - x0) * wy / (wy + wn)
        layout(yes, depth + 1, x0, mid)
        layout(no, depth + 1, mid, x1)


layout(0, 0, 0, 1)
plt.rcParams.update({"font.family": "sans-serif", "pdf.fonttype": 42})   # as the report figures
fig, ax = plt.subplots(figsize=(6.3, 4.3))
ax.set_axis_off()
FS = 7.5
for n, (x, y) in pos.items():
    v = T.value[n][0]
    rate = v[1] / v.sum()
    depth = -y
    stats = f"{T.n_node_samples[n]:,} plays\nskip {100 * rate:.1f}%"
    if drawn_inner(n, depth):
        text = question(n) + "\n" + stats
        for child, lab in zip(children(n), ("yes", "no")):
            cx, cy = pos[child]
            ax.plot([x, cx], [y - 0.25, cy + 0.25], color=EDGE, lw=0.8, zorder=1)
            ax.text((x + cx) / 2, (y + cy) / 2, lab, fontsize=FS - 1, color=MUTED, style="italic",
                    ha="center", va="center", bbox=dict(fc="white", ec="none", pad=0.8), zorder=2)
        ls = "-"
    elif T.children_left[n] < 0:
        text, ls = stats + "\nleaf", "-"
    else:
        text, ls = stats + f"\n{n_leaves(n)} leaves", "--"
    shade = LOW + (HIGH - LOW) * min(rate / 0.75, 1)
    ax.text(x, y, text, ha="center", va="center", fontsize=FS, color=INK, linespacing=1.15,
            zorder=3, bbox=dict(boxstyle="round,pad=0.35", fc=shade, ec=EDGE, lw=0.7, ls=ls))
ax.set_xlim(-0.01, 1.01)
ax.set_ylim(-SHOW - 0.32, 0.32)
fig.tight_layout(pad=0.1)
figs.mkdir(parents=True, exist_ok=True)
for ext in ("pdf", "png"):
    fig.savefig(figs / f"fig_tree_top.{ext}", dpi=200, bbox_inches="tight")
print("saved", figs / "fig_tree_top")

# ------------------------------------------------------------ logistic ----
# The pipeline standardizes the predictors only so the solver converges. Undo the
# scaling so each coefficient is per unit of the predictor as it enters the model
# (log(1 + x) for the four counts, 0/1 for the indicators, hours and weekdays as numbers).
sc, lr = models["logistic"][0], models["logistic"][-1]
names = list(L.encode(train, drop_reference=True).columns)
beta = lr.coef_[0] / sc.scale_
b0 = lr.intercept_[0] - np.sum(lr.coef_[0] * sc.mean_ / sc.scale_)
coef = pd.DataFrame({"predictor": ["(intercept)"] + names,
                     "coefficient": np.r_[b0, beta]})
coef["odds_ratio"] = np.exp(coef["coefficient"])
# check: the unscaled coefficients give the same probabilities
Xte = L.encode(test, drop_reference=True).values
p = 1 / (1 + np.exp(-(b0 + Xte @ beta)))
assert np.abs(p - saved["p_logistic"].values).max() < 1e-9
coef.to_csv(res / "logistic_coefficients.csv", index=False)
print(coef.to_string(index=False, float_format=lambda v: f"{v:.4f}"))

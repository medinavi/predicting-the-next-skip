"""Every figure and table of the report, numbered as in an earlier draft (version 5 of the PDF; README.md maps them to the final report).

    python code/make_report_outputs.py                 # writes to report_outputs/
    python code/make_report_outputs.py <out_folder>

Nothing is refitted. The script only reads files that already exist:
    data/model_features.csv                     Tables 1-2, Figure 1 (name-free table)
    second_listener/data/model_features_second_listener.csv   Table 2, second listener row
    results/                                    Tables 4-7, Figures 2-5
    second_listener/results/                    Table 8 and the start-reason benchmark
    project_v2/results/compare_v1_v2.csv        Table 9 (extension with the two skip rates)
and writes only inside the output folder (report_outputs/ by default):
    figures/fig1_skip_rate_by_year ... fig5_learning_curve   (.pdf and .png)
    tables/table1_features ... table9_skip_history           (.tex and .csv)
    check_against_report.txt   every number of the tables and figures compared with the report PDF
No existing file in the project is changed, and no output holds play-level data or names.
The .tex tables use booktabs and the [H] placement of the float package.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "report_outputs"
OUT = OUT if OUT.is_absolute() else Path.cwd() / OUT
PROTECTED = ["code", "data", "results", "overleaf", "project_v2", "second_listener", "tree_logit"]
assert not any(OUT.resolve() == (ROOT / p).resolve() or (ROOT / p).resolve() in OUT.resolve().parents
               for p in PROTECTED), f"{OUT} is inside an existing folder; choose a new one"
FIG, TAB = OUT / "figures", OUT / "tables"
FIG.mkdir(parents=True, exist_ok=True)
TAB.mkdir(parents=True, exist_ok=True)

RES = ROOT / "results"
RES2 = ROOT / "second_listener" / "results"
RESV2 = ROOT / "project_v2" / "results"

# ------------------------------------------------------------------ style ----
# Colors, markers, sizes and fonts read from the figures embedded in the report PDF.
MODELS = ["logistic", "tree", "bagging", "random_forest", "boosting"]
LABEL = {"logistic": "Logistic regression", "tree": "Classification tree", "bagging": "Bagging",
         "random_forest": "Random forest", "boosting": "Gradient boosting"}
SHORT = {"logistic": "logistic regression", "tree": "tree", "bagging": "bagging",
         "random_forest": "random forest", "boosting": "gradient boosting"}
COLOR = {"logistic": "#344b77", "tree": "#996033", "bagging": "#508db5",
         "random_forest": "#127b70", "boosting": "#945080"}
MARKER = {"logistic": "o", "tree": "s", "bagging": "^", "random_forest": "D", "boosting": "v"}
LINESTYLE = {"logistic": "-", "tree": "--", "bagging": ":", "random_forest": "-", "boosting": "-."}
INK, TICK, SPINE, GRID = "#263443", "#405263", "#aab6bf", "#dce3e7"
GINI_BAR, BAR, DASH = "#506e88", "#61748a", "#67747c"
BANDS = [("Training", 2015.5, 2023.5, "#edf2f6"), ("Validation", 2023.5, 2024.5, "#fcf1dc"),
         ("Test", 2024.5, 2026.5, "#e2f2ee")]

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10, "axes.labelsize": 10, "xtick.labelsize": 10,
    "ytick.labelsize": 10, "legend.fontsize": 10, "axes.edgecolor": SPINE, "axes.labelcolor": INK,
    "xtick.color": SPINE, "ytick.color": SPINE, "xtick.labelcolor": TICK, "ytick.labelcolor": TICK,
    "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False,
    "axes.linewidth": 1.0, "grid.color": GRID, "grid.linewidth": 0.65, "axes.axisbelow": True,
    "pdf.fonttype": 42, "legend.frameon": False})


def style_axes(ax, grid="y"):
    ax.tick_params(axis="y", length=0)
    if grid:
        ax.grid(axis=grid)


def save(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(FIG / f"{name}.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("figure", FIG / f"{name}.pdf")


# ----------------------------------------------------------- formatting ----
def f3(x):
    return f"{x:.3f}"


def signed(x, nd=3):
    s = f"{x:+.{nd}f}"
    return "+" + s[1:] if s.startswith("-") and float(s) == 0 else s


def pct(x, nd=1):
    return f"{100 * x:.{nd}f}"


def thousands(n):
    return f"{int(n):,}"


def month_year(ts):
    return pd.Timestamp(ts).strftime("%b %Y")


def write_table(name, df, tex):
    df.to_csv(TAB / f"{name}.csv", index=False)
    (TAB / f"{name}.tex").write_text(tex)
    print("table ", TAB / f"{name}.tex")


def booktabs(caption, label, colspec, header, rows, midrules=(), size="\\small"):
    """LaTeX table with booktabs, caption above the table as in the report."""
    lines = ["\\begin{table}[H]", "\\centering", size,
             f"\\caption{{{caption}}}", f"\\label{{{label}}}", f"\\begin{{tabular}}{{{colspec}}}",
             "\\toprule", " & ".join(header) + " \\\\", "\\midrule"]
    for i, r in enumerate(rows):
        if i in midrules:
            lines.append("\\midrule")
        lines.append(" & ".join(r) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}", ""]
    return "\n".join(lines)


# ----------------------------------------------------------------- data ----
feats = pd.read_csv(ROOT / "data" / "model_features.csv")
feats["start_local"] = pd.to_datetime(feats["start_local"], format="%Y-%m-%d %H:%M:%S.%f")
second = pd.read_csv(ROOT / "second_listener" / "data" / "model_features_second_listener.csv")
second["start_local"] = pd.to_datetime(second["start_local"], format="%Y-%m-%d %H:%M:%S.%f")
info = json.loads((RES / "run_info.json").read_text())
params = json.loads((RES / "params.json").read_text())

REASON = {"trackdone": "Previous track finished", "fwdbtn": "After a skip",
          "clickrow": "Selected by the listener", "backbtn": "After going back",
          "other": "Other start reasons"}
checks = []   # (item, what, computed, value printed in the report)


def check(item, what, computed, report):
    checks.append((item, what, str(computed), str(report)))


# =============================================================== Table 1 ====
dev_share = feats["device"].value_counts(normalize=True)
t1 = [
    ("Hour of day", "Reconstructed local start time", f"{feats.hour.min()}--{feats.hour.max()}"),
    ("Weekday", "Reconstructed local start date", "Monday--Sunday"),
    ("Shuffle mode", "\\texttt{shuffle}", f"On ({pct(feats.shuffle.mean())}\\%) or off"),
    ("Offline mode", "\\texttt{offline}", f"On ({pct(feats.offline.mean())}\\%) or off"),
    ("Device", "Grouped \\texttt{platform}",
     f"Phone ({pct(dev_share['phone'])}\\%), computer, smart speaker, unknown"),
    ("Start reason", "Grouped \\texttt{reason\\_start}",
     "Previous track finished, after a skip, selected by the listener, after going back, other"),
    ("First play of track", "No earlier play of the same track",
     f"Yes ({pct(feats.first_play_track.mean())}\\%) or no"),
    ("Earlier track plays", "Previous plays of the same track",
     f"{feats.prior_plays_track.min()}--{thousands(feats.prior_plays_track.max())}"),
    ("Earlier artist plays", "Previous plays of the same artist",
     f"{feats.prior_plays_artist.min()}--{thousands(feats.prior_plays_artist.max())}"),
    ("Session position", "Order of the play within its session",
     f"{feats.session_position.min()}--{thousands(feats.session_position.max())}"),
    ("Gap since previous play", "Current start time minus previous end time",
     "Minutes ($\\geq 0$); missing for the first play"),
]
assert feats.gap_min.min() >= 0 and feats.gap_min.isna().sum() == 1
write_table("table1_features",
            pd.DataFrame(t1, columns=["Feature", "Construction", "Values"]),
            booktabs("Features available at track start. Percentages and observed ranges "
                     "describe the primary listener's full history.", "tab:features",
                     "p{3.2cm}p{4.2cm}p{4.8cm}", ["Feature", "Construction", "Values"],
                     [list(r) for r in t1]))
check("Table 1", "shuffle on (%)", pct(feats.shuffle.mean()), "24.2")
check("Table 1", "offline on (%)", pct(feats.offline.mean()), "2.4")
check("Table 1", "phone (%)", pct(dev_share["phone"]), "83.7")
check("Table 1", "first play of track (%)", pct(feats.first_play_track.mean()), "20.1")
check("Table 1", "hour range", f"{feats.hour.min()}-{feats.hour.max()}", "0-23")
check("Table 1", "earlier track plays range",
      f"{feats.prior_plays_track.min()}-{feats.prior_plays_track.max()}", "0-362")
check("Table 1", "earlier artist plays range",
      f"{feats.prior_plays_artist.min()}-{thousands(feats.prior_plays_artist.max())}", "0-11,837")
check("Table 1", "session position range",
      f"{feats.session_position.min()}-{feats.session_position.max()}", "1-416")
# skip rates by start reason quoted in Section 3.4
for code, r in [("fwdbtn", "66.1"), ("trackdone", "12.0"), ("clickrow", "4.9")]:
    check("Text 3.4", f"skip rate {REASON[code]} (%)", pct(feats.skip[feats.start_reason == code].mean()), r)

# =============================================================== Table 2 ====
t2 = []
for name, split in [("Training", "train"), ("Validation", "validation"), ("Test", "test")]:
    s = feats[feats.split == split]
    t2.append(("Primary" if split == "train" else "", name,
               f"{month_year(s.start_local.min())}--{month_year(s.start_local.max())}",
               len(s), s.skip.mean()))
t2.append(("Second", "External test",
           f"{month_year(second.start_local.min())}--{month_year(second.start_local.max())}",
           len(second), second.skip.mean()))
report_t2 = [("May 2016-Dec 2023", "87,752", "27.6"), ("Jan 2024-Dec 2024", "8,421", "17.1"),
             ("Jan 2025-Sep 2026", "15,900", "15.0"), ("Mar 2020-Nov 2026", "14,408", "37.2")]
for (_, nm, per, k, r), (rp, rk, rr) in zip(t2, report_t2):
    check("Table 2", f"{nm} period", per.replace("--", "-"), rp)
    check("Table 2", f"{nm} plays", thousands(k), rk)
    check("Table 2", f"{nm} skipped (%)", pct(r), rr)
write_table("table2_samples",
            pd.DataFrame([(l, nm, per.replace("--", "-"), k, round(100 * r, 1))
                          for l, nm, per, k, r in t2],
                         columns=["Listener", "Sample", "Period", "Plays", "Skipped (%)"]),
            booktabs("Training, validation and test samples. Model fitting and selection use "
                     "only the primary listener's history.", "tab:split", "lllrr",
                     ["Listener", "Sample", "Period", "Plays", "Skipped (\\%)"],
                     [[l, nm, per, thousands(k), pct(r)] for l, nm, per, k, r in t2],
                     midrules=(3,)))

# ============================================================== Figure 1 ====
by_year = feats.groupby("year").agg(plays=("skip", "size"), rate=("skip", "mean")).reset_index()
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(6.99, 4.26), sharex=True,
                               gridspec_kw={"height_ratios": [1, 1], "hspace": 0.28})
for ax in (ax1, ax2):
    for _, x0, x1, col in BANDS:
        ax.axvspan(x0, x1, color=col, zorder=0, lw=0)
    style_axes(ax)
ax1.plot(by_year.year, by_year.rate, color=COLOR["logistic"], lw=1.7, marker="o", ms=4, zorder=3)
ax1.set_ylim(0, 0.40)
ax1.set_yticks([0, 0.1, 0.2, 0.3, 0.4])
ax1.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
ax1.set_ylabel("Skip rate")
for name, x0, x1, _ in BANDS:
    ax1.text((x0 + x1) / 2, 1.02, name, transform=ax1.get_xaxis_transform(), ha="center",
             va="bottom", fontsize=9, color=INK)
ax2.bar(by_year.year, by_year.plays, width=0.55, color=BAR, zorder=3)
ax2.set_ylim(0, 20000)
ax2.set_yticks([0, 5000, 10000, 15000, 20000])
ax2.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:,.0f}"))
ax2.set_ylabel("Music plays")
ax2.set_xticks(by_year.year)
ax2.tick_params(axis="x", labelsize=9)
ax2.set_xlim(2015.5, 2026.5)
save(fig, "fig1_skip_rate_by_year")
yr = by_year.set_index("year").rate
check("Text 3.4", "annual skip rate 2018-2021 (%)",
      f"{100 * yr.loc[2018:2021].min():.0f}-{100 * yr.loc[2018:2021].max():.0f}", "28-34")
check("Text 3.4", "annual skip rate 2023 onward (%)",
      f"{100 * yr.loc[2023:].min():.0f}-{100 * yr.loc[2023:].max():.0f}", "14-17")

# ====================================================== Table 3 (no numbers) ====
t3 = [("Logistic regression", "linear in the log-odds", "interpretable baseline", "none"),
      ("Classification tree", "one pruned tree", "single-tree benchmark", "$\\alpha$"),
      ("Bagging", "average of $B$ unpruned trees", "gain from averaging", "leaf size"),
      ("Random forest", "bagging, $m$ predictors per split", "gain from decorrelation",
       "$m$, leaf size"),
      ("Gradient boosting", "$B$ shallow trees in sequence", "bias reduction",
       "$B$, $\\lambda$, $d$")]
write_table("table3_models",
            pd.DataFrame(t3, columns=["Model", "Prediction", "Role", "Hyperparameters"]),
            booktabs("The five models compared in the analysis.", "tab:models",
                     "lp{3.2cm}p{3.4cm}l", ["Model", "Prediction", "Role", "Hyperparameters"],
                     [list(r) for r in t3]))

# =============================================================== Table 4 ====
B = info["final_B"]
tune_tree = pd.read_csv(RES / "tuning_tree.csv")
alpha = params["tree"]["ccp_alpha"]
leaves = int(tune_tree.loc[(tune_tree.ccp_alpha - alpha).abs().idxmin(), "leaves"])
rf, gb = params["random_forest"], params["boosting"]
t4 = [("Logistic regression", "none"),
      ("Classification tree", f"$\\alpha = {alpha:.6f}$ ({leaves} leaves)"),
      ("Bagging", f"minimum leaf size {params['bagging']['min_samples_leaf']}"),
      ("Random forest", f"$m = {rf['max_features']}$, minimum leaf size {rf['min_samples_leaf']}"),
      ("Gradient boosting", f"$B = {gb['n_estimators']}$, $\\lambda = {gb['learning_rate']}$, "
                            f"$d = {gb['max_depth']}$")]
write_table("table4_hyperparameters",
            pd.DataFrame([(m, v.replace("$", "").replace("\\alpha", "alpha").replace("\\lambda", "lambda"))
                          for m, v in t4], columns=["Model", "Selected values"]),
            booktabs("Hyperparameter values selected on the validation period. The number of trees "
                     f"in bagging and the random forest is not tuned but fixed at $B = {B}$ "
                     "(Section~\\ref{sec:training}).", "tab:hyperparameters", "ll",
                     ["Model", "Selected values"], [list(r) for r in t4]))
check("Table 4", "fixed B", B, "500")
check("Table 4", "tree alpha", f"{alpha:.6f}", "0.000092")
check("Table 4", "tree leaves", leaves, "43")
check("Table 4", "bagging minimum leaf size", params["bagging"]["min_samples_leaf"], "400")
check("Table 4", "random forest m", rf["max_features"], "4")
check("Table 4", "random forest minimum leaf size", rf["min_samples_leaf"], "200")
check("Table 4", "boosting B, lambda, d",
      f"{gb['n_estimators']}, {gb['learning_rate']}, {gb['max_depth']}", "220, 0.05, 4")

# =============================================================== Table 5 ====
met = pd.read_csv(RES / "metrics_test.csv").set_index("model").loc[MODELS]


def performance_table(m, caption, label):
    best_auc, best_ll, best_acc = m.auc.idxmax(), m.log_loss.idxmin(), m.accuracy.idxmax()
    bold = lambda s, b: f"\\textbf{{{s}}}" if b else s  # noqa: E731
    rows, csv = [], []
    for k in MODELS:
        r = m.loc[k]
        rows.append([LABEL[k],
                     f"{bold(f3(r.auc), k == best_auc)} [{f3(r.auc_lo)}, {f3(r.auc_hi)}]",
                     bold(f3(r.log_loss), k == best_ll), bold(pct(r.accuracy), k == best_acc)])
        csv.append([LABEL[k], round(r.auc, 3), round(r.auc_lo, 3), round(r.auc_hi, 3),
                    round(r.log_loss, 3), round(100 * r.accuracy, 1)])
    triv = m.trivial_accuracy.iloc[0]
    rows.append(["Always predict no skip", "0.500", "---", pct(triv)])
    csv.append(["Always predict no skip", 0.5, None, None, None, round(100 * triv, 1)])
    tex = booktabs(caption, label, "lrrr",
                   ["Model", "Test AUC [95\\% CI]", "Log loss", "Accuracy (\\%)"], rows,
                   midrules=(5,))
    return pd.DataFrame(csv, columns=["Model", "AUC", "AUC_lo", "AUC_hi", "Log loss",
                                      "Accuracy (%)"]), tex


def check_performance(item, m, report):
    for k, (a, lo, hi, ll, acc) in [(k, v) for k, v in report.items() if k != "_bold"]:
        r = m.loc[k]
        check(item, f"{LABEL[k]} AUC", f3(r.auc), a)
        check(item, f"{LABEL[k]} AUC lower", f3(r.auc_lo), lo)
        check(item, f"{LABEL[k]} AUC upper", f3(r.auc_hi), hi)
        check(item, f"{LABEL[k]} log loss", f3(r.log_loss), ll)
        check(item, f"{LABEL[k]} accuracy (%)", pct(r.accuracy), acc)
    check(item, "bold AUC / log loss / accuracy",
          f"{m.auc.idxmax()}/{m.log_loss.idxmin()}/{m.accuracy.idxmax()}", report["_bold"])


n_test = int((feats.split == "test").sum())
df5, tex5 = performance_table(
    met, f"Predictive performance on the primary listener's {thousands(n_test)} held-out plays. "
    "Brackets give 95\\% session-bootstrap intervals. Accuracy uses a threshold of 0.5. Bold "
    "indicates the best point estimate in each column.", "tab:test")
write_table("table5_test", df5, tex5)
check_performance("Table 5", met, {
    "logistic": ("0.828", "0.808", "0.845", "0.313", "88.2"),
    "tree": ("0.823", "0.801", "0.840", "0.317", "87.8"),
    "bagging": ("0.825", "0.805", "0.843", "0.317", "87.8"),
    "random_forest": ("0.830", "0.810", "0.847", "0.311", "88.4"),
    "boosting": ("0.828", "0.808", "0.844", "0.316", "87.8"),
    "_bold": "random_forest/random_forest/random_forest"})
check("Table 5", "always no skip accuracy (%)", pct(met.trivial_accuracy.iloc[0]), "85.0")
check("Table 5", "test plays (caption)", thousands(n_test), "15,900")
check("Text 5.1", "mean predicted skip probability (%)",
      f"{100 * met.mean_pred.min():.1f}-{100 * met.mean_pred.max():.1f}", "16.6-17.5")
check("Text 5.1", "accuracy gain over always-no-skip (pp)",
      f"{100 * (met.accuracy - met.trivial_accuracy).min():.1f}-"
      f"{100 * (met.accuracy - met.trivial_accuracy).max():.1f}", "2.8-3.4")

# ============================================================== Figure 2 ====
FEATURE_LABEL = {"start_reason": "Start reason", "device": "Device",
                 "prior_plays_artist": "Earlier artist plays", "session_position": "Session position",
                 "hour": "Hour", "shuffle": "Shuffle", "prior_plays_track": "Earlier track plays",
                 "track history (first play, earlier plays)": "Track history (joint)",
                 "weekday": "Weekday", "offline": "Offline", "first_play_track": "First track play",
                 "gap_min": "Gap since previous play"}
gini = pd.read_csv(RES / "importance_gini_random_forest.csv", index_col=0).iloc[:, 0]
gini = gini / gini.sum()
perm = pd.read_csv(RES / "importance_permutation_random_forest.csv", index_col="feature")
order = list(perm.sort_values("mean", ascending=False).index)


def perm_label(v):
    return f"{v:.3f}" if round(abs(v), 3) > 0 else f"{v:.4f}"


fig, (axg, axp) = plt.subplots(1, 2, figsize=(7.03, 4.13), sharey=True,
                               gridspec_kw={"wspace": 0.25})
yy = np.arange(len(order))[::-1]
for yi, f in zip(yy, order):
    if f in gini.index:
        axg.barh(yi, gini[f], color=GINI_BAR, height=0.6)
        axg.text(gini[f] + 0.012, yi, f"{100 * gini[f]:.1f}%", va="center", fontsize=8.5, color=INK)
    else:
        axg.text(0.02, yi, "—", va="center", fontsize=8.5, color=DASH)
    v = perm.loc[f, "mean"]
    axp.barh(yi, v, color=COLOR["random_forest"], height=0.6)
    axp.text(max(v, 0) + 0.003, yi, perm_label(v), va="center", fontsize=8.5, color=INK)
axg.set_xlim(0, 1.0)
axg.set_xticks([0, 0.4, 0.8])
axg.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
axp.set_xlim(0, 0.22)
axp.set_xticks([0.0, 0.1, 0.2])
axg.set_yticks(yy)
axg.set_yticklabels([FEATURE_LABEL[f] for f in order])
axg.set_ylim(-0.6, len(order) - 0.4)
axg.set_title("Training Gini share", fontsize=10, fontweight="bold", color=INK)
axp.set_title("Test AUC decrease", fontsize=10, fontweight="bold", color=INK)
for ax in (axg, axp):
    style_axes(ax, grid="x")
save(fig, "fig2_importance_rf")
report_f2 = {"start_reason": ("83.5%", "0.196"), "device": ("4.4%", "0.049"),
             "prior_plays_artist": ("2.2%", "0.005"), "session_position": ("3.5%", "0.004"),
             "hour": ("0.9%", "0.002"), "shuffle": ("1.0%", "0.002"),
             "prior_plays_track": ("1.2%", "0.001"),
             "track history (first play, earlier plays)": ("—", "0.001"),
             "weekday": ("0.5%", "0.001"), "offline": ("0.0%", "0.0003"),
             "first_play_track": ("0.1%", "0.0002"), "gap_min": ("2.8%", "-0.0001")}
check("Figure 2", "row order", ", ".join(FEATURE_LABEL[f] for f in order),
      ", ".join(FEATURE_LABEL[f] for f in report_f2))
for f, (g, p) in report_f2.items():
    check("Figure 2", f"{FEATURE_LABEL[f]} Gini share",
          f"{100 * gini[f]:.1f}%" if f in gini.index else "—", g)
    check("Figure 2", f"{FEATURE_LABEL[f]} test AUC decrease", perm_label(perm.loc[f, "mean"]), p)

# =============================================================== Table 6 ====
pred = pd.read_csv(RES / "predictions_test.csv")
test = feats[feats.split == "test"].reset_index(drop=True)
assert len(pred) == len(test)
assert (pred.session.values == test.session.values).all() and (pred.skip.values == test.skip.values).all()
pred["start_reason"] = test.start_reason.values
t6, csv6 = [], []
for code, nm in REASON.items():
    g = pred[pred.start_reason == code]
    aucs = [roc_auc_score(g.skip, g[f"p_{k}"]) for k in MODELS]
    t6.append([nm, thousands(len(g)), pct(g.skip.mean()), f"{min(aucs):.2f}--{max(aucs):.2f}"])
    csv6.append([nm, len(g), round(100 * g.skip.mean(), 1), round(min(aucs), 2), round(max(aucs), 2)]
                + [round(a, 4) for a in aucs])
write_table("table6_within_start_reason",
            pd.DataFrame(csv6, columns=["Start reason", "Plays", "Skipped (%)", "AUC min", "AUC max"]
                         + [f"AUC {LABEL[k]}" for k in MODELS]),
            booktabs("Skip rates and within-group AUC on the primary listener's test plays. Each "
                     "range gives the lowest and highest AUC across the five models.",
                     "tab:withinstart", "lrrr", ["Start reason", "Plays", "Skipped (\\%)", "AUC range"],
                     t6))
report_t6 = [("11,076", "7.4", "0.65-0.67"), ("2,405", "59.0", "0.54-0.60"),
             ("1,287", "2.1", "0.46-0.53"), ("295", "16.3", "0.50-0.55"), ("837", "7.8", "0.58-0.68")]
for row, (k, r, a) in zip(t6, report_t6):
    check("Table 6", f"{row[0]} plays", row[1], k)
    check("Table 6", f"{row[0]} skipped (%)", row[2], r)
    check("Table 6", f"{row[0]} AUC range", row[3].replace("--", "-"), a)
v2c = RESV2 / "compare_within_start_reason.csv"
if v2c.exists():   # the same AUCs were saved earlier as the v1 columns of this file
    old = pd.read_csv(v2c).set_index("start_reason")
    gap = max(abs(roc_auc_score(pred.skip[pred.start_reason == c], pred[f"p_{k}"][pred.start_reason == c])
                  - old.loc[c, f"v1_{k}"]) for c in REASON for k in MODELS)
    check("Table 6", "max difference from project_v2 compare_within_start_reason.csv (v1)",
          f"{gap:.1e}" if gap > 1e-12 else "0", "0")
sr = pd.read_csv(RES2 / "start_reason_benchmark.csv").set_index("data")
check("Text 5.1", "start-reason-only AUC, primary test", f"{sr.loc['primary test', 'auc']:.2f}", "0.77")

# =============================================================== Table 7 ====
holm = pd.read_csv(RES / "holm_auc.csv").sort_values("p_holm", kind="stable").reset_index(drop=True)
t7, csv7 = [], []
for _, r in holm.iterrows():
    a, b, dif, lo, hi = r.model, r.minus, r["diff"], r.lo, r.hi
    if a == "tree":                      # the report always writes "... - tree"
        a, b, dif, lo, hi = b, a, -dif, -hi, -lo
    t7.append([f"{LABEL[a]} $-$ {SHORT[b]}", f"${signed(dif)}$ [${signed(lo)}$, ${signed(hi)}$]",
               f3(r.p_holm)])
    csv7.append([f"{LABEL[a]} - {SHORT[b]}", round(dif, 3), round(lo, 3), round(hi, 3),
                 round(r.p_holm, 3)])
write_table("table7_paired_differences",
            pd.DataFrame(csv7, columns=["Comparison", "Difference", "lo", "hi", "Holm p"]),
            booktabs("Paired differences in test AUC between the five models. Brackets give 95\\% "
                     "paired session-bootstrap intervals, and the last column gives the p-value "
                     "after the Holm adjustment over the ten pairs (Section~\\ref{sec:evaluation}).",
                     "tab:pairs", "lrr", ["Comparison", "Difference [95\\% CI]", "Holm $p$"], t7))
report_t7 = [("Random forest - bagging", "+0.004", "+0.002", "+0.007", "0.005"),
             ("Random forest - tree", "+0.007", "+0.004", "+0.011", "0.009"),
             ("Logistic regression - tree", "+0.005", "+0.002", "+0.009", "0.024"),
             ("Gradient boosting - tree", "+0.005", "+0.001", "+0.010", "0.084"),
             ("Bagging - tree", "+0.003", "-0.001", "+0.006", "0.714"),
             ("Gradient boosting - random forest", "-0.002", "-0.005", "+0.001", "0.805"),
             ("Gradient boosting - bagging", "+0.002", "-0.001", "+0.006", "0.805"),
             ("Random forest - logistic regression", "+0.002", "-0.002", "+0.006", "0.805"),
             ("Bagging - logistic regression", "-0.002", "-0.007", "+0.002", "0.805"),
             ("Gradient boosting - logistic regression", "+0.000", "-0.005", "+0.005", "0.965")]
for row, (nm, d_, lo, hi, p) in zip(csv7, report_t7):
    check("Table 7", f"row order: {nm}", row[0], nm)
    check("Table 7", f"{nm} difference", signed(row[1]), d_)
    check("Table 7", f"{nm} lower", signed(row[2]), lo)
    check("Table 7", f"{nm} upper", signed(row[3]), hi)
    check("Table 7", f"{nm} Holm p", f3(row[4]), p)

# ============================================================== Figure 3 ====
fig, ax = plt.subplots(figsize=(5.99, 2.85))
for k in ("bagging", "random_forest"):
    c = pd.read_csv(RES / f"oob_curve_{k}.csv")
    ax.plot(c.B, c.oob_auc, color=COLOR[k], lw=1.7, ls="--" if k == "bagging" else "-",
            marker=MARKER[k], ms=4, label=LABEL[k])
ax.set_xticks([25, 100, 200, 300, 400, 500])
ax.set_yticks([0.832, 0.833, 0.834, 0.835])
ax.set_ylim(0.832, 0.8352)
ax.yaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter("%.3f"))
ax.set_xlabel("Number of trees")
ax.set_ylabel("Out-of-bag AUC")
ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=2)
style_axes(ax)
save(fig, "fig3_oob_curve")
# The text (5.3) reads where the curves visibly flatten in Figure 4 of the report (fig3_oob_curve): ~100 trees for bagging and
# ~200 for the forest. run_info.json uses a stricter automatic rule (first B within 0.001 of the
# AUC at B = 500), which gives 25 and 100. Both are fine; this line only checks the rule.
check("Text 5.3", "OOB within 0.001 of B=500 (text: ~100, ~200 by eye)",
      f"{info['oob_level_off_B']['bagging']}, {info['oob_level_off_B']['random_forest']}", "25, 100")

# ============================================================== Figure 4 ====
mon = pd.read_csv(RES / "auc_by_month.csv")
fig, ax = plt.subplots(figsize=(7.27, 3.5))
x = np.arange(len(mon))
for k in MODELS:
    ax.plot(x, mon[k], color=COLOR[k], ls=LINESTYLE[k], lw=1.3, marker=MARKER[k], ms=3.5,
            label=LABEL[k])
ticks = [i for i, m in enumerate(mon.month) if m.endswith(("-01", "-04", "-07", "-10"))]
ticks.append(len(mon) - 1)
ax.set_xticks(ticks)
ax.set_xticklabels([pd.Timestamp(mon.month[i] + "-01").strftime("%b\n%Y") for i in ticks])
ax.set_ylim(0.70, 0.905)
ax.set_yticks([0.70, 0.75, 0.80, 0.85, 0.90])
ax.yaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter("%.2f"))
ax.set_ylabel("Monthly test AUC")
ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=3, fontsize=9,
          columnspacing=1.5, handlelength=2.2)
style_axes(ax)
save(fig, "fig4_auc_by_month")
corr = mon[MODELS].corr().values[np.triu_indices(5, 1)]
check("Text 5.4", "monthly AUC range", f"{mon[MODELS].min().min():.2f}-{mon[MODELS].max().max():.2f}",
      "0.71-0.89")
check("Text 5.4", "correlation of monthly AUCs", f"{corr.min():.2f}-{corr.max():.2f}", "0.95-0.99")
check("Text 5.4", "test months", len(mon), "21")

# ============================================================== Figure 5 ====
lc = pd.read_csv(RES / "learning_curve.csv")
best = info["best_on_validation"]
fig, ax = plt.subplots(figsize=(5.93, 3.0))
xx = np.arange(len(lc))
ax.errorbar(xx, lc.test_auc, yerr=[lc.test_auc - lc.auc_lo, lc.auc_hi - lc.test_auc],
            color=COLOR[best], fmt="-" + MARKER[best], ms=5, lw=1.3, capsize=4, capthick=1.4)
ax.set_xticks(xx)
ax.set_xticklabels([f"{m} mo." if m != "all" else "Full history" for m in lc.months.astype(str)])
ax.set_xlabel("Training window ending December 2023")
ax.set_ylabel("Test AUC")
ax.set_ylim(0.74, 0.845)
ax.set_yticks([0.74, 0.76, 0.78, 0.80, 0.82, 0.84])
ax.yaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter("%.2f"))
style_axes(ax)
save(fig, "fig5_learning_curve")
lci = lc.set_index(lc.months.astype(str))
for m, v in zip(["3", "6", "12", "24"], ["0.771", "0.793", "0.809", "0.820"]):
    check("Text 5.4", f"learning curve {m} months", f3(lci.loc[m, "test_auc"]), v)
check("Figure 5", "model used", LABEL[best], "Gradient boosting")

# =============================================================== Table 8 ====
ext = pd.read_csv(RES2 / "metrics_external.csv").set_index("model").loc[MODELS]
df8, tex8 = performance_table(
    ext, f"Predictive performance on the second listener's {thousands(len(second))} external test "
    "plays. Brackets give 95\\% session-bootstrap intervals. Accuracy uses a threshold of 0.5. Bold "
    "indicates the best point estimate in each column.", "tab:external")
write_table("table8_external", df8, tex8)
check_performance("Table 8", ext, {
    "logistic": ("0.869", "0.857", "0.880", "0.414", "86.6"),
    "tree": ("0.876", "0.865", "0.886", "0.425", "83.7"),
    "bagging": ("0.874", "0.862", "0.885", "0.421", "85.7"),
    "random_forest": ("0.874", "0.862", "0.885", "0.418", "86.5"),
    "boosting": ("0.872", "0.861", "0.882", "0.429", "84.3"),
    "_bold": "tree/logistic/logistic"})
check("Table 8", "always no skip accuracy (%)", pct(ext.trivial_accuracy.iloc[0]), "62.8")
check("Table 8", "external plays (caption)", thousands(len(second)), "14,408")
check("Table 8", "external plays (second_listener/results/run_info.json)",
      thousands(json.loads((RES2 / "run_info.json").read_text())["external_plays"]), "14,408")
check("Text 5.5", "start-reason-only AUC, second listener", f3(sr.loc["second listener", "auc"]), "0.875")
check("Text 5.5", "start-reason-only log loss, second listener",
      f3(sr.loc["second listener", "log_loss"]), "0.400")
check("Text 5.5", "mean predicted skip probability (%)",
      f"{100 * ext.mean_pred.min():.1f}-{100 * ext.mean_pred.max():.1f}", "32.9-33.5")
w2 = pd.read_csv(RES2 / "within_start_auc.csv").set_index("start_reason")
two = w2.loc[["fwdbtn", "trackdone"], [f"auc_{k}" for k in MODELS]].values
check("Text 5.5", "within-group AUC, two largest groups", f"{two.min():.2f}-{two.max():.2f}", "0.46-0.51")
for code, r in [("fwdbtn", "82.0"), ("trackdone", "13.2"), ("clickrow", "0.7")]:
    check("Text 5.5", f"second listener skip rate {REASON[code]} (%)", pct(w2.loc[code, "skip_rate"]), r)
h2 = pd.read_csv(RES2 / "holm_auc.csv")
clear2 = h2[h2.clear]
check("Text 5.5", "clear pairs after Holm, second listener",
      "; ".join(f"{a}-{b} {r:+.3f} [{lo:.3f}, {hi:.3f}] p={p:.3f}" for a, b, r, lo, hi, p in
                clear2[["model", "minus", "diff", "lo", "hi", "p_holm"]].itertuples(index=False)),
      "random_forest-logistic +0.005 [0.002, 0.008] p=0.020")

# =============================================================== Table 9 ====
cmp = pd.read_csv(RESV2 / "compare_v1_v2.csv")
cmp = cmp[cmp.measure == "auc"].set_index("model").loc[MODELS]
t9 = [[LABEL[k], f3(r.v1), f3(r.v2), f"${signed(r.v2_minus_v1)}$ [${signed(r.lo)}$, ${signed(r.hi)}$]"]
      for k, r in cmp.iterrows()]
write_table("table9_skip_history",
            pd.DataFrame([[LABEL[k], round(r.v1, 3), round(r.v2, 3), round(r.v2_minus_v1, 3),
                           round(r.lo, 3), round(r.hi, 3)] for k, r in cmp.iterrows()],
                         columns=["Model", "Without", "With", "Difference", "lo", "hi"]),
            booktabs(f"Test AUC on the primary listener's {thousands(n_test)} held-out plays without "
                     "and with the two skip rates of Equation~(\\ref{eq:skiprate}). Brackets give "
                     "95\\% paired session-bootstrap intervals for the difference.", "tab:skiphistory",
                     "lrrr", ["Model", "Without", "With", "Difference [95\\% CI]"], t9))
report_t9 = {"logistic": ("0.828", "0.849", "+0.021", "+0.016", "+0.028"),
             "tree": ("0.823", "0.839", "+0.017", "+0.009", "+0.025"),
             "bagging": ("0.825", "0.849", "+0.023", "+0.017", "+0.031"),
             "random_forest": ("0.830", "0.850", "+0.020", "+0.014", "+0.028"),
             "boosting": ("0.828", "0.851", "+0.023", "+0.016", "+0.030")}
for k, (w0, w1, d_, lo, hi) in report_t9.items():
    r = cmp.loc[k]
    check("Table 9", f"{LABEL[k]} without", f3(r.v1), w0)
    check("Table 9", f"{LABEL[k]} with", f3(r.v2), w1)
    check("Table 9", f"{LABEL[k]} difference", signed(r.v2_minus_v1), d_)
    check("Table 9", f"{LABEL[k]} lower", signed(r.lo), lo)
    check("Table 9", f"{LABEL[k]} upper", signed(r.hi), hi)
    check("Table 9", f"{LABEL[k]} without = Table 5 AUC", f3(r.v1), f3(met.loc[k, "auc"]))

# ================================================================ checks ====
rows = [(i, w, c, r, "ok" if c == r else "DIFFERS") for i, w, c, r in checks]
bad = [r for r in rows if r[4] != "ok"]
lines = [f"Numbers in the generated tables and figures compared with the report PDF "
         f"(version 5, {len(rows)} checks, {len(bad)} differ).", ""]
lines += [f"{i:<10} {w:<58} script={c:<30} report={r:<30} {s}" for i, w, c, r, s in rows]
(OUT / "check_against_report.txt").write_text("\n".join(lines) + "\n")
print(f"\n{len(rows)} checks against the report, {len(bad)} differ:")
for i, w, c, r, _ in bad:
    print(f"  {i}: {w}: script {c}, report {r}")

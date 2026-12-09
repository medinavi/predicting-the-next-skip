"""Figure 1 as a single panel: music plays per year (bars, left axis) and skip rate
(line, right axis), with the training, validation and test periods shaded.

    python code/make_fig1_single_panel.py      # writes report_outputs/figures/fig1_single_panel_final_v2.pdf/.png

Reads only data/model_features.csv (name-free table) and writes only these two files.
The figure is 458.6 pt wide like Figure 1 of the report, and the plot area is as tall as one
panel of the original two-panel figure (100.7 pt). Colors and fonts follow the report.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import FuncFormatter, PercentFormatter  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "report_outputs" / "figures"
OUT.mkdir(parents=True, exist_ok=True)
NAME = "fig1_single_panel_final_v2"

LINE, BAR = "#344b77", "#9aa8b8"
INK, TICK, SPINE = "#263443", "#405263", "#aab6bf"
BANDS = [("Training", 2015.5, 2023.5, "#edf2f6"), ("Validation", 2023.5, 2024.5, "#fcf1dc"),
         ("Test", 2024.5, 2026.5, "#e2f2ee")]
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": SPINE, "axes.labelcolor": INK,
    "xtick.color": SPINE, "ytick.color": SPINE, "xtick.labelcolor": TICK, "ytick.labelcolor": TICK,
    "axes.spines.top": False, "axes.spines.left": False, "axes.spines.right": False,
    "pdf.fonttype": 42})

d = pd.read_csv(ROOT / "data" / "model_features.csv", usecols=["year", "skip"])
by_year = d.groupby("year").agg(plays=("skip", "size"), rate=("skip", "mean")).reset_index()

# fixed plot area in inches (352 x 100.7 pt); the margins only need to hold the labels
w, h = 352 / 72, 100.7 / 72
fig = plt.figure(figsize=(w + 2.0, h + 1.2))
ax = fig.add_axes([1.0 / (w + 2.0), 0.6 / (h + 1.2), w / (w + 2.0), h / (h + 1.2)])

for _, x0, x1, col in BANDS:
    ax.axvspan(x0, x1, color=col, zorder=0, lw=0)
bars = ax.bar(by_year.year, by_year.plays, width=0.55, color=BAR, zorder=2)
ax.set_ylim(0, 20000)
ax.set_yticks([0, 5000, 10000, 15000, 20000])
ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}"))
ax.set_ylabel("Music plays")
ax.tick_params(axis="y", length=0)
ax.set_xticks(by_year.year)
ax.set_xlim(2015.5, 2026.5)

ax2 = ax.twinx()   # right axis: 0-40% lines up with the left axis (0-20,000)
(line,) = ax2.plot(by_year.year, by_year.rate, color=LINE, lw=1.7, marker="o", ms=4, zorder=3)
ax2.set_ylim(0, 0.40)
ax2.set_yticks([0, 0.1, 0.2, 0.3, 0.4])
ax2.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
ax2.set_ylabel("Skip rate")
ax2.tick_params(axis="y", length=0)
ax2.spines[["top", "left", "right"]].set_visible(False)
for a in (ax, ax2):   # numbers on the years and on both y axes
    a.tick_params(axis="both", labelsize=8)

for name, x0, x1, _ in BANDS:
    ax.text((x0 + x1) / 2, 1.02, name, transform=ax.get_xaxis_transform(), ha="center",
            va="bottom", fontsize=9, color=INK)
# legend under the year labels, with a clear gap: plays first, then skip rate
ax.legend([bars, line], ["Music plays", "Skip rate"], loc="upper center",
          bbox_to_anchor=(0.5, -0.30 / h - 0.12), ncol=2, frameon=False, fontsize=9)

for ext in ("pdf", "png"):
    fig.savefig(OUT / f"{NAME}.{ext}", dpi=300, bbox_inches="tight")
print("saved", OUT / f"{NAME}.pdf")

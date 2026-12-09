"""Figure 1 of the Dataset section: skip rate and number of plays per year, with the time split."""
import sys
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

feats = pd.read_csv(sys.argv[1])
out = sys.argv[2]

by_year = feats.groupby("year").agg(plays=("skip", "size"), rate=("skip", "mean")).reset_index()

BLUE, INK, MUTED, GRID = "#2a78d6", "#0b0b0b", "#898781", "#e1e0d9"
BANDS = [("Training", 2015.5, 2023.5, "#f3f2ee"), ("Validation", 2023.5, 2024.5, "#e6e4dd"),
         ("Test", 2024.5, 2026.5, "#d8d6cc")]

plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                     "xtick.color": MUTED, "ytick.color": MUTED})
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(6.3, 3.9), sharex=True,
                               gridspec_kw={"height_ratios": [2.2, 1], "hspace": 0.12})

for ax in (ax1, ax2):
    for name, x0, x1, col in BANDS:
        ax.axvspan(x0, x1, color=col, zorder=0, lw=0)
    ax.grid(axis="y", color=GRID, lw=0.8, zorder=1)
    ax.spines[["top", "right"]].set_visible(False)

ax1.plot(by_year.year, by_year.rate * 100, color=BLUE, lw=2, marker="o", ms=5,
         markeredgecolor="white", markeredgewidth=1.5, zorder=3, solid_capstyle="round")
ax1.set_ylim(0, 40)
ax1.set_ylabel("plays skipped (%)")
for name, x0, x1, _ in BANDS:
    ax1.text((x0 + x1) / 2, 37.5, name, ha="center", va="top", fontsize=8.5, color=INK)

ax2.bar(by_year.year, by_year.plays / 1000, width=0.6, color=BLUE, alpha=0.55, zorder=3)
ax2.set_ylabel("plays (1,000)")
ax2.set_ylim(0, 20)
ax2.set_xticks(by_year.year)
ax2.set_xlim(2015.5, 2026.5)
ax2.set_xlabel("year (2026 runs to September)")

fig.savefig(out, bbox_inches="tight")
fig.savefig(out.replace(".pdf", ".png"), dpi=200, bbox_inches="tight")
print(by_year.to_string(index=False))

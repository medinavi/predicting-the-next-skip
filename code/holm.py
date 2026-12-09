"""Holm adjustment of the paired differences in test AUC (Section 4.5 of the report).

    python code/holm.py results

Reads results/differences.csv, written by run_analysis.py, and needs no refitting.
For each of the ten pairs of models, the two-sided bootstrap p-value is twice the
smaller share of the 2,000 session resamples on one side of zero. With 2,000
resamples the smallest p-value that can be measured is 1/2,000, so a difference that
is positive (or negative) in every resample gets p = 0.0005. Holm's method then
multiplies the smallest p-value by 10, the next by 9, and so on, keeping the adjusted
values in increasing order, and a difference is called clear if its adjusted p-value
is below 0.05.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

N_BOOT = 2000
res = Path(sys.argv[1] if len(sys.argv) > 1 else "results")

d = pd.read_csv(res / "differences.csv")
a = d[(d["measure"] == "auc") & (d["minus"] != "always_no_skip")].copy()
assert len(a) == 10, "expected the ten pairs of the five models"

share = a["share_of_resamples_positive"]
a["p"] = np.clip(2 * np.minimum(share, 1 - share), 1 / N_BOOT, 1)
a = a.sort_values("p").reset_index(drop=True)
m = len(a)
a["p_holm"] = np.minimum(1, np.maximum.accumulate((m - np.arange(m)) * a["p"]))
a["clear"] = a["p_holm"] < 0.05

a.to_csv(res / "holm_auc.csv", index=False)
print(a[["model", "minus", "diff", "lo", "hi", "p", "p_holm", "clear"]].round(4).to_string(index=False))

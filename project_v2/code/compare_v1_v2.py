"""Compare version 1 (context features) with version 2 (context + taste) on the test period.

    cd project_v2
    python code/compare_v1_v2.py ../results results data/model_features_v2.csv

Reads the two prediction files (v1 is never changed). Both versions are scored on
the same 2,000 resamples of the 681 test sessions, so the difference v2 - v1 gets a
paired 95% interval. Also reports the AUC within each start reason, where v1 was weak,
with a paired session bootstrap interval for v2 - v1 inside each group.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).parent))
import analysis_lib as L  # noqa: E402

r1 = Path(sys.argv[1] if len(sys.argv) > 1 else "../results")
r2 = Path(sys.argv[2] if len(sys.argv) > 2 else "results")
data = sys.argv[3] if len(sys.argv) > 3 else "data/model_features_v2.csv"

p1 = pd.read_csv(r1 / "predictions_test.csv")
p2 = pd.read_csv(r2 / "predictions_test.csv")
for c in ("session", "skip", "start_local"):
    assert (p1[c].values == p2[c].values).all(), f"v1 and v2 test plays differ in {c}"
d = pd.read_csv(data)
test = d[d.split == "test"].reset_index(drop=True)
assert (test.skip.values == p1.skip.values).all() and (test.session.values == p1.session.values).all()

preds = {}
for m in L.MODELS:
    preds[f"v1_{m}"] = p1[f"p_{m}"].values
    preds[f"v2_{m}"] = p2[f"p_{m}"].values
boot, n_sess = L.session_bootstrap(test, preds, n_boot=2000)

rows = []
for m in L.MODELS:
    for meas in ("auc", "log_loss"):
        x = boot[f"v2_{m}_{meas}"] - boot[f"v1_{m}_{meas}"]
        lo, hi = L.interval(x)
        f = roc_auc_score if meas == "auc" else (lambda y, p: L.metrics(y, p)["log_loss"])
        v1, v2 = f(test.skip, preds[f"v1_{m}"]), f(test.skip, preds[f"v2_{m}"])
        rows.append({"model": m, "measure": meas, "v1": v1, "v2": v2, "v2_minus_v1": v2 - v1,
                     "lo": lo, "hi": hi})
pd.DataFrame(rows).to_csv(r2 / "compare_v1_v2.csv", index=False)

rows = []
rng = np.random.default_rng(L.SEED)
for g, sub in test.groupby("start_reason"):
    idx = sub.index.values
    y = sub.skip.values
    # paired block bootstrap within the group: resample its sessions, same resamples for v1 and v2
    uniq, inv = np.unique(sub.session.values, return_inverse=True)
    rows_of = [np.flatnonzero(inv == k) for k in range(len(uniq))]
    diffs = {m: [] for m in L.MODELS}
    for _ in range(2000):
        b = np.concatenate([rows_of[k] for k in rng.integers(0, len(uniq), len(uniq))])
        if y[b].min() == y[b].max():          # a resample with only one class has no AUC
            continue
        for m in L.MODELS:
            diffs[m].append(roc_auc_score(y[b], preds[f"v2_{m}"][idx][b])
                            - roc_auc_score(y[b], preds[f"v1_{m}"][idx][b]))
    n_valid = len(diffs[L.MODELS[0]])
    assert n_valid >= 1900, f"{g}: only {n_valid} usable resamples"
    row = {"start_reason": g, "plays": len(sub), "sessions": len(uniq), "skip_rate": y.mean(),
           "resamples": n_valid}
    for m in L.MODELS:
        row[f"v1_{m}"] = roc_auc_score(y, preds[f"v1_{m}"][idx])
        row[f"v2_{m}"] = roc_auc_score(y, preds[f"v2_{m}"][idx])
        row[f"diff_{m}_lo"], row[f"diff_{m}_hi"] = L.interval(np.array(diffs[m]))
    rows.append(row)
pd.DataFrame(rows).to_csv(r2 / "compare_within_start_reason.csv", index=False)
print(pd.DataFrame(rows).round(3).to_string(index=False))
print(f"{n_sess} test sessions; wrote compare_v1_v2.csv and compare_within_start_reason.csv")

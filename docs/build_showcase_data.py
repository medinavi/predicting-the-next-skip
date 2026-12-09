"""Build the aggregated numbers behind the GitHub showcase page.

Usage: python build_showcase_data.py "<path to Project 1>" showcase_data.json

Reads only results files (model outputs and summary tables). Everything written
out is aggregated: ROC curves on a fixed grid of false-positive rates and
calibration bins with at least a few hundred plays each. No play-level row,
timestamp, session id, track or artist leaves this script.
"""
import json, sys
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve, roc_auc_score

ROOT = Path(sys.argv[1]); OUT = Path(sys.argv[2])
MODELS = ["logistic", "tree", "bagging", "random_forest", "boosting"]
GRID = np.round(np.linspace(0, 1, 101), 2)


def roc_on_grid(y, p):
    fpr, tpr, _ = roc_curve(y, p)
    return [round(float(v), 4) for v in np.interp(GRID, fpr, tpr)]


def calibration(y, p, bins=10):
    # equal-count bins of predicted probability
    q = pd.qcut(p, bins, labels=False, duplicates="drop")
    d = pd.DataFrame({"y": y, "p": p, "b": q}).groupby("b")
    return [{"pred": round(float(g.p.mean()), 4), "obs": round(float(g.y.mean()), 4), "n": int(len(g))}
            for _, g in d]


def curves(pred_file):
    d = pd.read_csv(pred_file)
    y = d["skip"].to_numpy()
    out = {"n": int(len(d)), "skip_rate": round(float(y.mean()), 4), "roc": {}, "cal": {}, "auc": {}}
    for m in MODELS:
        p = d["p_" + m].to_numpy()
        out["roc"][m] = roc_on_grid(y, p)
        out["cal"][m] = calibration(y, p)
        out["auc"][m] = round(float(roc_auc_score(y, p)), 4)
    return out


data = {"grid": [float(g) for g in GRID],
        "primary": curves(ROOT / "results/predictions_test.csv"),
        "second": curves(ROOT / "second_listener/results/predictions_external.csv")}

r = lambda x, k=6: None if pd.isna(x) else round(float(x), k)
mt = pd.read_csv(ROOT / "results/metrics_test.csv").set_index("model")
me = pd.read_csv(ROOT / "second_listener/results/metrics_external.csv").set_index("model")
data["metrics"] = {
    "primary": {m: {k: r(mt.loc[m, k]) for k in ["val_auc", "auc", "auc_lo", "auc_hi", "log_loss", "accuracy", "mean_pred"]} for m in MODELS},
    "second": {m: {k: r(me.loc[m, k]) for k in ["auc", "auc_lo", "auc_hi", "log_loss", "accuracy", "mean_pred"]} for m in MODELS},
}
sb = pd.read_csv(ROOT / "second_listener/results/start_reason_benchmark.csv").set_index("data")
data["benchmark"] = {"primary": r(sb.loc["primary test", "auc"]), "second": r(sb.loc["second listener", "auc"])}

h = pd.read_csv(ROOT / "results/holm_auc.csv")
data["pairs"] = [{"a": a, "b": b, "diff": r(d), "lo": r(lo), "hi": r(hi), "p": r(p, 3)}
                 for a, b, d, lo, hi, p in h[["model", "minus", "diff", "lo", "hi", "p_holm"]].itertuples(index=False)]

imp = {}
for m in ["random_forest", "bagging", "boosting"]:
    t = pd.read_csv(ROOT / f"results/importance_permutation_{m}.csv")
    imp[m] = [{"f": f, "v": r(v), "sd": r(s)} for f, v, s in t.itertuples(index=False)]
data["importance"] = imp

w = pd.read_csv(ROOT / "project_v2/results/compare_within_start_reason.csv")
data["within"] = [{"reason": row.start_reason, "plays": int(row.plays), "skip": r(row.skip_rate),
                   **{m: r(getattr(row, "v1_" + m)) for m in MODELS},
                   "rf_v2": r(row.v2_random_forest)} for row in w.itertuples()]

ws = pd.read_csv(ROOT / "second_listener/results/within_start_auc.csv")
data["within_second"] = [{"reason": row.start_reason, "plays": int(row.plays), "skip": r(row.skip_rate),
                          **{m: r(getattr(row, "auc_" + m)) for m in MODELS}} for row in ws.itertuples()]

mo = pd.read_csv(ROOT / "results/auc_by_month.csv")
data["months"] = [{"month": row.month, "plays": int(row.plays), "skip": r(row.skip_rate),
                   **{m: r(getattr(row, m)) for m in MODELS}} for row in mo.itertuples()]

lc = pd.read_csv(ROOT / "results/learning_curve.csv")
data["learning"] = [{"months": str(row.months), "plays": int(row.train_plays), "auc": r(row.test_auc),
                     "lo": r(row.auc_lo), "hi": r(row.auc_hi)} for row in lc.itertuples()]

c = pd.read_csv(ROOT / "project_v2/results/compare_v1_v2.csv")
c = c[c.measure == "auc"]
data["extension"] = [{"model": row.model, "v1": r(row.v1), "v2": r(row.v2), "lo": r(row.lo), "hi": r(row.hi)} for row in c.itertuples()]

s = pd.read_csv(ROOT / "project_v2/sensitivity/sensitivity_A.csv")
data["sensitivity_A"] = [{"model": row[1], "A1": r(row[2]), "A5": r(row[3]), "A20": r(row[4]), "none": r(row[6])} for row in s.itertuples()]

OUT.write_text(json.dumps(data, separators=(",", ":")))
print("wrote", OUT, OUT.stat().st_size, "bytes")

"""Project v2: sensitivity of the validation AUC to the smoothing weight A.

    cd project_v2
    python code/sensitivity_A.py

The two v2 features are smoothed skip rates,

    rate = (earlier skips + A * training skip rate) / (earlier plays + A),

with A = 5 fixed in advance. This script recomputes both features with A = 1 (almost
no smoothing), A = 5 (the value used) and A = 20 (strong smoothing), refits the five
models on the training period (2016-2023) with the hyperparameters selected for v2
(results/params_final.json, B = 500 for bagging and the random forest), and reports
their AUC on the VALIDATION period (2024) only. The test period is not touched.
The hyperparameters are not re-tuned for A = 1 and A = 20. Because they were tuned on
this validation period with A = 5, A = 5 has a small built-in advantage here.

Two built-in checks:
  * with A = 5 the recomputed features must equal the columns of
    data/model_features_v2.csv, so the feature code is the same as add_taste_features.py;
  * with A = 5 the validation AUCs must equal results/val_auc.csv of the v2 run.

Nothing that already exists is changed. The results are written to a new folder,
sensitivity/ (sensitivity_A.csv, run_info.json), which holds no names.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.metrics import roc_auc_score

V2 = Path(__file__).resolve().parents[1]                  # project_v2
ROOT = V2.parent                                          # Project 1
sys.path.insert(0, str(ROOT / "code"))
import prepare_data as P                                  # noqa: E402  (v1, unchanged)
sys.path.insert(0, str(V2 / "code"))
import analysis_lib as L                                  # noqa: E402  (v2 library, unchanged)

A_VALUES = (1.0, 5.0, 20.0)
OUT = V2 / "sensitivity"
TOL_FEATURE = 1e-12
TOL_AUC = 1e-9
T0 = time.time()


def say(msg):
    print(f"[{(time.time() - T0) / 60:5.1f} min] {msg}", flush=True)


# ---- the same inputs and the same play order as add_taste_features.py
d = pd.read_csv(ROOT / "data" / "model_features.csv")
raw = pd.read_csv(ROOT / "data" / "music_clean_PRIVATE.csv")
v2 = pd.read_csv(V2 / "data" / "model_features_v2.csv")
assert len(v2) == len(d) and (v2["skip"].values == d["skip"].values).all(), "v2 table is for other plays"

priv = raw[raw["content"] == "music"].copy()
priv["ts"] = pd.to_datetime(priv["ts"], utc=True)
priv = priv.sort_values(["ts", "log_order"], kind="mergesort").reset_index(drop=True)
assert ((priv["reason_end"] == "fwdbtn").values.astype(int) == d["skip"].values).all(), "skip differs"
end = priv["ts"]
prev_end = end.shift()
auto = priv["reason_start"].isin(P.AUTO_STARTS) & prev_end.notna()
start = (end - pd.to_timedelta(priv["ms_played"], unit="ms")).where(~auto, prev_end)
g = (start - prev_end).dt.total_seconds()
assert np.allclose(g.clip(lower=0).values / 60, d["gap_min"].values, rtol=0, atol=1e-9, equal_nan=True), \
    "start time differs from prepare_data.py"
e_all, s_all = end.values, start.values
y = d["skip"].values.astype(float)
prior = float(d.loc[d["split"] == "train", "skip"].mean())
song = priv["artist"] + " - " + priv["track"]


def counts_before_start(key: pd.Series):
    """Earlier plays and earlier skips of the same key that had ENDED by the current start."""
    n_known, s_known = np.zeros(len(key)), np.zeros(len(key))
    for idx in key.groupby(key.values).indices.values():
        k = np.searchsorted(e_all[idx], s_all[idx], side="right")
        k = np.minimum(k, np.arange(len(idx)))
        cs = np.concatenate([[0.0], np.cumsum(y[idx])])
        n_known[idx], s_known[idx] = k, cs[k]
    return n_known, s_known


counts = {"skip_rate_artist": counts_before_start(priv["artist"]), "skip_rate_track": counts_before_start(song)}


def table_for(A: float) -> pd.DataFrame:
    if A == 5.0:
        return v2.copy()          # exactly the inputs of the v2 run (checked equal below)
    t = v2.copy()
    for col, (n, s) in counts.items():
        t[col] = (s + A * prior) / (n + A)
    return t


# ---- check 1: A = 5 gives back the v2 table
for col, (n, s) in counts.items():
    diff = float(np.max(np.abs((s + 5.0 * prior) / (n + 5.0) - v2[col].values)))
    assert diff < TOL_FEATURE, f"{col} with A = 5 differs from model_features_v2.csv by {diff}"
say(f"prior (training skip rate) {prior:.4f}; A = 5 reproduces both v2 columns")

params = json.loads((V2 / "results" / "params_final.json").read_text())
assert params["bagging"]["n_estimators"] == params["random_forest"]["n_estimators"] == 500
saved_val = pd.read_csv(V2 / "results" / "val_auc.csv", index_col=0)["val_auc"]
v1_file = ROOT / "results" / "val_auc.csv"
v1_val = (pd.read_csv(v1_file, index_col=0)["val_auc"] if v1_file.exists()
          else pd.read_csv(ROOT / "results" / "metrics_test.csv", index_col="model")["val_auc"])

rows = []
for A in A_VALUES:
    t = table_for(A)
    train, val = t[t.split == "train"].reset_index(drop=True), t[t.split == "validation"].reset_index(drop=True)
    for name in L.MODELS:
        m = L.fit(name, params[name], train)
        auc = roc_auc_score(val["skip"], L.predict(m, name, val))
        rows.append({"A": A, "model": name, "val_auc": auc})
        say(f"A = {A:g}, {name}: validation AUC {auc:.4f}")
        del m
res = pd.DataFrame(rows)

# ---- check 2: A = 5 gives back the saved v2 validation AUCs
five = res[res.A == 5.0].set_index("model")["val_auc"]
bad = {k: float(abs(five[k] - saved_val[k])) for k in L.MODELS if abs(five[k] - saved_val[k]) > TOL_AUC}
if any(v > 1e-4 for v in bad.values()):
    raise SystemExit(f"STOPPED: with A = 5 the validation AUC differs from results/val_auc.csv by more than "
                     f"1e-4 {bad}; the refit is not the v2 pipeline (check the `aml` environment)")
if bad:
    print(f"WARNING (rounding only): with A = 5 the validation AUC differs from results/val_auc.csv: {bad}")

wide = res.pivot(index="model", columns="A", values="val_auc").loc[L.MODELS]
wide.columns = [f"A={a:g}" for a in wide.columns]
wide["saved v2 (A=5)"] = saved_val.loc[L.MODELS]
wide["v1 (no skip rates)"] = v1_val.loc[L.MODELS]
wide["max change vs A=5"] = wide[["A=1", "A=20"]].sub(wide["A=5"], axis=0).abs().max(axis=1)
OUT.mkdir(exist_ok=True)
wide.to_csv(OUT / "sensitivity_A.csv")
(OUT / "run_info.json").write_text(json.dumps(
    {"A_values": A_VALUES, "prior": prior, "params": params, "a5_matches_saved_val_auc": not bad,
     "a5_differences": bad, "versions": {"sklearn": sklearn.__version__, "pandas": pd.__version__,
                                         "numpy": np.__version__},
     "minutes": round((time.time() - T0) / 60, 1)}, indent=2))
print("\nvalidation AUC (2024) by smoothing weight A, same hyperparameters:")
print(wide.round(4).to_string())
say("done; written to sensitivity/")

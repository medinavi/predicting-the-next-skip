"""VERSION 2: run the whole analysis with the context + taste features.

    cd project_v2
    python code/run_analysis.py data/model_features_v2.csv results

Steps (each prints what it does):
  1. tuning on the validation period (2024) only        -> tuning_*.csv, params.json
  2. out-of-bag curves for bagging and the random forest -> oob_curve_*.csv
     (final B = 500, checked to be past the point where the out-of-bag AUC levels off)
  3. final models fitted on the training period (2016-2023), test predicted once
                                                         -> predictions_test.csv
  4. test metrics and session block bootstrap (2,000)    -> metrics_test.csv, bootstrap.csv
  5. mean decrease in Gini (bagging, random forest) and permutation importance
     on the test period (bagging, random forest, boosting) -> importance_*.csv
  6. AUC by test month                                   -> auc_by_month.csv
  7. learning curve of the model with the best validation AUC -> learning_curve.csv
Tuning is cached in params.json together with a fingerprint of the data, so a
params.json from another data set is refused. Delete it to tune again.
A WARNING is printed when a chosen hyperparameter lies at the edge of its grid.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).parent))
import analysis_lib as L  # noqa: E402

data_path = sys.argv[1] if len(sys.argv) > 1 else "data/model_features_v2.csv"
out = Path(sys.argv[2] if len(sys.argv) > 2 else "results")
out.mkdir(parents=True, exist_ok=True)
T0 = time.time()


def say(msg):
    print(f"[{(time.time() - T0) / 60:5.1f} min] {msg}", flush=True)


d = L.load(data_path)
train, val, test = L.splits(d)
train, val, test = (x.reset_index(drop=True) for x in (train, val, test))
say(f"train {len(train):,} plays, validation {len(val):,}, test {len(test):,}")
assert train.start_local.max() < val.start_local.min() <= val.start_local.max() < test.start_local.min()



def edge(tag, value, grid):
    if value in (min(grid), max(grid)):
        say(f"WARNING: {tag} = {value} is at the edge of its grid {list(grid)}")


fingerprint = {"rows": len(d), "train": len(train), "validation": len(val), "test": len(test),
               "skips": int(d.skip.sum()), "features": L.FEATURES,
               "X_hash": int(pd.util.hash_pandas_object(d[L.FEATURES].round(9), index=False).sum() % 2**62)}

# ------------------------------------------------------------- 1. tuning
pfile = out / "params.json"
LEAF_BAG = (5, 20, 50, 100, 200, 400, 800)
LEAF_RF = (5, 20, 50, 100, 200, 400)
M_RF = (2, 3, 4, 6, 9, 13, 16)
LR_GB = (0.02, 0.05, 0.1, 0.2)
DEPTH_GB = (1, 2, 3, 4, 6)
if pfile.exists():
    params = json.loads(pfile.read_text())
    assert params.pop("_data", None) == fingerprint, "params.json comes from other data: delete it"
    say("tuning loaded from params.json")
else:
    params = {"logistic": {}}
    say("tuning the classification tree (cost-complexity pruning)")
    params["tree"], res = L.tune_tree(train, val)
    res.to_csv(out / "tuning_tree.csv", index=False)

    say("tuning bagging (minimum leaf size), 200 trees")
    params["bagging"], res = L.tune_forest(
        "bagging", train, val, [{"min_samples_leaf": l} for l in LEAF_BAG])
    res.to_csv(out / "tuning_bagging.csv", index=False)

    say("tuning the random forest (m and minimum leaf size), 200 trees")
    params["random_forest"], res = L.tune_forest(
        "random_forest", train, val,
        [{"max_features": m, "min_samples_leaf": l} for m in M_RF for l in LEAF_RF])
    res.to_csv(out / "tuning_random_forest.csv", index=False)

    say("tuning gradient boosting (learning rate, depth, number of trees)")
    params["boosting"], res = L.tune_boosting(train, val, learning_rates=LR_GB, depths=DEPTH_GB)
    res.to_csv(out / "tuning_boosting.csv", index=False)

    # ------------------------------------------------- 2. out-of-bag curves
    for name in ("bagging", "random_forest"):
        say(f"out-of-bag curve for {name}")
        curve = L.oob_curve(name, params[name], train)
        curve.to_csv(out / f"oob_curve_{name}.csv", index=False)
    pfile.write_text(json.dumps({**params, "_data": fingerprint}, indent=2))

# B for bagging and the random forest: B_FINAL trees, checked against the saved
# out-of-bag curves (the out-of-bag AUC must have levelled off well before B_FINAL)
level_off = {}
for name in ("bagging", "random_forest"):
    curve = pd.read_csv(out / f"oob_curve_{name}.csv")
    params[name]["n_estimators"] = L.B_FINAL
    level_off[name] = L.level_off_B(curve)
    say(f"{name}: out-of-bag AUC by B " + ", ".join(f"{int(r.B)}: {r.oob_auc:.4f}" for r in curve.itertuples())
        + f" -> levels off at B = {level_off[name]}, final B = {L.B_FINAL}")
    if level_off[name] >= L.B_FINAL:
        say(f"WARNING: the out-of-bag AUC of {name} has not levelled off by B = {L.B_FINAL}")

tree_grid = pd.read_csv(out / "tuning_tree.csv").ccp_alpha
edge("tree ccp_alpha", params["tree"]["ccp_alpha"], tuple(tree_grid))
edge("bagging min_samples_leaf", params["bagging"]["min_samples_leaf"], LEAF_BAG)
edge("random forest max_features", params["random_forest"]["max_features"], M_RF)
edge("random forest min_samples_leaf", params["random_forest"]["min_samples_leaf"], LEAF_RF)
edge("boosting learning_rate", params["boosting"]["learning_rate"], LR_GB)
edge("boosting max_depth", params["boosting"]["max_depth"], DEPTH_GB)
edge("boosting n_estimators", params["boosting"]["n_estimators"], (10, 1000))

say("selected hyperparameters: " + json.dumps(params))
(out / "params_final.json").write_text(json.dumps(params, indent=2))  # as used by the final models

# ------------------------------------------- 3. final models, predictions
models, val_pred, test_pred = {}, {}, {}
for name in L.MODELS:
    say(f"fitting final {name} on the training period")
    models[name] = L.fit(name, params[name], train)
    val_pred[name] = L.predict(models[name], name, val)
    test_pred[name] = L.predict(models[name], name, test)

val_auc = {k: roc_auc_score(val.skip, v) for k, v in val_pred.items()}
best = max(val_auc, key=val_auc.get)  # chosen on VALIDATION, never on test
pd.Series(val_auc, name="val_auc").to_csv(out / "val_auc.csv")
pd.DataFrame({"session": test.session, "start_local": test.start_local, "skip": test.skip,
              **{f"p_{k}": v for k, v in test_pred.items()}}).to_csv(
    out / "predictions_test.csv", index=False)
say(f"validation AUC: {val_auc}; best on validation: {best}")

# ------------------------------------------- 4. metrics and bootstrap
rows = []
for k, p in test_pred.items():
    rows.append({"model": k, "val_auc": val_auc[k], **L.metrics(test.skip.values, p)})
met = pd.DataFrame(rows)
met["trivial_accuracy"] = float((test.skip == 0).mean())
say("session block bootstrap (2,000 resamples)")
boot, n_sess = L.session_bootstrap(test, test_pred, n_boot=2000)
boot.to_csv(out / "bootstrap.csv", index=False)
for m in ("auc", "log_loss", "accuracy"):
    ci = [L.interval(boot[f"{k}_{m}"]) for k in met.model]
    met[f"{m}_lo"], met[f"{m}_hi"] = [c[0] for c in ci], [c[1] for c in ci]
met.to_csv(out / "metrics_test.csv", index=False)
diffs = []
full = {r.model: r for r in met.itertuples()}
for measure in ("auc", "log_loss", "accuracy"):
    for i, a in enumerate(L.MODELS):
        for b in L.MODELS[i + 1:]:
            x = boot[f"{b}_{measure}"] - boot[f"{a}_{measure}"]
            lo, hi = L.interval(x)
            diffs.append({"measure": measure, "model": b, "minus": a,
                          "diff": getattr(full[b], measure) - getattr(full[a], measure),
                          "lo": lo, "hi": hi, "share_of_resamples_positive": float((x > 0).mean())})
    if measure == "accuracy":
        for k in L.MODELS:   # accuracy minus the always-no-skip rule
            x = boot[f"{k}_accuracy"] - boot["trivial_accuracy"]
            lo, hi = L.interval(x)
            diffs.append({"measure": "accuracy", "model": k, "minus": "always_no_skip",
                          "diff": full[k].accuracy - full[k].trivial_accuracy,
                          "lo": lo, "hi": hi, "share_of_resamples_positive": float((x > 0).mean())})
pd.DataFrame(diffs).to_csv(out / "differences.csv", index=False)
say(f"{n_sess} test sessions resampled")

# ------------------------------------------- 5. importance
for name in ("bagging", "random_forest", "boosting"):
    say(f"importance for {name}")
    if name != "boosting":   # mean decrease in Gini only for bagging and the forest (Section 4.5)
        cols = L.X_for(name, train).columns
        L.gini_importance(models[name], name, cols).rename("mean_decrease_gini").to_csv(
            out / f"importance_gini_{name}.csv")
    base, perm = L.permutation_importance_auc(models[name], name, test, n_repeats=10)
    assert abs(base - roc_auc_score(test.skip, test_pred[name])) < 1e-12
    perm.to_csv(out / f"importance_permutation_{name}.csv")

# ------------------------------------------- 6. AUC by month
L.auc_by_month(test, test_pred).to_csv(out / "auc_by_month.csv", index=False)

# ------------------------------------------- 7. learning curve
say(f"learning curve for {best} (highest validation AUC)")
lc = L.learning_curve(best, params[best], train, test)
assert abs(lc[-1]["test_auc"] - roc_auc_score(test.skip, test_pred[best])) < 1e-12
lc_boot = []
for r in lc:
    b, _ = L.session_bootstrap(test, {"m": r["pred"]}, n_boot=2000, seed=L.SEED)
    lo, hi = L.interval(b["m_auc"])
    lc_boot.append({**{k: v for k, v in r.items() if k != "pred"}, "auc_lo": lo, "auc_hi": hi})
pd.DataFrame(lc_boot).to_csv(out / "learning_curve.csv", index=False)
(out / "run_info.json").write_text(json.dumps(
    {"best_on_validation": best, "test_sessions": int(n_sess), "seed": L.SEED,
     "oob_level_off_B": level_off, "final_B": L.B_FINAL,
     "minutes": round((time.time() - T0) / 60, 1)}, indent=2))
say("done")

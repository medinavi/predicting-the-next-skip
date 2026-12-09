"""External test on the second listener (Section 5.6 of the report).

The five models are refitted on the primary listener's training period (2016-2023)
with the hyperparameters saved by the tuning (results/params.json) and B = 500 for
bagging and the random forest, exactly as run_analysis.py does. Before they are used on the second listener, the script checks that they
reproduce the saved primary test predictions (results/predictions_test.csv). Then
every play of the second listener is predicted once, with no fitting or tuning on
her data, and evaluated with the same measures and the same session block bootstrap.

Nothing in code/ or results/ is changed; everything is written to second_listener/results/.

Usage (from the Project 1 folder, after `conda activate aml`):
    python second_listener/code/score_second_listener.py
    python code/holm.py second_listener/results
"""
from pathlib import Path
import json
import sys
import time

import numpy as np
import pandas as pd
import sklearn
from sklearn.metrics import log_loss, roc_auc_score

HERE = Path(__file__).resolve().parent
SL, ROOT = HERE.parent, HERE.parent.parent
sys.path.insert(0, str(ROOT / "code"))
import analysis_lib as L   # noqa: E402  (same models, encoding, metrics and bootstrap)

EXTERNAL = SL / "data" / "model_features_second_listener.csv"
OUT = SL / "results"
TOL = 1e-9        # largest allowed difference from the saved primary test predictions
N_BOOT = 2000
# Table 8 of the report draft (rounded), printed next to the new values for comparison only
DRAFT = {"logistic": (0.869, 0.414, 86.6), "tree": (0.876, 0.425, 83.7), "bagging": (0.874, 0.421, 85.7),
         "random_forest": (0.874, 0.418, 86.5), "boosting": (0.872, 0.429, 84.3)}
T0 = time.time()


def say(msg):
    print(f"[{(time.time() - T0) / 60:5.1f} min] {msg}", flush=True)


def load_external(path: Path) -> pd.DataFrame:
    """Like analysis_lib.load, but for a table that is all test plays."""
    e = pd.read_csv(path)
    e["start_local"] = pd.to_datetime(e["start_local"])
    unknown = {c: set(e[c].unique()) - set(L.LEVELS[c]) for c in L.LEVELS}
    assert not any(unknown.values()), f"unexpected category levels: {unknown}"
    assert (e["split"] == "test").all(), "the external table must be all test plays"
    assert e[L.FEATURES].drop(columns="gap_min").notna().all().all(), "missing feature values"
    return e


def main():
    OUT.mkdir(exist_ok=True)

    # ---- the primary listener, exactly as in run_analysis.py
    d = L.load(ROOT / "data" / "model_features.csv")
    train, val, test = (x.reset_index(drop=True) for x in L.splits(d))
    # hyperparameters exactly as run_analysis.py uses them: params.json from the tuning
    # (refused if it comes from other data), then B = 500 for bagging and the random forest
    params = json.loads((ROOT / "results" / "params.json").read_text())
    fingerprint = {"rows": len(d), "train": len(train), "validation": len(val), "test": len(test),
                   "skips": int(d.skip.sum())}
    assert params.pop("_data", None) == fingerprint, "results/params.json comes from other data"
    for name in ("bagging", "random_forest"):
        params[name]["n_estimators"] = L.B_FINAL
    say(f"primary: train {len(train):,}, test {len(test):,}; params {json.dumps(params)}")

    saved = pd.read_csv(ROOT / "results" / "predictions_test.csv")
    assert len(saved) == len(test) and (saved["skip"].values == test["skip"].values).all() \
        and (saved["session"].values == test["session"].values).all(), "saved predictions are for other rows"

    e = load_external(EXTERNAL)
    say(f"second listener: {len(e):,} plays, {e.session.nunique():,} sessions, skip rate {e.skip.mean():.3f}")

    models, reproduce, pred = {}, {}, {}
    for name in L.MODELS:
        say(f"fitting {name} on the primary training period")
        models[name] = L.fit(name, params[name], train)
        diff = float(np.max(np.abs(L.predict(models[name], name, test) - saved[f"p_{name}"].values)))
        reproduce[name] = diff
        say(f"  largest difference from the saved primary test predictions: {diff:.2e}")
        pred[name] = L.predict(models[name], name, e)
    bad = {k: v for k, v in reproduce.items() if v > TOL}
    if bad:
        raise SystemExit(f"STOPPED: the refitted models do not reproduce results/predictions_test.csv {bad}. "
                         "Check that the `aml` environment is active (same scikit-learn as the primary run).")

    pd.DataFrame({"session": e.session, "start_local": e.start_local, "start_reason": e.start_reason,
                  "skip": e.skip, **{f"p_{k}": v for k, v in pred.items()}}).to_csv(
        OUT / "predictions_external.csv", index=False)

    # ---- measures and session block bootstrap (same functions as the primary test)
    y = e["skip"].values
    met = pd.DataFrame([{"model": k, **L.metrics(y, p)} for k, p in pred.items()])
    met["trivial_accuracy"] = float((y == 0).mean())
    say(f"session block bootstrap ({N_BOOT:,} resamples)")
    boot, n_sess = L.session_bootstrap(e, pred, n_boot=N_BOOT)
    boot.to_csv(OUT / "bootstrap.csv", index=False)
    for m in ("auc", "log_loss", "accuracy"):
        ci = [L.interval(boot[f"{k}_{m}"]) for k in met.model]
        met[f"{m}_lo"], met[f"{m}_hi"] = [c[0] for c in ci], [c[1] for c in ci]
    met.to_csv(OUT / "metrics_external.csv", index=False)

    # paired differences, written in the same format as results/differences.csv so that
    # code/holm.py can be run on this folder unchanged
    full = {r.model: r for r in met.itertuples()}
    diffs = []
    for measure in ("auc", "log_loss", "accuracy"):
        for i, a in enumerate(L.MODELS):
            for b in L.MODELS[i + 1:]:
                x = boot[f"{b}_{measure}"] - boot[f"{a}_{measure}"]
                lo, hi = L.interval(x)
                diffs.append({"measure": measure, "model": b, "minus": a,
                              "diff": getattr(full[b], measure) - getattr(full[a], measure),
                              "lo": lo, "hi": hi, "share_of_resamples_positive": float((x > 0).mean())})
        if measure == "accuracy":
            for k in L.MODELS:   # accuracy minus the always-no-skip rule, as in run_analysis.py
                x = boot[f"{k}_accuracy"] - boot["trivial_accuracy"]
                lo, hi = L.interval(x)
                diffs.append({"measure": "accuracy", "model": k, "minus": "always_no_skip",
                              "diff": full[k].accuracy - full[k].trivial_accuracy,
                              "lo": lo, "hi": hi, "share_of_resamples_positive": float((x > 0).mean())})
    pd.DataFrame(diffs).to_csv(OUT / "differences.csv", index=False)

    # ---- start reason alone: the primary training skip rate of each start-reason group
    rate = train.groupby("start_reason")["skip"].mean()
    rows = []
    for label, frame in (("primary test", test), ("second listener", e)):
        s = frame["start_reason"].map(rate).values
        rows.append({"data": label, "auc": roc_auc_score(frame.skip, s),
                     "log_loss": log_loss(frame.skip, s, labels=[0, 1]), "mean_pred": float(s.mean()),
                     "skip_rate": float(frame.skip.mean())})
    bench = pd.DataFrame(rows)
    bench.to_csv(OUT / "start_reason_benchmark.csv", index=False)

    # ---- AUC within each start-reason group
    rows = []
    for g, idx in e.groupby("start_reason").groups.items():
        yy = y[idx]
        row = {"start_reason": g, "plays": len(idx), "skips": int(yy.sum()), "skip_rate": float(yy.mean())}
        for k, p in pred.items():
            row[f"auc_{k}"] = roc_auc_score(yy, p[idx]) if 0 < yy.sum() < len(yy) else np.nan
        rows.append(row)
    within = pd.DataFrame(rows).sort_values("plays", ascending=False)
    within.to_csv(OUT / "within_start_auc.csv", index=False)

    (OUT / "run_info.json").write_text(json.dumps(
        {"external_plays": int(len(e)), "external_sessions": int(n_sess), "n_boot": N_BOOT, "seed": L.SEED,
         "params": params, "max_diff_from_saved_primary_predictions": reproduce,
         "versions": {"sklearn": sklearn.__version__, "numpy": np.__version__, "pandas": pd.__version__,
                      "python": sys.version.split()[0]},
         "minutes": round((time.time() - T0) / 60, 1)}, indent=2))

    # ---- summary next to the draft's Table 8
    print("\nmodel             AUC [95% CI]           log loss  accuracy   | draft Table 8")
    for r in met.itertuples():
        a, ll, acc = DRAFT[r.model]
        print(f"{r.model:16s}  {r.auc:.3f} [{r.auc_lo:.3f}, {r.auc_hi:.3f}]  {r.log_loss:.3f}     "
              f"{100 * r.accuracy:5.1f}%    | {a:.3f}  {ll:.3f}  {acc:.1f}%")
    print(f"always no skip: accuracy {100 * met.trivial_accuracy.iloc[0]:.1f}% (draft 62.8%)")
    print(f"mean predicted {100 * met.mean_pred.min():.1f}-{100 * met.mean_pred.max():.1f}% "
          f"vs observed {100 * y.mean():.1f}% (draft 32.9-33.5% vs 37.2%)")
    print("\nstart reason alone (draft: primary test AUC 0.770; second listener AUC 0.875, log loss 0.400):")
    print(bench.round(4).to_string(index=False))
    print("\nAUC within start-reason groups (draft: 0.46-0.51 after a skip and after a completed track):")
    print(within.round(3).to_string(index=False))
    t = next(x for x in diffs if x["measure"] == "auc" and {x["model"], x["minus"]} == {"tree", "random_forest"})
    sign = 1 if t["model"] == "tree" else -1
    lo, hi = sorted((sign * t["lo"], sign * t["hi"]))
    print(f"\ntree - random forest AUC: {sign * t['diff']:+.4f} [{lo:+.4f}, {hi:+.4f}] (draft +0.002 [-0.002, 0.005])")
    print(f"{n_sess:,} sessions resampled; next: python code/holm.py second_listener/results")
    say("done")


if __name__ == "__main__":
    main()

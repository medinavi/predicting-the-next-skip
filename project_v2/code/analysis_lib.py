"""Models and evaluation for AML Project 1, VERSION 2 (context + taste features).

Identical to the v1 library except that FEATURES has two extra columns,
skip_rate_artist and skip_rate_track (made by add_taste_features.py), and the two
are also shuffled together as one "taste" unit in the permutation importance.


Every function here follows Section 4 of the report:
  4.1/4.2  the five models (logistic regression, classification tree, bagging,
           random forest, gradient boosting)
  4.3      hyperparameters chosen by AUC on the validation period (2024) only;
           the number of trees in bagging and the random forest set with the
           out-of-bag error; the test period is predicted once at the end
  4.4      AUC, log loss, accuracy at 0.5, block bootstrap over sessions
  4.5      mean decrease in Gini, permutation importance, AUC by month,
           learning curve over months of training history

Input: data/model_features_v2.csv, the name-free v1 table plus the two skip-rate
columns made by add_taste_features.py.
Only the columns in FEATURES are used as predictors.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, log_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

SEED = 42

FEATURES = ["hour", "weekday", "shuffle", "offline", "device", "start_reason",
            "first_play_track", "prior_plays_track", "prior_plays_artist",
            "session_position", "gap_min",
            "skip_rate_artist", "skip_rate_track"]   # v2: earlier skips of the artist / track
NUMERIC = [f for f in FEATURES if f not in ("device", "start_reason")]
LOG_FEATURES = ["prior_plays_track", "prior_plays_artist", "session_position", "gap_min"]
# Features shuffled together in the permutation importance: the two track features
# because one is a function of the other (first_play_track == (prior_plays_track == 0)),
# and the two skip rates because they are correlated (both start at the same prior).
PERMUTATION_GROUPS = {"track history (first play, earlier plays)": ["first_play_track", "prior_plays_track"],
                      "taste (earlier skips of artist and track)": ["skip_rate_artist", "skip_rate_track"]}
# Fixed category levels, so every split (and the second listener) gets the same columns.
# The first level of each is the reference level dropped for the logistic regression.
LEVELS = {
    "device": ["phone", "computer", "smart speaker", "unknown"],
    "start_reason": ["trackdone", "fwdbtn", "clickrow", "backbtn", "other"],
}
MODELS = ["logistic", "tree", "bagging", "random_forest", "boosting"]
LABELS = {"logistic": "Logistic regression", "tree": "Classification tree",
          "bagging": "Bagging", "random_forest": "Random forest",
          "boosting": "Gradient boosting"}

# ---------------------------------------------------------------- data ----

def load(path: str) -> pd.DataFrame:
    d = pd.read_csv(path)
    d["start_local"] = pd.to_datetime(d["start_local"], format="%Y-%m-%d %H:%M:%S.%f")
    unknown = {c: set(d[c].unique()) - set(LEVELS[c]) for c in LEVELS}
    assert not any(unknown.values()), f"unexpected category levels: {unknown}"
    assert set(d["split"]) == {"train", "validation", "test"}
    return d


def encode(d: pd.DataFrame, drop_reference: bool = False) -> pd.DataFrame:
    """Predictor matrix from FEATURES only.

    The two play counts, the session position and the gap are strongly skewed and
    the counts keep growing over time, so they enter as log(1 + x). This does not
    change the tree-based models (their splits depend only on the order of the
    values) but stops the logistic regression from extrapolating linearly far
    beyond the training range. gap_min is missing only for the very first play of
    the history, which is treated as the start of a session (a gap of one day).
    device and start_reason become indicator columns with fixed levels: 18
    predictors in total (20 in v2), or 16 (18 in v2) when the reference levels
    are dropped for the logistic regression.
    """
    X = d[NUMERIC].astype(float).copy()
    X["gap_min"] = X["gap_min"].fillna(1440.0)
    for c in LOG_FEATURES:
        X[c] = np.log1p(X[c])
    for col, levels in LEVELS.items():
        use = levels[1:] if drop_reference else levels
        for lev in use:
            X[f"{col}={lev}"] = (d[col] == lev).astype(float)
    return X


def feature_of(column: str) -> str:
    """Original feature behind an encoded column (device=phone -> device)."""
    return column.split("=")[0]


def splits(d: pd.DataFrame):
    return (d[d.split == "train"], d[d.split == "validation"], d[d.split == "test"])

# -------------------------------------------------------------- models ----

def make_model(name: str, params: dict):
    if name == "logistic":
        # No penalty: maximum likelihood (C = inf). Scaling only helps the solver
        # converge; it does not change the fitted probabilities.
        return make_pipeline(StandardScaler(),
                             LogisticRegression(C=np.inf, max_iter=10000, tol=1e-8))
    if name == "tree":
        return DecisionTreeClassifier(ccp_alpha=params["ccp_alpha"], random_state=SEED)
    if name in ("bagging", "random_forest"):
        m = None if name == "bagging" else params["max_features"]  # bagging: m = p
        return RandomForestClassifier(n_estimators=params["n_estimators"], max_features=m,
                                      min_samples_leaf=params["min_samples_leaf"],
                                      bootstrap=True, oob_score=params.get("oob", False),
                                      n_jobs=-1, random_state=SEED)
    if name == "boosting":
        return GradientBoostingClassifier(loss="log_loss", n_estimators=params["n_estimators"],
                                          learning_rate=params["learning_rate"],
                                          max_depth=params["max_depth"], subsample=1.0,
                                          random_state=SEED)
    raise ValueError(name)


def X_for(name: str, d: pd.DataFrame) -> pd.DataFrame:
    return encode(d, drop_reference=(name == "logistic"))


def fit(name: str, params: dict, train: pd.DataFrame):
    model = make_model(name, params)
    model.fit(X_for(name, train), train["skip"].values)
    return model


def predict(model, name: str, d: pd.DataFrame) -> np.ndarray:
    return model.predict_proba(X_for(name, d))[:, 1]

# -------------------------------------------------------------- tuning ----
# Every tuning function sees ONLY the training and validation periods.

def tune_tree(train, val, n_alphas: int = 40):
    Xtr, ytr = encode(train), train["skip"].values
    path = DecisionTreeClassifier(random_state=SEED).cost_complexity_pruning_path(Xtr, ytr)
    alphas = path.ccp_alphas[:-1]          # the last alpha prunes the tree to its root
    alphas = alphas[alphas > 0]
    # candidates spread evenly on a log scale over the whole pruning path
    grid = np.geomspace(alphas.min(), alphas.max(), n_alphas)
    rows = []
    for a in grid:
        a = float(a)
        m = fit("tree", {"ccp_alpha": a}, train)
        rows.append({"ccp_alpha": a, "leaves": m.get_n_leaves(),
                     "val_auc": roc_auc_score(val["skip"], predict(m, "tree", val))})
    res = pd.DataFrame(rows)
    best = res.loc[res.val_auc.idxmax()]
    return {"ccp_alpha": float(best.ccp_alpha)}, res


def tune_forest(name, train, val, grid, n_estimators_tune: int = 200):
    rows = []
    for params in grid:
        p = dict(params, n_estimators=n_estimators_tune)
        m = fit(name, p, train)
        rows.append(dict(params, val_auc=roc_auc_score(val["skip"], predict(m, name, val))))
        del m
    res = pd.DataFrame(rows)
    best = res.loc[res.val_auc.idxmax()].to_dict()
    best.pop("val_auc")
    best = {k: (int(v) if isinstance(v, float) and float(v).is_integer() else v)
            for k, v in best.items()}
    return best, res


def oob_curve(name, params, train, B_grid=(25, 50, 100, 150, 200, 300, 400, 500)):
    """Out-of-bag error (misclassification at 0.5) and OOB AUC as trees are added."""
    model = make_model(name, dict(params, n_estimators=B_grid[0], oob=True))
    model.set_params(warm_start=True)
    Xtr, ytr = X_for(name, train), train["skip"].values
    rows = []
    for B in B_grid:
        model.set_params(n_estimators=B)
        model.fit(Xtr, ytr)
        p = model.oob_decision_function_[:, 1]
        ok = model.oob_decision_function_.sum(axis=1) > 0   # plays left out by at least one tree
        rows.append({"B": B, "oob_error": 1 - model.oob_score_,
                     "oob_auc": roc_auc_score(ytr[ok], p[ok])})
    return pd.DataFrame(rows)


B_FINAL = 500


def level_off_B(curve: pd.DataFrame, tol: float = 0.001) -> int:
    """Smallest B whose out-of-bag AUC is within tol of the highest on the grid.

    Used to show where the out-of-bag AUC levels off. The final models use
    B_FINAL trees, well past that point: adding trees does not overfit (Section
    4.2.1), so B only has to be large enough (James et al., 2023, p. 345).
    """
    return int(curve.loc[curve.oob_auc >= curve.oob_auc.max() - tol, "B"].min())


def tune_boosting(train, val, learning_rates=(0.02, 0.05, 0.1), depths=(1, 2, 3, 4),
                  B_max: int = 1000, every: int = 10):
    Xtr, ytr = encode(train), train["skip"].values
    Xva, yva = encode(val), val["skip"].values
    rows = []
    for lr in learning_rates:
        for d in depths:
            m = make_model("boosting", {"n_estimators": B_max, "learning_rate": lr, "max_depth": d})
            m.fit(Xtr, ytr)
            for b, proba in enumerate(m.staged_predict_proba(Xva), start=1):
                if b % every == 0:
                    rows.append({"learning_rate": lr, "max_depth": d, "n_estimators": b,
                                 "val_auc": roc_auc_score(yva, proba[:, 1])})
            del m
    res = pd.DataFrame(rows)
    best = res.loc[res.val_auc.idxmax()]
    return ({"learning_rate": float(best.learning_rate), "max_depth": int(best.max_depth),
             "n_estimators": int(best.n_estimators)}, res)

# ---------------------------------------------------------- evaluation ----

def metrics(y, p) -> dict:
    p = np.clip(p, 1e-15, 1 - 1e-15)
    return {"auc": roc_auc_score(y, p), "log_loss": log_loss(y, p),
            "accuracy": accuracy_score(y, p >= 0.5), "mean_pred": float(np.mean(p)),
            "skip_rate": float(np.mean(y))}


def session_bootstrap(test: pd.DataFrame, preds: dict, n_boot: int = 2000, seed: int = SEED):
    """Block bootstrap: resample whole test sessions with replacement.

    Returns one row per resample with AUC, log loss and accuracy for every model,
    all computed on the same resampled plays so that differences between models
    are paired. The models are not refitted.
    """
    rng = np.random.default_rng(seed)
    sess = test["session"].values
    uniq, inv = np.unique(sess, return_inverse=True)
    rows_of = [np.flatnonzero(inv == k) for k in range(len(uniq))]
    y = test["skip"].values
    P = {k: np.clip(v, 1e-15, 1 - 1e-15) for k, v in preds.items()}
    out = []
    for _ in range(n_boot):
        pick = rng.integers(0, len(uniq), len(uniq))
        idx = np.concatenate([rows_of[k] for k in pick])
        yb = y[idx]
        row = {}
        for k, p in P.items():
            pb = p[idx]
            row[f"{k}_auc"] = roc_auc_score(yb, pb)
            row[f"{k}_log_loss"] = log_loss(yb, pb, labels=[0, 1])
            row[f"{k}_accuracy"] = float(np.mean((pb >= 0.5) == yb))
        row["trivial_accuracy"] = float(np.mean(yb == 0))
        out.append(row)
    return pd.DataFrame(out), len(uniq)


def interval(x, level=0.95):
    a = (1 - level) / 2
    return float(np.quantile(x, a)), float(np.quantile(x, 1 - a))


def gini_importance(model, name: str, columns) -> pd.Series:
    """Mean decrease in impurity, summed over the indicator columns of a feature."""
    imp = pd.Series(model.feature_importances_, index=columns)
    return imp.groupby([feature_of(c) for c in columns]).sum().sort_values(ascending=False)


def permutation_importance_auc(model, name, test, n_repeats: int = 10, seed: int = SEED):
    """Drop in test AUC when one ORIGINAL feature is shuffled across the test plays.

    Shuffling the raw feature shuffles all of its indicator columns together. The
    linked track-history features are also shuffled together as one extra unit.
    """
    rng = np.random.default_rng(seed)
    y = test["skip"].values
    base = roc_auc_score(y, predict(model, name, test))
    rows = []
    units = {**{f: [f] for f in FEATURES}, **PERMUTATION_GROUPS}
    for label, cols in units.items():
        for r in range(n_repeats):
            t = test.copy()
            idx = rng.permutation(len(t))          # same shuffle for every column of the unit
            for c in cols:
                t[c] = t[c].values[idx]
            rows.append({"feature": label, "repeat": r,
                         "auc_drop": base - roc_auc_score(y, predict(model, name, t))})
    res = pd.DataFrame(rows)
    return base, res.groupby("feature").auc_drop.agg(["mean", "std"]).sort_values("mean", ascending=False)


def auc_by_month(test: pd.DataFrame, preds: dict) -> pd.DataFrame:
    """Test AUC of every model, month by month (preds aligned with the rows of test)."""
    month = test["start_local"].dt.to_period("M").values
    y = test["skip"].values
    rows = []
    for mth in sorted(set(month)):
        pos = np.flatnonzero(month == mth)
        row = {"month": str(mth), "plays": len(pos), "skip_rate": float(y[pos].mean())}
        for k, p in preds.items():
            row[k] = roc_auc_score(y[pos], p[pos])
        rows.append(row)
    return pd.DataFrame(rows)


def learning_curve(name, params, train, test, months=(3, 6, 12, 24, 48)):
    """Refit the model on only the last k months of the training period."""
    end = pd.Timestamp("2024-01-01")
    rows = []
    for k in list(months) + [None]:
        sub = train if k is None else train[train["start_local"] >= end - pd.DateOffset(months=k)]
        m = fit(name, params, sub)
        p = predict(m, name, test)
        rows.append({"months": "all" if k is None else k, "train_plays": len(sub),
                     "train_skip_rate": sub["skip"].mean(),
                     "test_auc": roc_auc_score(test["skip"], p), "pred": p})
        del m
    return rows

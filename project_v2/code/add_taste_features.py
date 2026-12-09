"""Project v2: add two features from the listener's earlier skips, without names.

    cd project_v2
    python code/add_taste_features.py ../data/model_features.csv ../data/music_clean_PRIVATE.csv data/model_features_v2.csv

Reads (never changes) the v1 model table and the private cleaned table, and writes a
new table with two extra columns:

  skip_rate_artist  smoothed share of skips among earlier plays of this artist
  skip_rate_track   smoothed share of skips among earlier plays of this track

Only plays that had already ENDED when the current track STARTED are counted, so their
outcome was known at that moment. The start time is the one prepare_data.py uses
(end time minus playing time, or the end of the previous play for a track that started
automatically). A play of the same track or artist that was still running when the
current one started is left out, and so is the current play itself. Artists and tracks
with few such plays are pulled towards the skip rate of the training period with the
weight of A = 5 pseudo-plays:

    rate = (earlier skips + A * training skip rate) / (earlier plays + A)

so a play with no finished earlier play gets exactly the training skip rate. A and the
prior are fixed in advance, not tuned. The features keep updating through validation and
test with the outcomes of earlier plays, while the model parameters stay frozen. The
output contains no track or artist names.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "code"))   # v1 code folder
import prepare_data as P                                                  # noqa: E402

A = 5.0

v1_path = sys.argv[1] if len(sys.argv) > 1 else "../data/model_features.csv"
priv_path = sys.argv[2] if len(sys.argv) > 2 else "../data/music_clean_PRIVATE.csv"
out_path = Path(sys.argv[3] if len(sys.argv) > 3 else "data/model_features_v2.csv")

d = pd.read_csv(v1_path)
raw = pd.read_csv(priv_path)

# --- the two tables must describe the same plays in the same order:
# rebuilding the v1 table from the private table must give the v1 table back
rebuilt = P.build_features(raw)
cols = ["split", "session", "skip"] + P.FEATURES
pd.testing.assert_frame_equal(rebuilt[cols].reset_index(drop=True), d[cols].reset_index(drop=True),
                              check_exact=False, check_dtype=False)

# the same order as prepare_data.py: end time (UTC), ties broken by Spotify's original order
priv = raw[raw["content"] == "music"].copy()          # the same plays as build_features
priv["ts"] = pd.to_datetime(priv["ts"], utc=True)
priv = priv.sort_values(["ts", "log_order"], kind="mergesort").reset_index(drop=True)
assert ((priv["reason_end"] == "fwdbtn").values.astype(int) == d["skip"].values).all(), "skip differs"

# start time exactly as in prepare_data.py
end = priv["ts"]
prev_end = end.shift()
auto = priv["reason_start"].isin(P.AUTO_STARTS) & prev_end.notna()
start = (end - pd.to_timedelta(priv["ms_played"], unit="ms")).where(~auto, prev_end)
# the start time must agree with the columns prepare_data.py itself produced
g = (start - prev_end).dt.total_seconds()
assert ((g < 0).values == d["overlap"].values.astype(bool)).all(), "start time differs from prepare_data.py"
assert np.allclose(g.clip(lower=0).values / 60, d["gap_min"].values, rtol=0, atol=1e-9, equal_nan=True), \
    "start time differs from prepare_data.py"
e_all, s_all = end.values, start.values

y = d["skip"].values.astype(float)
prior = float(d.loc[d["split"] == "train", "skip"].mean())   # training period only
song = priv["artist"] + " - " + priv["track"]                 # the song key of prepare_data.py


def earlier_rate(key: pd.Series) -> np.ndarray:
    n_known = np.zeros(len(key))
    s_known = np.zeros(len(key))
    for idx in key.groupby(key.values).indices.values():      # positions in end-time order
        k = np.searchsorted(e_all[idx], s_all[idx], side="right")   # plays ended by the start
        k = np.minimum(k, np.arange(len(idx)))                     # never itself or later plays
        cs = np.concatenate([[0.0], np.cumsum(y[idx])])
        n_known[idx], s_known[idx] = k, cs[k]
    return (s_known + A * prior) / (n_known + A)


d["skip_rate_artist"] = earlier_rate(priv["artist"])
d["skip_rate_track"] = earlier_rate(song)

# --- independent check on a sample: an explicit loop over all earlier plays,
# keeping those that had ended by the time the current play started
rng = np.random.default_rng(0)
for i in rng.choice(len(d), 300, replace=False):
    known = e_all[:i] <= s_all[i]
    same_track = (song.values[:i] == song.values[i]) & known
    same_artist = (priv["artist"].values[:i] == priv["artist"].values[i]) & known
    for mask, col in ((same_track, "skip_rate_track"), (same_artist, "skip_rate_artist")):
        expect = (y[:i][mask].sum() + A * prior) / (mask.sum() + A)
        assert abs(expect - d[col].iloc[i]) < 1e-12, (i, col)
first = d["prior_plays_track"] == 0
assert np.allclose(d.loc[first, "skip_rate_track"], prior)
assert not {"artist", "track", "song", "album"} & set(d.columns), "names must not be written"

out_path.parent.mkdir(parents=True, exist_ok=True)
d.to_csv(out_path, index=False)
print(f"training skip rate used as prior: {prior:.4f}, A = {A}")
print(d.groupby("split")[["skip_rate_artist", "skip_rate_track"]].mean().round(3))
print(f"wrote {out_path} ({len(d):,} plays, {d.shape[1]} columns, no names)")

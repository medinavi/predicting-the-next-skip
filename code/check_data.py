"""Automatic checks for the modeling table. Run after prepare_data.py.

Every check recomputes a rule in a different way from prepare_data.py and stops with an
error if the two disagree, so a later change to the code cannot silently break the data.

Usage:
    python check_data.py <music_clean.csv> <model_features.csv>
"""
import sys

import numpy as np
import pandas as pd

LEAKY = {"ms_played", "seconds_played", "reason_end", "skipped", "end_utc", "ts"}
FEATURES = ["hour", "weekday", "shuffle", "offline", "device", "start_reason",
            "first_play_track", "prior_plays_track", "prior_plays_artist",
            "session_position", "gap_min"]
EXPECTED = {"rows": 112_073, "skips": 28_036, "sessions": 4_947,
            "train": 87_752, "validation": 8_421, "test": 15_900}


def check(condition, message):
    if not condition:
        raise AssertionError("FAILED: " + message)
    print("ok   ", message)


def main(clean_path, features_path):
    c = pd.read_csv(clean_path)
    f = pd.read_csv(features_path)

    # --- the cleaned history ----------------------------------------------------
    fields = [col for col in c.columns if col != "log_order"]
    check(not c.duplicated(subset=fields).any(), "no exact duplicate plays in the cleaned history")

    # rebuild the play order independently: end time, ties by Spotify's logging order
    c["end"] = pd.to_datetime(c["ts"], utc=True)
    c = c.sort_values(["end", "log_order"], kind="mergesort").reset_index(drop=True)
    prev_end = c["end"].shift()

    # start time written out step by step (the pipeline uses vectorized code)
    start = []
    for i in range(len(c)):
        s = c.at[i, "end"] - pd.Timedelta(milliseconds=int(c.at[i, "ms_played"]))
        if i > 0 and c.at[i, "reason_start"] in ("trackdone", "fwdbtn"):
            s = prev_end.iat[i]               # an automatic start begins when the previous play ends
        start.append(s)
    c["start"] = pd.Series(start, index=c.index)

    # --- size and target ------------------------------------------------------
    check(len(f) == len(c), f"one row per music play ({len(f):,})")
    check((f["skip"].values == (c["reason_end"] == "fwdbtn").astype(int).values).all(),
          "skip is exactly reason_end == 'fwdbtn', row by row")
    check(not (set(f.columns) & LEAKY), "no outcome column (time played, reason_end, skipped) is in the table")
    check(set(FEATURES) <= set(f.columns), "all model features are present")
    check("country_group" not in f.columns and "country" not in f.columns, "country is not in the model table")

    # --- time features come from the corrected start time ------------------------
    br = (c["country"] == "BR").values
    br_hour = c.loc[br, "start"].dt.tz_convert("America/Sao_Paulo").dt.hour.values
    check((f.loc[br, "hour"].values == br_hour).all(),
          "hour = local hour of the corrected START (checked on all Brazilian plays)")
    check(f["hour"].between(0, 23).all() and f["weekday"].between(0, 6).all(), "hour in 0-23 and weekday in 0-6")

    # --- previous play and running counts use only the past ---------------------
    check("prev_skip" not in f.columns, "the previous play's skip is not in the table (it repeats the start reason)")

    song = (c["artist"] + " - " + c["track"]).values
    seen, prior = {}, np.empty(len(song), dtype=int)
    for i, s in enumerate(song):            # slow but obvious: count before adding the current play
        prior[i] = seen.get(s, 0)
        seen[s] = prior[i] + 1
    check((f["prior_plays_track"].values == prior).all(), "earlier plays of the song count only earlier rows")
    check((f["first_play_track"].values == (prior == 0)).all(), "first play = no earlier play of the song")

    artist = c["artist"].values
    seen, prior_a = {}, np.empty(len(artist), dtype=int)
    for i, a in enumerate(artist):
        prior_a[i] = seen.get(a, 0)
        seen[a] = prior_a[i] + 1
    check((f["prior_plays_artist"].values == prior_a).all(), "earlier plays of the artist count only earlier rows")

    # --- gaps and sessions ---------------------------------------------------------
    gap = (c["start"] - prev_end).dt.total_seconds().clip(lower=0) / 60
    check(f["gap_min"].isna().sum() == 1 and np.isnan(f["gap_min"].iloc[0]), "only the very first play has no gap")
    check((f["gap_min"].dropna() >= 0).all() and np.isfinite(f["gap_min"].dropna()).all(), "gaps are finite and not negative")
    check(np.allclose(f["gap_min"].values[1:], gap.values[1:]), "gap = corrected start minus previous end")
    auto = c["reason_start"].isin(["trackdone", "fwdbtn"]).values
    check((f["gap_min"].values[1:][auto[1:]] == 0).all(), "a track that started automatically has no gap")
    new_session = f["session"].diff().fillna(1).values == 1
    check((new_session[1:] == (gap.values[1:] > 1)).all(), "a new session starts exactly when the gap is over 60 s")
    pos, cont = f["session_position"].values, ~new_session[1:]
    check((pos[new_session] == 1).all() and (pos[1:][cont] == pos[:-1][cont] + 1).all(),
          "positions start at 1 and rise by 1 inside a session")

    # --- time split -------------------------------------------------------------------
    years = f.groupby("split")["year"].agg(["min", "max"])
    check(years.loc["train", "max"] < years.loc["validation", "min"] <= years.loc["validation", "max"]
          < years.loc["test", "min"], "train, validation and test years do not overlap and are in time order")
    check(set(f["split"]) == {"train", "validation", "test"}, "every row belongs to one of the three sets")

    # --- the numbers quoted in the Data section -----------------------------------
    found = {"rows": len(f), "skips": int(f["skip"].sum()), "sessions": f["session"].nunique(),
             **f["split"].value_counts().to_dict()}
    for k, v in EXPECTED.items():
        check(found[k] == v, f"{k} = {v:,} as in the text")

    print("\nall checks passed")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])

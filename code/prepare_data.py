"""Step 2 of the pipeline: cleaned music plays -> modeling table for AML Project 1.

Every feature uses only information available when a track starts.

Time:
* Spotify's `ts` is the moment a play ENDED, and the plays are ordered by it (ties are
  broken by the order in which Spotify logged them, never by how long a play lasted).
* `ms_played` counts playing time only, not pauses, so `ts - ms_played` is too late for a
  play that was paused. A track that started automatically (after the previous one ended,
  or after the next button) began when the previous play ended, so its start is always set
  to that moment. All time features are built from this start time.
"""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

TZ = {
    "BR": "America/Sao_Paulo", "SE": "Europe/Stockholm", "GB": "Europe/London",
    "CL": "America/Santiago", "ES": "Europe/Madrid", "PT": "Europe/Lisbon",
    "IT": "Europe/Rome", "NL": "Europe/Amsterdam", "BE": "Europe/Brussels",
    "PL": "Europe/Warsaw", "AT": "Europe/Vienna", "FR": "Europe/Paris",
    "LU": "Europe/Luxembourg", "DE": "Europe/Berlin",
    "AR": "America/Argentina/Buenos_Aires",
}  # ZZ (unknown) and US stay in UTC (122 plays)

SESSION_GAP_S = 60          # Brost et al. (2019): > 60 s of inactivity starts a new session
AUTO_STARTS = {"trackdone", "fwdbtn"}
START_GROUPS = {"trackdone": "trackdone", "fwdbtn": "fwdbtn",
                "clickrow": "clickrow", "backbtn": "backbtn"}  # rest -> "other"

# columns that may enter a model; the others (year, split, session, skip, ...) never do
FEATURES = ["hour", "weekday", "shuffle", "offline", "device", "start_reason",
            "first_play_track", "prior_plays_track", "prior_plays_artist",
            "session_position", "gap_min"]
# country is only used for local time: 97% of plays are in Brazil and Sweden appears almost
# only after the training years, so it is not a feature


def build_features(clean: pd.DataFrame) -> pd.DataFrame:
    d = clean[clean["content"] == "music"].copy()

    # --- order: by end time, ties by Spotify's logging order --------------------
    d["end_utc"] = pd.to_datetime(d["ts"], utc=True)
    d = d.sort_values(["end_utc", "log_order"], kind="mergesort").reset_index(drop=True)

    # --- start time ---------------------------------------------------------
    start_raw = d["end_utc"] - pd.to_timedelta(d["ms_played"], unit="ms")
    prev_end = d["end_utc"].shift()
    auto = d["reason_start"].isin(AUTO_STARTS) & prev_end.notna()
    d["start_utc"] = start_raw.where(~auto, prev_end)
    d["start_anchored"] = (auto & (start_raw > prev_end)).astype(int)   # for documentation only

    local = pd.Series(pd.NaT, index=d.index, dtype="datetime64[ns]")
    for country, idx in d.groupby("country").groups.items():
        tz = TZ.get(country, "UTC")
        local.loc[idx] = d.loc[idx, "start_utc"].dt.tz_convert(tz).dt.tz_localize(None)
    d["start_local"] = local
    d["hour"] = d["start_local"].dt.hour
    d["weekday"] = d["start_local"].dt.dayofweek          # 0 = Monday
    d["year"] = d["start_local"].dt.year

    # --- target -----------------------------------------------------------
    d["skip"] = (d["reason_end"] == "fwdbtn").astype(int)

    # --- gap to previous play and sessions --------------------------------
    gap_s = (d["start_utc"] - prev_end).dt.total_seconds()
    d["overlap"] = gap_s < 0                               # documentation only, never a feature
    gap_s = gap_s.clip(lower=0)
    d["gap_min"] = gap_s / 60                              # NaN for the very first play
    d["session"] = (gap_s.isna() | (gap_s > SESSION_GAP_S)).cumsum()
    d["session_position"] = d.groupby("session").cumcount() + 1

    # --- what happened just before ------------------------------------------
    # no "previous play skipped" feature: within a session it repeats the start reason
    # (95.7% of plays after a skip start with fwdbtn), so only start_reason is kept

    # --- familiarity: counts of EARLIER plays only (cumcount starts at 0) ---
    d["song"] = d["artist"] + " - " + d["track"]
    d["prior_plays_track"] = d.groupby("song").cumcount()
    d["prior_plays_artist"] = d.groupby("artist").cumcount()
    d["first_play_track"] = (d["prior_plays_track"] == 0).astype(int)

    # --- context ----------------------------------------------------------
    d["start_reason"] = d["reason_start"].map(START_GROUPS).fillna("other")
    d["shuffle"] = d["shuffle"].astype(int)
    d["offline"] = d["offline"].astype(int)

    # --- time split -------------------------------------------------------
    d["split"] = np.select([d["year"] <= 2023, d["year"] == 2024], ["train", "validation"], "test")

    keep = ["start_local", "year", "split", "session", "skip"] + FEATURES + ["overlap", "start_anchored"]
    return d[keep]


if __name__ == "__main__":
    src = Path(sys.argv[1])
    out = Path(sys.argv[2])
    feats = build_features(pd.read_csv(src))
    feats.to_csv(out, index=False)
    print(f"wrote {len(feats):,} rows to {out}")

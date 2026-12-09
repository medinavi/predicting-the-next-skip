"""Checks for the second listener's modeling table. Run after prepare_second_listener.py.

The same idea as code/check_data.py: every rule is recomputed in a different way
(row by row, with plain Python) and the script stops at the first disagreement.
What differs from check_data.py, because this history is an external test set:
  * the hour and weekday are checked on EVERY play with the time zone of its own
    country (check_data.py checks the Brazilian plays only);
  * every play must be in split "test"; there are no train/validation years and no
    fixed counts from the text to compare with;
  * the columns must be exactly those of data/model_features.csv, and the category
    levels must be ones the models know (analysis_lib.LEVELS).
  * the cleaned plays are rebuilt from the raw JSON files, so the cleaning step is
    checked too (filters, duplicates, device groups, shuffle and offline);
  * the time zone used for each country must be one that the IANA time-zone
    database (zone.tab) lists for that country code.
At the end it prints a summary (counts only) and, if the table the second listener
made herself is given, compares the two tables column by column.

Usage (from the Project 1 folder):
    python second_listener/code/check_second_listener.py [path/to/her_model_features.csv]
    (without a path it compares with second_listener/model_features_second_listener_own.csv)
"""
from datetime import timedelta
from pathlib import Path
import json
from zoneinfo import ZoneInfo
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
SL, ROOT = HERE.parent, HERE.parent.parent
sys.path.insert(0, str(ROOT / "code"))
sys.path.insert(0, str(HERE))
import analysis_lib as L                      # noqa: E402  (levels and features the models use)
from prepare_second_listener import all_tz, KEEP_UTC, READ_CLEAN, RAW_DIR  # noqa: E402

CLEAN = SL / "data" / "music_clean_second_listener_PRIVATE.csv"
FEATS = SL / "data" / "model_features_second_listener.csv"
LEAKY = {"ms_played", "seconds_played", "reason_end", "skipped", "end_utc", "ts",
         "artist", "track", "album", "song", "country"}


def check(condition, message):
    if not condition:
        raise AssertionError("FAILED: " + message)
    print("ok   ", message)


def my_device(platform) -> str:
    """The device grouping of clean_raw_history.device_type, written out separately."""
    p = str(platform).lower()
    if p[:3] == "ios" or p[:7] == "android":
        return "phone"
    for start in ("osx", "os x", "windows", "web_player", "macos", "linux"):
        if p[:len(start)] == start:
            return "computer"
    for word in ("amazon", "echo", "sonos", "google_home", "cast"):
        if word in p:
            return "smart speaker"
    return "unknown"


def check_against_raw(c: pd.DataFrame):
    """Rebuild the cleaned plays from the raw JSON files, record by record."""
    recs = []
    for file in sorted(RAW_DIR.glob("Streaming_History_Audio_*.json")):
        with open(file, encoding="utf-8") as fh:
            recs.extend(json.load(fh))
    seen, keep = set(), []
    n_private = n_other = n_dup = 0
    for i, r in enumerate(recs):              # i is Spotify's logging order (log_order)
        if r.get("incognito_mode") is True:
            n_private += 1
            continue
        if not isinstance(r.get("master_metadata_track_name"), str):
            n_other += 1                       # podcasts, audiobooks and anything without a track name
            continue
        key = (r.get("ts"), r.get("conn_country"), r.get("ms_played"), r.get("master_metadata_album_artist_name"),
               r.get("master_metadata_track_name"), r.get("master_metadata_album_album_name"),
               my_device(r.get("platform")), r.get("reason_start") or "unknown", r.get("reason_end") or "unknown",
               r.get("shuffle") is True, str(r.get("skipped")), r.get("offline") is True)
        if key in seen:
            n_dup += 1
            continue
        seen.add(key)
        keep.append((i, key))
    print(f"raw records {len(recs):,}: private {n_private:,}, no track name {n_other:,}, "
          f"duplicates {n_dup:,}, music plays kept {len(keep):,}")
    check(len(keep) == len(c), "the cleaned history has exactly the plays rebuilt from the raw files")
    check(c["log_order"].tolist() == [i for i, _ in keep], "the same records were kept, in Spotify's logging order")
    k = pd.DataFrame([key for _, key in keep], columns=["ts", "country", "ms_played", "artist", "track", "album",
                                                         "device", "reason_start", "reason_end", "shuffle",
                                                         "skipped", "offline"])
    for col in ("ts", "ms_played", "artist", "track", "device", "reason_start", "reason_end", "shuffle", "offline"):
        check((c[col].values == k[col].values).all(), f"{col} matches the raw files, record by record")
    check((c["country"].fillna("<none>").values == k["country"].fillna("<none>").values).all(),
          "country matches the raw files, record by record")


def zone_tab() -> dict:
    """Country code -> time zones listed for it in the IANA zone.tab file."""
    for path in (Path("/usr/share/zoneinfo/zone.tab"), Path("/usr/share/zoneinfo/zone1970.tab")):
        if path.exists():
            zones = {}
            for line in path.read_text().splitlines():
                if line and not line.startswith("#"):
                    codes, _, zone = line.split("\t")[:3]
                    for code in codes.split(","):
                        zones.setdefault(code, set()).add(zone)
            return zones
    return {}


def main(theirs=None):
    c = pd.read_csv(CLEAN, **READ_CLEAN)
    f = pd.read_csv(FEATS)

    # --- the cleaned history, rebuilt from the raw files ---------------------------
    check_against_raw(c)

    # play order rebuilt independently: end time, ties by Spotify's logging order
    c["end"] = pd.to_datetime(c["ts"], utc=True)
    c = c.sort_values(["end", "log_order"], kind="mergesort").reset_index(drop=True)
    ends = c["end"].dt.to_pydatetime()
    start = []
    for i in range(len(c)):
        s = ends[i] - timedelta(milliseconds=int(c.at[i, "ms_played"]))
        if i > 0 and c.at[i, "reason_start"] in ("trackdone", "fwdbtn"):
            s = ends[i - 1]                   # an automatic start begins when the previous play ends
        start.append(s)

    # --- size, columns and target -------------------------------------------------
    reference = pd.read_csv(ROOT / "data" / "model_features.csv", nrows=0).columns.tolist()
    check(f.columns.tolist() == reference, "same columns, in the same order, as data/model_features.csv")
    check(not (set(f.columns) & LEAKY), "no outcome, name or country column in the table")
    check(len(f) == len(c), f"one row per music play ({len(f):,})")
    check((f["skip"].values == (c["reason_end"] == "fwdbtn").astype(int).values).all(),
          "skip is exactly reason_end == 'fwdbtn', row by row")
    check((f["split"] == "test").all(), "every play is in the external test set")
    for col, levels in L.LEVELS.items():
        check(set(f[col]) <= set(levels), f"{col} only takes levels the models know ({sorted(set(f[col]))})")
    for col in L.FEATURES:
        n_missing = f[col].isna().sum()
        check(n_missing == (1 if col == "gap_min" else 0), f"{col} has {n_missing} missing values")

    check((f["shuffle"].values == c["shuffle"].astype(int).values).all(), "shuffle = 0/1 of the cleaned history")
    check((f["offline"].values == c["offline"].astype(int).values).all(), "offline = 0/1 of the cleaned history")

    # --- local time of every play from its own country ------------------------------
    tz = all_tz()
    zones = zone_tab()
    used = sorted(set(c["country"]) - KEEP_UTC)
    if zones:
        for country in used:
            check(tz[country] in zones.get(country, set()),
                  f"{country} uses {tz[country]}, a time zone listed for {country} in zone.tab")
    else:
        print("WARNING: zone.tab not found, so the time zone of each country was NOT checked")
    hour, weekday, year, local = [], [], [], []
    for s, country in zip(start, c["country"]):
        zone = "UTC" if country in KEEP_UTC else tz[country]   # KeyError = country without time zone
        loc = s.astimezone(ZoneInfo(zone))
        hour.append(loc.hour), weekday.append(loc.weekday()), year.append(loc.year)
        local.append(loc.replace(tzinfo=None))
    check((pd.to_datetime(f["start_local"]).values == pd.to_datetime(pd.Series(local)).values).all(),
          "start_local = local time of the corrected START, every play")
    check((f["hour"].values == np.array(hour)).all(), "hour = local hour of the corrected START, every play")
    check((f["weekday"].values == np.array(weekday)).all(), "weekday = local weekday of the corrected START (0 = Monday)")
    check((f["year"].values == np.array(year)).all(), "year = local year of the corrected START")

    # --- running counts use only earlier plays ------------------------------------
    song = (c["artist"] + " - " + c["track"]).values
    seen, prior = {}, np.empty(len(song), dtype=int)
    for i, s in enumerate(song):
        prior[i] = seen.get(s, 0)
        seen[s] = prior[i] + 1
    check((f["prior_plays_track"].values == prior).all(), "earlier plays of the song count only earlier rows")
    check((f["first_play_track"].values == (prior == 0)).all(), "first play = no earlier play of the song")
    seen, prior_a = {}, np.empty(len(song), dtype=int)
    for i, a in enumerate(c["artist"].values):
        prior_a[i] = seen.get(a, 0)
        seen[a] = prior_a[i] + 1
    check((f["prior_plays_artist"].values == prior_a).all(), "earlier plays of the artist count only earlier rows")

    # --- gaps and sessions ------------------------------------------------------------
    gap = np.array([np.nan] + [max((start[i] - ends[i - 1]).total_seconds(), 0) / 60
                               for i in range(1, len(c))])
    check(np.isnan(f["gap_min"].iloc[0]), "only the very first play has no gap")
    check((f["gap_min"].iloc[1:] >= 0).all(), "gaps are not negative")
    check(np.allclose(f["gap_min"].values[1:], gap[1:], rtol=0, atol=1e-9), "gap = corrected start minus previous end")
    raw_gap = np.array([np.nan] + [(start[i] - ends[i - 1]).total_seconds() for i in range(1, len(c))])
    check((f["overlap"].values[1:] == (raw_gap[1:] < 0)).all() and not f["overlap"].iloc[0],
          "overlap = corrected start before the previous end")
    naive = np.array([np.nan] + [(ends[i] - timedelta(milliseconds=int(c.at[i, "ms_played"])) - ends[i - 1]).total_seconds()
                                 for i in range(1, len(c))])
    auto_all = c["reason_start"].isin(["trackdone", "fwdbtn"]).values
    anchored = np.r_[False, auto_all[1:] & (naive[1:] > 0)]
    check((f["start_anchored"].values == anchored.astype(int)).all(),
          "start_anchored = automatic start whose naive start falls after the previous end")
    auto = c["reason_start"].isin(["trackdone", "fwdbtn"]).values
    check((f["gap_min"].values[1:][auto[1:]] == 0).all(), "a track that started automatically has no gap")
    new_session = np.r_[True, f["session"].diff().values[1:] == 1]
    check(((f["session"].diff().values[1:] == 0) | (f["session"].diff().values[1:] == 1)).all(),
          "session numbers only stay the same or go up by 1")
    check((new_session[1:] == (gap[1:] > 1)).all(), "a new session starts exactly when the gap is over 60 s")
    pos = f["session_position"].values
    cont = ~new_session[1:]
    check((pos[new_session] == 1).all() and (pos[1:][cont] == pos[:-1][cont] + 1).all(),
          "positions start at 1 and rise by 1 inside a session")
    sr = c["reason_start"].map({"trackdone": "trackdone", "fwdbtn": "fwdbtn", "clickrow": "clickrow",
                                "backbtn": "backbtn"}).fillna("other")
    check((f["start_reason"].values == sr.values).all(), "start_reason = grouped reason_start, row by row")
    check((f["device"].values == c["device"].values).all(), "device = grouped platform, row by row")

    print("\nall checks passed\n")

    # --- summary (counts only) -----------------------------------------------------------
    print(f"plays {len(f):,}, skips {int(f.skip.sum()):,} ({f.skip.mean():.1%}), "
          f"sessions {f.session.nunique():,}, first start {f.start_local.min()}, last start {f.start_local.max()}")
    print("\nby start reason:")
    print(f.groupby("start_reason").skip.agg(plays="size", skip_rate="mean").round(3).to_string())
    print("\nby device:")
    print(f.groupby("device").skip.agg(plays="size", skip_rate="mean").round(3).to_string())
    print("\nplays by local hour of the start (a block of night hours with many plays would point to a time-zone problem):")
    print(f["hour"].value_counts().sort_index().to_string())
    print(f"\nplays that started before the previous one ended (overlap): {f.overlap.mean():.1%} "
          "(primary listener 4.9%)")
    long_auto = int((auto_all[1:] & (naive[1:] > 60)).sum())
    print(f"automatic starts whose naive start falls more than a minute after the previous end: {long_auto:,} "
          f"({long_auto / len(f):.1%} of plays; primary listener 9,712, 8.7%). These keep the previous end as "
          "their start, so they get a gap of 0 and stay in the previous session.")

    if theirs:
        compare(f, pd.read_csv(theirs))


def compare(ours: pd.DataFrame, theirs: pd.DataFrame):
    """Column-by-column comparison with the table the second listener made herself."""
    print(f"\n=== comparison with her table: ours {len(ours):,} rows, hers {len(theirs):,} rows")
    only_ours = [c for c in ours.columns if c not in theirs.columns]
    only_theirs = [c for c in theirs.columns if c not in ours.columns]
    print("columns only in ours:", only_ours or "none", "| only in hers:", only_theirs or "none")
    for col, how in (("skip", "sum"), ("session", "nunique")):
        if col in theirs.columns:
            print(f"{col} ({how}): ours {getattr(ours[col], how)():,}, hers {getattr(theirs[col], how)():,}")
    common = [c for c in ours.columns if c in theirs.columns]
    if len(ours) != len(theirs):
        print("the tables have different numbers of rows, so they cannot be compared row by row")
        if {"start_reason", "skip"} <= set(theirs.columns):
            print(theirs.groupby("start_reason").skip.agg(plays="size", skip_rate="mean").round(3).to_string())
        return
    print("-- row by row, in the order of each file:")
    compare_rows(ours[common], theirs[common])
    print("-- after sorting both tables by all shared columns (same rows, possibly in another order):")
    key = lambda t: t.sort_values(common, kind="mergesort", na_position="first").reset_index(drop=True)  # noqa: E731
    compare_rows(key(ours[common]), key(theirs[common]))


def compare_rows(ours: pd.DataFrame, theirs: pd.DataFrame):
    for col in ours.columns:
        a, b = ours[col], theirs[col]
        if pd.api.types.is_numeric_dtype(a) and pd.api.types.is_numeric_dtype(b):
            same = np.isclose(a.astype(float), b.astype(float), equal_nan=True, rtol=0, atol=1e-9)
        else:
            same = (a.astype(str) == b.astype(str)).values
        n = int((~same).sum())
        first = "" if n == 0 else f" (first differing row {int(np.flatnonzero(~same)[0])})"
        print(f"{'same' if n == 0 else 'DIFF'}  {col}: {n:,} rows differ{first}")


if __name__ == "__main__":
    default = SL / "model_features_second_listener_own.csv"      # the table she made herself
    main(sys.argv[1] if len(sys.argv) > 1 else (default if default.exists() else None))

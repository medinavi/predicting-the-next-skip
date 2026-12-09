"""Step 1 of the pipeline: raw Spotify extended streaming history -> cleaned music plays.

Reads the Streaming_History_Audio_*.json files that Spotify delivers and writes one CSV
with the music plays only. Plays from private sessions are removed, podcast plays are
dropped, exact duplicate records are dropped, fields that are not needed and could identify
the listener (IP address, Spotify URIs, raw platform strings) are left out, and the raw
platform descriptions are grouped into four device types.

The column `log_order` keeps the order in which Spotify logged the plays (file by file,
record by record). Step 2 uses it to break ties between plays that ended in the same second,
so the order never depends on how long a play lasted.

The raw files are never shared. The output of this step is the input of prepare_data.py.

Usage:
    python clean_raw_history.py <folder with the JSON files> <output.csv>
"""
from pathlib import Path
import json
import sys

import pandas as pd


def device_type(platform: str) -> str:
    """Group Spotify's raw platform descriptions into four device types."""
    p = str(platform).lower()
    if p.startswith(("ios", "android")):          # phones (and a few iPad plays)
        return "phone"
    if p.startswith(("osx", "os x", "windows", "web_player", "macos", "linux")):
        return "computer"
    if "amazon" in p or "echo" in p or "sonos" in p or "google_home" in p or "cast" in p:
        return "smart speaker"
    return "unknown"                               # Spotify's value "not_applicable"


def clean(folder: Path) -> pd.DataFrame:
    records = []
    for file in sorted(folder.glob("Streaming_History_Audio_*.json")):
        with open(file, encoding="utf-8") as f:
            records.extend(json.load(f))
    raw = pd.DataFrame(records)
    raw["log_order"] = range(len(raw))
    print(f"raw records: {len(raw):,}")

    private = raw["incognito_mode"].fillna(False).astype(bool)
    print(f"plays from private sessions removed: {private.sum():,}")
    raw = raw[~private]

    music = raw["master_metadata_track_name"].notna()
    print(f"podcast plays removed: {(~music).sum():,}")
    raw = raw[music]

    out = pd.DataFrame({
        "log_order": raw["log_order"],
        "ts": raw["ts"],
        "country": raw["conn_country"],
        "ms_played": raw["ms_played"],
        "content": "music",
        "artist": raw["master_metadata_album_artist_name"],
        "track": raw["master_metadata_track_name"],
        "album": raw["master_metadata_album_album_name"],
        "device": raw["platform"].map(device_type),
        "reason_start": raw["reason_start"].fillna("unknown"),
        "reason_end": raw["reason_end"].fillna("unknown"),
        "shuffle": raw["shuffle"].fillna(False).astype(bool),
        "skipped": raw["skipped"],      # Spotify's own flag, kept only for checks; never a feature
        "offline": raw["offline"].fillna(False).astype(bool),
    })
    # a play logged twice is identical in every field we use (two pairs differ only in
    # Spotify's offline_timestamp); keep the first copy
    fields = [c for c in out.columns if c != "log_order"]
    duplicate = out.astype(str).duplicated(subset=fields, keep="first")
    print(f"duplicate records removed: {duplicate.sum():,}")
    out = out[~duplicate]
    print(f"music plays kept: {len(out):,}")
    return out.sort_values("log_order").reset_index(drop=True)


if __name__ == "__main__":
    folder, target = Path(sys.argv[1]), Path(sys.argv[2])
    clean(folder).to_csv(target, index=False)
    print(f"wrote {target}")

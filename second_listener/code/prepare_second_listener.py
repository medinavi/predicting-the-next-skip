"""Second listener, step 1 and 2: raw Spotify history -> name-free modeling table.

Runs the primary listener's pipeline on the second listener's extended streaming
history without changing it. The cleaning (clean_raw_history.clean) and the
features (prepare_data.build_features) are imported from ../../code and used as
they are. Only three things differ, and all three are needed because this history
is used as an external test set:

  1. every play is marked split = "test" (the models are never fitted or tuned on it);
  2. a country that is not in the time-zone table stops the script with an error,
     instead of silently staying in UTC; after looking at the country counts,
     either add the country to EXTRA_TZ below or list it in KEEP_UTC on purpose;
  3. the script prints the country and device counts, so that the time zones and
     the device grouping can be checked against this listener's history.
One technical difference: the cleaned CSV is read back with READ_CLEAN, which keeps
text such as "None", "NA" or "null" (a song title, an artist, or Namibia's country
code) as text instead of turning it into a missing value. On a history without such
names this gives the same table as the primary pipeline.

Outputs (both stay on this computer; both are her personal listening data):
  second_listener/data/music_clean_second_listener_PRIVATE.csv   cleaned plays WITH names, never shared
  second_listener/data/model_features_second_listener.csv   modeling table, no names but exact
                                                            play times, so not shared either

Usage (from the Project 1 folder, after `conda activate aml`):
    python second_listener/code/prepare_second_listener.py
"""
from pathlib import Path
import json
import sys

import pandas as pd

HERE = Path(__file__).resolve().parent            # second_listener/code
SL = HERE.parent                                  # second_listener
ROOT = SL.parent                                  # Project 1
sys.path.insert(0, str(ROOT / "code"))
import clean_raw_history as C   # noqa: E402  (primary pipeline, step 1, unchanged)
import prepare_data as P        # noqa: E402  (primary pipeline, step 2, unchanged)

RAW_DIR = SL                                      # the Streaming_History_Audio_*.json files
DATA = SL / "data"
CLEAN_OUT = DATA / "music_clean_second_listener_PRIVATE.csv"
FEATURES_OUT = DATA / "model_features_second_listener.csv"

# Time zones for countries of the second listener that are not in prepare_data.TZ.
# Left empty on purpose: fill it only after seeing the country counts printed below.
EXTRA_TZ: dict[str, str] = {"CH": "Europe/Zurich", "HR": "Europe/Zagreb"}
# Countries that should stay in UTC on purpose. prepare_data keeps ZZ (Spotify's
# "unknown country") and US in UTC; here even ZZ has to be listed explicitly.
KEEP_UTC: set[str] = set()
# How the cleaned CSV is read back (also used by check_second_listener.py): only an
# empty field is missing, so that "None", "NA", "null" stay text.
READ_CLEAN = {"keep_default_na": False, "na_values": {c: [""] for c in ("skipped", "country", "album")}}


def all_tz() -> dict:
    return {**P.TZ, **EXTRA_TZ}


def raw_platform_summary(folder: Path) -> pd.DataFrame:
    """Device group of every raw platform value (counts only, no play-level data)."""
    rows = []
    for file in sorted(folder.glob("Streaming_History_Audio_*.json")):
        with open(file, encoding="utf-8") as f:
            for r in json.load(f):
                # same filters as clean_raw_history.clean: music only, no private sessions
                if not isinstance(r.get("master_metadata_track_name"), str) or r.get("incognito_mode") is True:
                    continue
                rows.append(str(r.get("platform")))
    s = pd.Series(rows, name="platform")
    first_word = s.str.lower().str.split().str[0].str.split("(").str[0]
    return (pd.DataFrame({"platform_start": first_word, "device": s.map(C.device_type)})
            .value_counts().rename("plays").reset_index())


def main():
    files = sorted(RAW_DIR.glob("Streaming_History_Audio_*.json"))
    assert files, f"no Streaming_History_Audio_*.json files in {RAW_DIR}"
    print("raw audio files:", ", ".join(f.name for f in files))
    DATA.mkdir(exist_ok=True)
    if FEATURES_OUT.exists():                 # a stopped run must not leave an old table behind
        FEATURES_OUT.unlink()
    both = KEEP_UTC & (set(EXTRA_TZ) | set(P.TZ))
    assert not both, f"in KEEP_UTC and in a time-zone table at the same time: {sorted(both)}"
    override = set(EXTRA_TZ) & set(P.TZ)
    assert not override, f"EXTRA_TZ must not change the primary time zones: {sorted(override)}"

    # ---- step 1, exactly as for the primary listener, written and read back as CSV
    clean = C.clean(RAW_DIR)
    clean.to_csv(CLEAN_OUT, index=False)
    clean = pd.read_csv(CLEAN_OUT, **READ_CLEAN)   # same round trip as prepare_data.py's input
    for col in ("artist", "track"):
        bad = int((clean[col].isna() | (clean[col] == "")).sum())
        assert bad == 0, f"{bad} music plays have no {col}; the play counts would break"
    print(f"wrote {CLEAN_OUT.name} (PRIVATE, has names): {len(clean):,} music plays")

    # ---- what needs a decision: countries and devices
    print("\nplays by country:")
    print(clean["country"].value_counts(dropna=False).to_string())
    print("\nraw platform (first word) -> device group, music plays outside private sessions:")
    print(raw_platform_summary(RAW_DIR).to_string(index=False))
    print("\nplays by device group:")
    print(clean["device"].value_counts().to_string())

    tz = all_tz()
    if clean["country"].isna().any():          # prepare_data cannot give these plays a local time
        raise SystemExit(
            f"\nSTOPPED: {clean['country'].isna().sum():,} plays have no country at all, so they "
            "cannot get a local time. This needs a decision (drop them or assign a country), "
            "documented as a deviation from the primary pipeline. Nothing was written to the modeling table.")
    missing = sorted(set(clean["country"]) - set(tz) - KEEP_UTC)
    if missing:
        raise SystemExit(
            "\nSTOPPED: these countries are not in the time-zone table: "
            + ", ".join(missing)
            + "\nAdd each one to EXTRA_TZ (or to KEEP_UTC on purpose) at the top of this "
              "script and run it again. Nothing was written to the modeling table.")

    # ---- step 2, exactly as for the primary listener, with the extra time zones
    P.TZ.update(EXTRA_TZ)                     # in memory only; prepare_data.py is not changed
    feats = P.build_features(clean)
    feats["split"] = "test"                   # external test set: never used for fitting or tuning
    reference = pd.read_csv(ROOT / "data" / "model_features.csv", nrows=0).columns.tolist()
    assert feats.columns.tolist() == reference, "columns differ from data/model_features.csv"
    feats.to_csv(FEATURES_OUT, index=False)

    print(f"\nwrote {FEATURES_OUT.name}: {len(feats):,} plays, {int(feats.skip.sum()):,} skips "
          f"({feats.skip.mean():.1%}), {feats.session.nunique():,} sessions, "
          f"{feats.start_local.min()} to {feats.start_local.max()}")


if __name__ == "__main__":
    main()

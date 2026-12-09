# Code for AML Project 1 – Predicting Spotify skips

The pipeline has three steps and a set of automatic checks. The raw data is never shared.

| Step | Script | Input | Output |
|---|---|---|---|
| 1. Clean | `clean_raw_history.py` | the `Streaming_History_Audio_*.json` files from Spotify (private) | `music_clean.csv`: music plays only, without private sessions, duplicates, IP address, Spotify URIs or raw platform strings; `log_order` keeps Spotify's logging order |
| 2. Features | `prepare_data.py` | `music_clean.csv` | `model_features.csv`: one row per play with the target, the leakage-free features and the time split (no song or artist names) |
| Checks | `check_data.py` | `music_clean.csv` and `model_features.csv` | stops with an error if any rule is broken (duplicates, leakage, lags, start times, gaps, sessions, split, numbers in the text) |
| 3. Figures | `make_figures.py` | `model_features.csv` | Figure 1 of the Data section |

```
python clean_raw_history.py "<folder with the JSON files>" music_clean.csv
python prepare_data.py music_clean.csv model_features.csv
python check_data.py music_clean.csv model_features.csv
python make_figures.py model_features.csv fig_skip_rate_by_year.pdf
```

Step 1 keeps 112,073 of the 117,216 raw plays (551 private-session plays, 4,422 podcast plays and 170 records logged twice are removed).

Step 2 orders plays by end time (ties by Spotify's logging order). Because `ms_played` excludes pauses, a track that started automatically (`trackdone` or `fwdbtn`) gets the previous play's end as its start time. Only the columns in `FEATURES` (see `prepare_data.py`) may enter a model; `year`, `split`, `session`, `skip`, `overlap` and `start_anchored` are for splitting, resampling and documentation.

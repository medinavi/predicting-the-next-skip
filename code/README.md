# Code: the main pipeline

Run every command from the repository root. The raw data is never shared.

| Step | Script | Input | Output |
|---|---|---|---|
| 1. Clean | `clean_raw_history.py` | the `Streaming_History_Audio_*.json` files from Spotify (private) | `data/music_clean_PRIVATE.csv`: music plays only, without private sessions, duplicates, IP address, Spotify URIs or raw platform strings; `log_order` keeps Spotify's logging order |
| 2. Features | `prepare_data.py` | `data/music_clean_PRIVATE.csv` | `data/model_features.csv`: one row per play with the target, the leakage-free features and the time split (no song or artist names) |
| Checks | `check_data.py` | both tables above | stops with an error if any rule is broken (duplicates, leakage, lags, start times, gaps, sessions, split, counts in the text) |
| 3. Models | `run_analysis.py` (uses `analysis_lib.py`) | `data/model_features.csv` | `results/`: tuning, test metrics with block bootstrap intervals, importances, monthly AUC, learning curve |
| 4. Tests | `holm.py` | `results/` | `results/holm_auc.csv`, the paired differences with Holm-adjusted p-values |
| 5. Report | `make_report_outputs.py` | `data/model_features.csv`, `results/`, the second listener's and the extension's results | `report_outputs/` (tables, figures and `check_against_report.txt`) |
| | `make_fig1_single_panel.py` | `data/model_features.csv` | Figure 1 of the report |
| | `make_baseline_outputs.py` | `data/model_features.csv`, `results/` | the pruned tree (Figure 3) and the logistic regression coefficients, copied to `tree_logit/` |
| Older | `make_figures.py`, `make_analysis_figures.py` | | first versions of Figure 1 and of the Section 5 figures, kept for reference |

Step 1 keeps 112,073 of the 117,216 raw plays (551 private-session plays, 4,422 podcast plays and 170 records logged twice are removed).

Step 2 orders plays by end time (ties by Spotify's logging order). Because `ms_played` excludes pauses, a track that started automatically (`trackdone` or `fwdbtn`) gets the previous play's end as its start time. Only the columns in `FEATURES` (see `prepare_data.py`) may enter a model; `year`, `split`, `session`, `skip`, `overlap` and `start_anchored` are for splitting, resampling and documentation.

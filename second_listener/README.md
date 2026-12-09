# Second listener (external test, Section 5.5)

This folder holds the code and the aggregated results for the second listener. Rows marked
*not in this repository* are private files that the scripts create or read on the owner's computer. Nothing in `../code`, `../data` or
`../results` is changed: the scripts import the primary pipeline and the models from
`../code` and use them as they are.

| Path | Content |
|---|---|
| `model_features_second_listener_own.csv` | the table she made herself with her own notebook, used only for the comparison (private, *not in this repository*) |
| `Streaming_History_Audio_*.json` | her raw Spotify extended streaming history (PRIVATE). The `Video` files are not used (*not in this repository*) |
| `code/prepare_second_listener.py` | steps 1 and 2 of the primary pipeline on her history; every play becomes `split = test` |
| `code/check_second_listener.py` | automatic checks of her table (as `check_data.py`), plus an optional comparison with the table she made herself |
| `code/score_second_listener.py` | refits the five models on the primary training period, checks that they reproduce `results/predictions_test.csv`, and evaluates every play of hers |
| `data/music_clean_second_listener_PRIVATE.csv` | her cleaned plays WITH names (PRIVATE, never shared, *not in this repository*) |
| `data/model_features_second_listener.csv` | her modeling table, no names but her exact play times, so personal data too (*not in this repository*) |
| `results/` | `predictions_external.csv` also holds her play times (personal data, *not in this repository*); the rest are aggregate metrics, bootstrap, paired differences, Holm, start-reason benchmark, within-group AUC |

The only rule that differs from the primary pipeline: a country that is not in the time-zone
table stops `prepare_second_listener.py` instead of silently staying in UTC. Add it to
`EXTRA_TZ` (or to `KEEP_UTC` on purpose) at the top of that script and run it again. Spotify's
"unknown country" ZZ also has to be put in `KEEP_UTC` explicitly. Plays with no country at
all stop the script too, and need a decision documented as a deviation.

`check_second_listener.py` rebuilds the cleaned plays from the raw JSON files and recomputes
every column of the table row by row, including the local time from the time zone of each
play's country, which must be one that the IANA `zone.tab` lists for that country.

## Commands (from the repository root)

```
python second_listener/code/prepare_second_listener.py
python second_listener/code/check_second_listener.py           # also compares with model_features_second_listener_own.csv, if present
python second_listener/code/score_second_listener.py           # about 5 minutes
python code/holm.py second_listener/results
```

Run them one at a time and look at the output before the next one.

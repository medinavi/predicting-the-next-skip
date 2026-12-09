# Extension: the listener's skip history (Section 5.6)

This folder is the extension of the analysis (called v2 in the code). It adds two features to the 11 of version 1 and runs
exactly the same models, grids and evaluation. Nothing in the v1 folders is
changed: v2 only *reads* `../data/` and `../results/`.

| New feature | Meaning |
| --- | --- |
| `skip_rate_artist` | share of the listener's earlier plays of this artist that were skipped |
| `skip_rate_track` | share of the listener's earlier plays of this track that were skipped |

Both count only plays of the same artist or track that had already ended when
the current track started (the start time of `prepare_data.py`), so their outcome
was known at that moment. They are smoothed towards the training skip rate with
5 pseudo-plays, so a play with no finished earlier play gets the training skip
rate. The features keep updating through validation and test with the outcomes
of earlier plays, while the model parameters stay frozen at the end of 2023
(one-step-ahead evaluation). The table written here has no track or artist names.

## Steps (from this `project_v2` folder)

```
python code/add_taste_features.py ../data/model_features.csv ../data/music_clean_PRIVATE.csv data/model_features_v2.csv
python code/run_analysis.py data/model_features_v2.csv results
python code/compare_v1_v2.py ../results results data/model_features_v2.csv
python code/make_analysis_figures.py results figures
python code/fig_importance_three.py results figures
```

1. builds `data/model_features_v2.csv` (a few seconds; it rebuilds the v1 table
   from the private table with `../code/prepare_data.py` to check that both
   describe the same plays in the same order, and recomputes the new features
   with a slow loop on 300 random plays)
2. the full analysis, as in v1 (about 40 minutes; prints WARNING if a chosen
   hyperparameter is at the edge of its grid)
3. v2 against v1 on the test period, with paired block bootstrap intervals, and
   the AUC within each start reason
4. and 5. the figures, written to `figures/` (not to the Overleaf folder)

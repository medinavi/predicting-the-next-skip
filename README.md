# Predicting the Next Skip

Can the way a song starts tell us whether you will skip it? We used ten years of our own Spotify streaming history to predict, at the moment a track starts, whether the listener will press next. Five models are compared, from logistic regression to gradient boosting, and the fitted models are then tested on a second listener they never saw.

- **Interactive summary:** [Predicting the Next Skip](https://claude.ai/artifact/AJ6pZf5N9pjap9Wc3UBNj1) (the same page is in [`docs/index.html`](docs/index.html))
- **Full report:** [`report/Predicting_the_Next_Skip.pdf`](report/Predicting_the_Next_Skip.pdf)

Vivian dos Santos Medina and Lisa Maxbauer, Advanced Machine Learning (DABN14), Lund University School of Economics and Management, 2026.

## Main results

| Model | Test AUC, primary listener | 95% interval | AUC, second listener |
|---|---|---|---|
| Logistic regression | 0.828 | [0.808, 0.845] | 0.869 |
| Classification tree | 0.823 | [0.801, 0.840] | 0.876 |
| Bagging | 0.825 | [0.805, 0.843] | 0.874 |
| Random forest | 0.830 | [0.810, 0.847] | 0.874 |
| Gradient boosting | 0.828 | [0.808, 0.844] | 0.872 |
| Start reason only | 0.77 | | 0.875 |

- How the track started does most of the work. A rule that only looks at the start reason already reaches an AUC of 0.77, and the full models add about 0.06.
- Among tracks that started the same way, the models can barely tell which one will be skipped. For the primary listener, within-group AUC was 0.54 to 0.60 after a skip and 0.65 to 0.67 after a finished track. For the second listener it was 0.46 to 0.51 in the two largest groups.
- After Holm adjustment, the random forest beat bagging and the single tree, and logistic regression beat the tree. No ensemble significantly beat logistic regression.
- Adding the listener's earlier skips of each track and artist raised every model's AUC by about 0.02 (extension, primary listener only).

## Repository layout

| Folder | Content |
|---|---|
| `report/` | the final report (PDF) |
| `code/` | the main pipeline, from the raw Spotify export to every table and figure in the report |
| `results/` | aggregated results of the main analysis (metrics, tuning, importances, monthly AUC, learning curve, Holm tests) |
| `tree_logit/` | the pruned tree and the logistic regression coefficients (made by `code/make_baseline_outputs.py`) |
| `second_listener/` | the external test on the second author's history, code and aggregated results |
| `project_v2/` | the extension with track and artist skip history (Section 5.6), including the sensitivity check of the weight A |
| `report_outputs/` | the tables and figures of the report and `check_against_report.txt` (file names follow an earlier draft, see below) |
| `docs/` | the interactive summary page and the scripts that build it from the results |

### Report numbering

The files in `report_outputs/` were numbered in an earlier draft. The numbers in them are the same as in the final report, only the numbering changed.

| Final report | File |
|---|---|
| Table 1 | `tables/table1_features` |
| Table 2 | `tables/table2_samples` |
| Table 3 | `tables/table3_models` and `tables/table4_hyperparameters` |
| Table 4 | `tables/table5_test` |
| Table 5 | `tables/table6_within_start_reason` |
| Table 6 | `tables/table7_paired_differences` |
| Table 7 | `tables/table8_external` |
| Table 8 | `tables/table9_skip_history` |
| Figure 1 | `figures/fig1_single_panel_final_v2` (an earlier two-panel version is `fig1_skip_rate_by_year`) |
| Figure 2 | `figures/fig2_importance_rf` |
| Figure 3 | `tree_logit/figures/fig_tree_top` |
| Figure 4 | `figures/fig3_oob_curve` |
| Figure 5 | `figures/fig4_auc_by_month` |
| Figure 6 | `figures/fig5_learning_curve` |

## Data

No listening data is included, and none should ever be committed. The `.gitignore` excludes every `data/` folder, `*_PRIVATE.csv` files, Spotify JSON exports, play-level feature tables, play-level predictions and notebooks. Everything in `results/` is aggregated.

To run the pipeline on your own history, request your **extended streaming history** from Spotify (Account, Privacy settings, Download your data). It arrives as `Streaming_History_Audio_*.json` files.

## Reproducing the results

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 1. clean the export and build the features (put the JSON files in data/raw/)
python code/clean_raw_history.py data/raw data/music_clean_PRIVATE.csv
python code/prepare_data.py data/music_clean_PRIVATE.csv data/model_features.csv
python code/check_data.py data/music_clean_PRIVATE.csv data/model_features.csv

# 2. tune, fit and evaluate the five models, then the Holm-adjusted comparisons
python code/run_analysis.py data/model_features.csv results/
python code/holm.py results

# 3. tables and figures of the report
python code/make_report_outputs.py
python code/make_fig1_single_panel.py
python code/make_baseline_outputs.py data/model_features.csv results tree_logit/figures
```

`make_baseline_outputs.py` reads `results/params.json` and `results/predictions_test.csv` and writes the tree and coefficient files next to them; `tree_logit/results/` holds the copies used in the report.

The extension and the second listener have their own steps in `project_v2/README.md` and `second_listener/README.md`. The original runs used Python 3.12, scikit-learn 1.9.1, pandas 3.1.1 and numpy 2.5.5, with seed 42. With your own history the numbers will differ. The last check in `check_data.py` compares the row, skip and session counts with the report and stops with an error, so remove it (the `EXPECTED` block) before running on other data. `make_report_outputs.py` also reads the second listener's table and the extension's results, so run those steps first, and its `check_against_report.txt` will list every number that differs from the report.

## What is not in the written report

- **Sensitivity of the shrinkage weight A.** The skip-history rates are pulled toward the training skip rate with a weight of A = 5 plays. Refitting the extended models with A = 1 and A = 20 changed validation AUC by at most 0.006, and every model stayed well above its version without skip history (`project_v2/code/sensitivity_A.py`, results in `project_v2/sensitivity/`).
- **Calibration by risk group.** The report gives the overall levels (Sections 5.1 and 5.5): the models slightly overestimated the primary listener's skip rate and underestimated the second listener's (32.9–33.5% predicted against 37.2% observed). The summary page adds a chart of ten equal-size risk groups, which shows that the underestimation sits mostly among the riskiest plays. It is built by `docs/build_showcase_data.py`.

## Authors and license

Vivian dos Santos Medina ([@medinavi](https://github.com/medinavi)) and Lisa Maxbauer ([@lisamaxbauerlm-code](https://github.com/lisamaxbauerlm-code)). Code under the MIT License.

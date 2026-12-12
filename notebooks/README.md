# Notebook guide

Read the [project overview](../README.md) first. For grading the saved results, use `python src/result_replay.py --replay` followed by `--check` from the repository root. Neither command retrains models. The notebooks below explain and reproduce the experiments; **Run All can download data, train models and overwrite outputs**.

Use a fresh reproduction checkout with the source inputs described in [reproducibility and data access](../REPRODUCIBILITY.md). Start the kernel in the repository root or this directory. All notebooks resolve paths relative to that location, not an author's home directory.

| Notebook | Purpose and inputs | Outputs / execution scope |
|---|---|---|
| [01 Data feasibility](01_data_feasibility.ipynb) | Historical Alpha Vantage and GDELT acquisition demonstration. Requires API credentials for earnings; news uses public archives. | Downloads/exports source data and inspects coverage. Not required for replay; fresh responses may differ from the frozen sources. |
| [02 Market data and features](02_market_data_and_features.ipynb) | Cached target/context OHLCV and earnings; tracked early news aggregate. | Reconstructs observed-session calendar, forward labels and primary feature panel. No training. Context series retain their own observation calendars before date joins. |
| [03 Baselines and trees](03_baselines_and_boosted_trees.ipynb) | Panel and calendar from 02. | Fits per-stock LR/XGBoost once, with train-only preprocessing; saves predictions, training prevalence and metrics. The replay command derives probability and majority-class baselines. |
| [04 Sequences, blends and pooling](04_sequence_ensemble_and_pooled.ipynb) | 02 panel/calendar and 03 predictions. | Fits F1 LSTM/GRU and supplementary pooled models; blends saved probabilities. Validation selects checkpoints/weights; test is for reporting. |
| [05 Evaluation and diagnostics](05_evaluation_and_diagnostics.ipynb) | Primary and sequence predictions; panel/calendar. | Starts with saved-prediction checks. Later sections fit validation calibration, signal diagnostics, historical folds and repeatability models. These later sections are not lightweight replay. |
| [06 Enhanced ablation](06_feature_extension_and_ablation.ipynb) | **Frozen enhanced panel required**, plus calendar. | Trains supplementary F3/F5/F6 comparisons. Does not build the enhanced panel; the full later builder is unavailable. |
| [07 News analysis](07_news_analysis.ipynb) | Cached SEC submissions, GDELT archives/coverage, 02 panel/calendar/labels. | Source feasibility, heuristic review, news alignment, matched-feature construction and sparse F3/F4 training. Missing SEC caches may trigger a request. |
| [08 SEC analysis](08_sec_analysis.ipynb) | 02 panel/calendar and normalized submissions from 07 (also tracked). | Reconstructs timestamp-aligned SEC daily events, then fits matched-coverage ablation. |

## Execution order

Primary reproduction: provision cached market/earnings inputs → **02 → 03 → 04 → 05**. Notebook 01 is a source-acquisition demonstration, not a mandatory first step when frozen inputs are available. The tracked early news aggregate lets 02 run without a circular dependency on 07. For supplementary experiments, use **06** only with its frozen enhanced panel, **07** after 02, and **08** after normalized SEC submissions are available. Run the replay command last to synchronize report tables and figures.

## Preserved experimental definitions

The 2010–2023 / 2024–2025 / realized 2026 test split is unchanged; boundary labels that realize beyond the train or validation cutoff are excluded. Sequence windows may retain those dates as past feature context. The nominal 16:00 event-alignment rule, existing mixed raw/adjusted range feature, dollar-scale MACD and date-only VIX inputs are retained so code and saved experiments remain consistent; their limitations are explained in the notebooks and reproduction notes. RSI's positive-gain/zero-loss edge now maps to 100; a frozen-source scan found zero affected target rows, so saved predictions remain comparable.

Recovered raw-to-label/calendar, primary-feature, SEC-event and matched-news construction was executed in an isolated temporary checkout against copied source inputs. The generated tables match the frozen values and missingness; calendar, SEC event tables and GDELT alignment outputs also match byte-for-byte. Floating serialization and primary/SEC-panel column order prevent a blanket byte-identical claim. This is not proof of a full fresh-vendor end-to-end reproduction. GDELT matching processes one archive at a time and retains only company matches. The later enhanced risk/distribution and regime builder is not recoverable in full from the recorded history; supply the frozen panel instead of reconstructing it from guessed formulas.

Notebook 01's obsolete execution output was cleared. Other notebooks intentionally do not embed expensive rerun outputs; canonical probabilities and report tables are stored under [results](../results/).

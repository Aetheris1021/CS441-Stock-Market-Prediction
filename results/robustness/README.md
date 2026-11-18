# Robustness Analysis Outputs

These outputs contain two supplementary checks for the primary daily-direction task.

## Expanding walk-forward validation

Four two-year validation windows are used: 2018–2019, 2020–2021, 2022–2023, and 2024–2025. Each fold trains on all eligible earlier observations using fixed Logistic Regression and XGBoost configurations and compares them with the training-prevalence baseline. F1, F2, and F3 feature sets are evaluated. Training rows are purged if the next-session label would not yet have been realized at the training cutoff. The 2026 held-out test is not used for these folds.

- `walk_forward_validation_metrics.csv`: per-fold, per-ticker metrics.
- `walk_forward_validation_summary.csv`: equal-weight mean metrics across tickers by fold.
- `walk_forward_validation_predictions.csv`: validation probabilities for audit and further analysis.

## Joint date-block bootstrap

`joint_date_block_bootstrap.csv` computes model-minus-baseline log-loss differences from the existing `results/analysis/model_predictions.csv`. It averages losses across all three tickers for each date, then resamples contiguous 20-session blocks of dates jointly across the tickers. It uses 5,000 repetitions and seed 441. Positive differences mean the model has higher (worse) log loss than the baseline. This reanalyzes saved predictions; it does not refit or retune models on 2026 test data.

`robustness_run_metadata.json` records the folds, settings, and current package versions.

## Reproducibility note

The canonical XGBoost predictions were regenerated from scratch with the fixed configuration documented in `notebooks/03_baselines_and_boosted_trees.ipynb`. The previous XGBoost predictions are preserved in `legacy_xgboost_predictions.csv`; the current predictions are in `xgboost_primary_predictions_current.csv`. The current feature-panel hash, package versions, split dates, and parameters are in `xgboost_primary_regeneration_metadata.json`.

The 2024–2025 validation audit now matches the saved canonical predictions exactly for all three feature sets (1,503 rows per feature set, 501 per ticker; zero label mismatches and zero XGBoost probability difference). This verifies that the current pipeline can reproduce the regenerated result in the recorded environment. The older archived run has no environment metadata, so its original discrepancy remains unattributed. The held-out 2026 test was scored using the frozen configuration for reporting and was not used for tuning or model selection.

## Validation reproduction audit

`validation_reproduction_audit.csv` compares the saved canonical validation predictions against a fresh fit using the primary notebook's fixed split and preprocessing. All six Logistic Regression/XGBoost feature-set groups have 1,503 matched rows and zero label mismatches. XGBoost probabilities match exactly; Logistic Regression matches to floating-point precision. The old saved XGBoost rows remain separately available in `legacy_xgboost_predictions.csv`. The 2026 test rows are not included in this validation reproduction audit.

## Repeated XGBoost validation fits

`xgboost_reproducibility_runs.csv` records five fresh fits for each of the three tickers and three feature sets, using the archived fixed train/validation split and current primary XGBoost pipeline. It records validation log loss, run-to-run probability differences, and differences from archived validation predictions. `xgboost_repeat_1_validation_predictions.csv` contains only the first validation run; `xgboost_reproducibility_metadata.json` records exact XGBoost parameters, package versions, and the feature-panel hash. No 2026 test rows are refit or scored.

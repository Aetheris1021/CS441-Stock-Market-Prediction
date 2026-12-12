# Robustness and reproduction evidence

- [Walk-forward predictions](walk_forward_validation_predictions.csv), [per-stock metrics](walk_forward_validation_metrics.csv) and [macro summaries](walk_forward_validation_summary.csv) cover four expanding validation windows: 2018–19, 2020–21, 2022–23 and 2024–25. Training and validation targets must realize before their respective cutoffs; 2026 is excluded.
- [Joint date-block intervals](joint_date_block_bootstrap.csv) compare model-minus-prevalence log loss. They average across stocks by date, then resample contiguous 20-session blocks jointly (5,000 draws, seed 441). Positive values mean worse model loss. [Run metadata](robustness_run_metadata.json) records settings.
- [Primary configuration](xgboost_primary_regeneration_metadata.json) records the frozen model parameters, feature order, versions and original panel hash. Current probabilities live only in [the canonical prediction file](../analysis/model_predictions.csv).
- [Frozen input hashes](frozen_input_hashes.json) identify the exact source data and retained canonical results used in the experiments. Ignored raw data must be obtained separately for a full rebuild.

Use [reproduction instructions](../../REPRODUCIBILITY.md) for execution commands and the distinction between results replay, frozen-source reconstruction and model retraining. Obsolete repair/repeatability snapshots are recoverable through Git history rather than retained as competing results.

# Current Experimental Results Summary

This is a working summary for the final report. It records the current results without claiming that the models achieve a useful trading edge.

## Evaluation design

- Targets: AAPL, MSFT, NVDA.
- Label: `1` when next-session adjusted close is greater than the current adjusted close.
- Train: 2010–2023.
- Validation: 2024–2025.
- Held-out test: 2026-01-01 through 2026-11-16.
- Test rows: 220 per ticker.
- After purging labels that resolve beyond a split cutoff: 501 validation rows per ticker (1,503 total); 10,563 training rows total.
- Primary probability metric: log loss.
- Additional metrics: Brier score, accuracy, F1, ROC-AUC.
- Baseline comparison: constant probability equal to the training positive prevalence.
- Uncertainty: 20-session moving-block bootstrap of paired log-loss differences; the same date blocks are sampled jointly across all three tickers.

## Current aggregate results

Primary model metrics below are macro-averages of per-ticker metrics across AAPL, MSFT, and NVDA. ROC-AUC is computed separately per ticker before averaging. The ensemble row reports pooled metrics across all ticker-day predictions; its ROC-AUC uses pooled predictions and is not directly comparable to the macro-averaged per-ticker ROC-AUC values in the other rows.

| Split | Feature set | Model | Log loss | Brier | Accuracy | ROC-AUC |
|---|---|---|---:|---:|---:|---:|
| Validation | F1 technical | XGBoost | 0.7018 | 0.2541 | 0.5176 | 0.4996 |
| Validation | F2 technical + market | Logistic Regression | 0.7094 | 0.2576 | 0.5043 | 0.5025 |
| Validation | F3 + earnings | XGBoost | 0.6995 | 0.2530 | 0.5143 | 0.5096 |
| Test | F1 technical | XGBoost | 0.6927 | 0.2496 | 0.5409 | 0.5663 |
| Test | F2 technical + market | XGBoost | 0.7016 | 0.2538 | 0.5212 | 0.5452 |
| Test | F3 + earnings | XGBoost | 0.7061 | 0.2561 | 0.5061 | 0.5202 |
| Validation | F1 technical | Small LSTM | 0.6982 | 0.2525 | 0.5077 | 0.4979 |
| Validation | F1 technical | Small GRU | 0.6918 | 0.2493 | 0.5276 | 0.4981 |
| Test | F1 technical | Small LSTM | 0.6945 | 0.2507 | 0.5076 | 0.5104 |
| Test | F1 technical | Small GRU | 0.7015 | 0.2541 | 0.4924 | 0.4860 |
| Test | F1 XGBoost + LSTM equal blend | Ensemble | 0.6890 | 0.2479 | 0.5515 | 0.5580 |

## Interpretation

1. No model and feature set shows a stable improvement over the constant-probability baseline.
2. The primary per-stock models have validation log loss above the constant baseline. The pooled XGBoost model is a small exception on validation (0.6880 vs. 0.6900), but its test log loss is 0.6999, worse than the test baseline (0.6942); it does not show a reliable out-of-sample gain.
3. Test performance is mixed by ticker and feature set. The best aggregate test result among the current tabular models is F1 XGBoost, with mean accuracy 0.5409 and mean log loss 0.6927, but this is not a statistically established improvement.
4. The current results do not support a 65% accuracy claim.
5. Adding market context or earnings does not consistently improve the models.
6. The representative-date GDELT news ablation contains 62 matched ticker-session rows across 21 dates from 2015–2025. It remains too sparse for a full daily news model.
7. The small LSTM and GRU are unstable across stocks and splits. LSTM has average sequence-model test log loss 0.6945 versus 0.7015 for GRU; this comparison is not sufficient to establish a reliable advantage.
8. The equal-weight XGBoost/LSTM blend has the best current test log loss (0.6890), but its validation log loss (0.6968) remains worse than the constant baseline (0.6900). It should therefore be reported as exploratory rather than selected as a proven final model.


## Point-in-time and cutoff audit

- Earnings alignment follows the after-close prediction cutoff: pre-market releases map to that trading session; post-market releases map to the next trading session. Missing or unrecognized report times are delayed one session. Reports before the market calendar begins are excluded rather than assigned to 2010-01-04.
- Of 357 source earnings records, 153 pre-2010 reports are excluded, 203 reports map to the calendar, and all 203 earnings rows match both the primary and enhanced feature panels. No post-market event is assigned to its report date. Alpha Vantage does not provide point-in-time historical vintages in these exports, so later vendor revisions to reported surprise/estimate values cannot be ruled out; F3 remains an ablation rather than the strongest primary result.
- The frozen test cutoff is 2026-11-16. Each ticker has 220 labeled test rows, all verified against its next observed session on 2026-11-17; there are zero label mismatches. The final cutoff label is 0 for AAPL, MSFT, and NVDA.
- Split-boundary audit: six rows were purged from the primary eligible data: the 2023-12-29 label for each ticker resolves on 2024-01-02, after the training cutoff, and the 2025-12-31 label resolves on 2026-01-02, after the validation cutoff. No validation label now crosses into the test period.
- Audits: `results/final_audit/earnings_point_in_time_summary.csv`, `earnings_point_in_time_detail.csv`, and `test_cutoff_label_verification.csv`.

| Ticker | Final test label date | Next observed session | Labels verified | Mismatches |
|---|---|---|---:|---:|
| AAPL | 2026-11-16 | 2026-11-17 | 220 | 0 |
| MSFT | 2026-11-16 | 2026-11-17 | 220 | 0 |
| NVDA | 2026-11-16 | 2026-11-17 | 220 | 0 |

## Bootstrap conclusion

The joint date-block bootstrap shows positive XGBoost-minus-baseline log-loss differences on validation, with 95% intervals above zero for F1, F2, and F3. Positive differences mean worse loss than the baseline. On the held-out test, all three XGBoost intervals cross zero; the results do not establish a reliable test-set improvement. The F2 Logistic Regression test interval is above zero, indicating worse loss than baseline for that configuration.

These conclusions are conditional on the current feature definitions and fixed hyperparameters. They are not evidence that no model could ever perform better; they are evidence that the current models do not demonstrate a reliable advantage.

## Additional completed robustness analyses

- Per-ticker test audit: XGBoost F1 test log loss is 0.6728 for AAPL, 0.7051 for MSFT, and 0.7001 for NVDA.
- Volatility-regime audit: XGBoost test log loss is 0.6922 in the high-volatility regime and 0.6930 in the low-volatility regime; this difference is descriptive only.
- Validation-fitted Platt calibration improves MSFT and NVDA probability metrics but worsens AAPL, so raw XGBoost probabilities remain the primary result.
- SEC official-event features do not improve all three tickers consistently and remain a secondary robustness ablation.
- GDELT news is evaluated only on matched representative dates and is not treated as full-history news predictability.
- Enhanced feature ablation: adding strict earnings alignment, gap/ATR/abnormal-volume/rolling-beta features, XLK/SOXX sector context, and selected drawdown, downside-risk, distribution, volume-momentum, relative-return, and correlation features does not produce a reliable test improvement. XGBoost mean log loss is 0.6991/0.7072 for F5 validation/test; adding IWM, HYG, and Treasury-yield regime features as F6 gives 0.7004/0.7104. Logistic Regression worsens on the expanded test sets. F3 is retained as an earnings ablation, not promoted as the primary specification; F1 remains the simpler daily tabular reference. The enhanced panels are secondary robustness analyses.
- Rolling validation and joint uncertainty: four expanding folds (train through 2017/2019/2021/2023, validate on the following two years) were evaluated for F1/F2/F3 Logistic Regression and XGBoost. Training rows whose next-session label was not realized by the fold cutoff were purged; 2026 remained excluded. No model-feature combination beat the training-prevalence baseline in mean log loss in any fold. The F3 XGBoost fold log losses were 0.7100, 0.7025, 0.7073, and 0.6993, versus fold baselines 0.6908, 0.6900, 0.6930, and 0.6900. A 5,000-repetition, 20-session moving-block bootstrap now resamples dates jointly across all three stocks. For XGBoost, validation loss differences versus baseline are positive with intervals above zero for F1/F2/F3; all three 2026 test intervals cross zero. This supports weak validation performance without establishing a statistically credible test-set difference.
- Reproducibility audit: primary Logistic Regression/XGBoost and downstream results were regenerated with the purged split. Fresh validation refits match the 1,503 saved rows per feature set exactly (501 per ticker; zero probability difference and zero label mismatches); five repeated XGBoost fits per ticker/feature set also match exactly. The prior XGBoost rows remain archived at `results/robustness/legacy_xgboost_predictions.csv`. This establishes reproducibility of the regenerated run, not provenance of the historical run. Package versions, feature-panel hash, and fixed parameters are recorded in `results/robustness/xgboost_primary_regeneration_metadata.json`.
- Signal diagnostics: the label audit finds zero mismatches between the panel's next-session labels and labels reconstructed from the raw adjusted-close series. Default XGBoost has a clear train-to-validation generalization gap. A small validation-only tuning grid selects `max_depth=2`, `learning_rate=0.03`, and `reg_lambda=1.0`; its mean test log loss is 0.6974, but validation performance remains near the constant-probability baseline, so it is exploratory rather than a new primary model. The pooled F3 XGBoost model has test log loss 0.6999 and does not improve the primary conclusion.
- Supplementary horizons: the same F3 XGBoost setup has mean test log loss 0.7298 for a 3-session target and 0.7332 for a 5-session target. These horizon comparisons are descriptive, use fewer realized test rows for the longer horizons, and do not replace the primary next-session target.

## Remaining submission work

- Include the small regularized LSTM and GRU comparisons and explain their limited benefit because daily samples and news coverage are constrained.
- Treat the sequence models as comparison models rather than preferred final approaches.
- Add final per-stock, regime, calibration, news, and SEC tables to the report.
- Add actual acknowledgements and group contributions; the repository URL and data description are now in `FINAL_REPORT_OUTLINE.md`.
- Keep the final video human-created and within 5–6 minutes.
- Explain why the enhanced feature set was tested but not promoted to the primary model, and include its validation/test comparison if space permits.

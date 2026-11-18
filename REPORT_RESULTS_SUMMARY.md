# Current Experimental Results Summary

This is a working summary for the final report. It records the current results without claiming that the models achieve a useful trading edge.

## Evaluation design

- Targets: AAPL, MSFT, NVDA.
- Label: `1` when next-session adjusted close is greater than the current adjusted close.
- Train: 2010–2023.
- Validation: 2024–2025.
- Held-out test: 2026-01-01 through 2026-11-16.
- Test rows: 220 per ticker.
- Primary probability metric: log loss.
- Additional metrics: Brier score, accuracy, F1, ROC-AUC.
- Baseline comparison: constant probability equal to the training positive prevalence.
- Uncertainty: 20-session moving-block bootstrap of paired log-loss differences; the same date blocks are sampled jointly across all three tickers.

## Current aggregate results

Primary model metrics below are macro-averages of per-ticker metrics across AAPL, MSFT, and NVDA. ROC-AUC is computed separately per ticker before averaging. The ensemble row reports pooled metrics across all ticker-day predictions; its ROC-AUC uses pooled predictions and is not directly comparable to the macro-averaged per-ticker ROC-AUC values in the other rows.

| Split | Feature set | Model | Log loss | Brier | Accuracy | ROC-AUC |
|---|---|---|---:|---:|---:|---:|
| Validation | F1 technical | XGBoost | 0.7035 | 0.2549 | 0.5120 | 0.4973 |
| Validation | F2 technical + market | Logistic Regression | 0.7095 | 0.2576 | 0.5073 | 0.5026 |
| Validation | F3 + earnings | XGBoost | 0.7001 | 0.2533 | 0.5146 | 0.5083 |
| Test | F1 technical | XGBoost | 0.6893 | 0.2481 | 0.5530 | 0.5745 |
| Test | F2 technical + market | XGBoost | 0.7017 | 0.2539 | 0.5379 | 0.5512 |
| Test | F3 + earnings | XGBoost | 0.7059 | 0.2559 | 0.5152 | 0.5303 |
| Validation | F1 technical | Small LSTM | 0.6948 | 0.2509 | 0.5060 | 0.4933 |
| Validation | F1 technical | Small GRU | 0.6975 | 0.2521 | 0.4907 | 0.4863 |
| Test | F1 technical | Small LSTM | 0.6980 | 0.2522 | 0.5182 | 0.5169 |
| Test | F1 technical | Small GRU | 0.6906 | 0.2487 | 0.5242 | 0.5454 |
| Test | F1 XGBoost + GRU equal blend | Ensemble | 0.6860 | 0.2465 | 0.5621 | 0.5732 |

## Interpretation

1. No model and feature set shows a stable improvement over the constant-probability baseline.
2. Validation mean log loss is worse than the baseline for all current model configurations.
3. Test performance is mixed by ticker and feature set. The best aggregate test result among the current tabular models is F1 XGBoost, with mean accuracy 0.5530 and mean log loss 0.6893, but this is not a statistically established improvement.
4. The current results do not support a 65% accuracy claim.
5. Adding market context or earnings does not consistently improve the models.
6. The representative-date GDELT news ablation contains 62 matched ticker-session rows across 21 dates from 2015–2025. It remains too sparse for a full daily news model.
7. The small LSTM and GRU are unstable across stocks and splits. The GRU has the best current average sequence-model test log loss (0.6906), but this single comparison is not sufficient to establish a reliable advantage.
8. The equal-weight XGBoost/GRU blend has the best current test log loss (0.6860), but its validation log loss (0.6978) remains worse than the constant baseline (about 0.6900). It should therefore be reported as exploratory rather than selected as a proven final model.


## Point-in-time and cutoff audit

- Earnings alignment follows the after-close prediction cutoff: pre-market releases map to that trading session; post-market releases map to the next trading session. Missing or unrecognized report times are delayed one session. Reports before the market calendar begins are excluded rather than assigned to 2010-01-04.
- Of 357 source earnings records, 153 pre-2010 reports are excluded, 203 reports map to the calendar, and all 203 earnings rows match both the primary and enhanced feature panels. No post-market event is assigned to its report date. Alpha Vantage does not provide point-in-time historical vintages in these exports, so later vendor revisions to reported surprise/estimate values cannot be ruled out; F3 remains an ablation rather than the strongest primary result.
- The frozen test cutoff is 2026-11-16. Each ticker has 220 labeled test rows, all verified against its next observed session on 2026-11-17; there are zero label mismatches. The final cutoff label is 0 for AAPL, MSFT, and NVDA.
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

- Per-ticker test audit: XGBoost F1 test log loss is 0.6708 for AAPL, 0.7014 for MSFT, and 0.6956 for NVDA.
- Volatility-regime audit: XGBoost test log loss is 0.6930 in the high-volatility regime and 0.6959 in the low-volatility regime; this difference is descriptive only.
- Validation-fitted Platt calibration improves MSFT and NVDA probability metrics but worsens AAPL, so raw XGBoost probabilities remain the primary result.
- SEC official-event features do not improve all three tickers consistently and remain a secondary robustness ablation.
- GDELT news is evaluated only on matched representative dates and is not treated as full-history news predictability.
- Enhanced feature ablation: adding strict earnings alignment, gap/ATR/abnormal-volume/rolling-beta features, XLK/SOXX sector context, and selected drawdown, downside-risk, distribution, volume-momentum, relative-return, and correlation features does not produce a reliable test improvement. For XGBoost, mean log loss changes from 0.7001 to 0.6987 on validation and from 0.7059 to 0.7068 on test. Adding IWM, HYG, and 10-year Treasury-yield regime features as F6 changes XGBoost log loss to 0.7013 on validation and 0.7068 on test, while test accuracy is 0.4955. Logistic Regression also worsens on the expanded sets. F3 is retained as an earnings ablation, not promoted as the primary specification; F1 remains the simpler daily tabular reference. The enhanced panels are secondary robustness analyses.
- Rolling validation and joint uncertainty: four expanding folds (train through 2017/2019/2021/2023, validate on the following two years) were evaluated for F1/F2/F3 Logistic Regression and XGBoost. Training rows whose next-session label was not realized by the fold cutoff were purged; 2026 remained excluded. No model-feature combination beat the training-prevalence baseline in mean log loss in any fold. The F3 XGBoost fold log losses were 0.7100, 0.7025, 0.7073, and 0.6993, versus fold baselines 0.6908, 0.6900, 0.6930, and 0.6900. A 5,000-repetition, 20-session moving-block bootstrap now resamples dates jointly across all three stocks. For XGBoost, validation loss differences versus baseline are positive with intervals above zero for F1/F2/F3; all three 2026 test intervals cross zero. This supports weak validation performance without establishing a statistically credible test-set difference.
- Reproducibility audit: the primary XGBoost predictions have now been regenerated from scratch using fixed features, split boundaries, preprocessing, random seed, and parameters. Fresh 2024–2025 validation refits match all 1,506 saved rows per feature set exactly (zero probability difference and zero label mismatches); the fixed model was also repeated five times per ticker/feature set with identical predictions in the current environment. The new canonical predictions replace the old XGBoost rows in the primary results, while the prior rows are retained in `results/robustness/legacy_xgboost_predictions.csv`. The older file’s original runtime remains unknown, so this establishes reproducibility of the regenerated result, not provenance of the historical run. Exact current package versions, feature-panel hash, and fixed parameters are recorded in `results/robustness/xgboost_primary_regeneration_metadata.json`.
- Signal diagnostics: the label audit finds zero mismatches between the panel's next-session labels and labels reconstructed from the raw adjusted-close series. Default XGBoost has mean training log loss 0.6101 versus 0.7005 on validation, indicating a substantial generalization gap rather than a simple lack of model capacity. A small validation-only tuning grid selects `max_depth=2`, `learning_rate=0.03`, and `reg_lambda=1.0`; its mean test log loss is 0.6971, but validation performance remains near the constant-probability baseline, so it is exploratory rather than a new primary model. The pooled F3 XGBoost model has test log loss 0.6993 and does not improve the primary conclusion.
- Supplementary horizons: the same F3 XGBoost setup has mean test log loss 0.7287 for a 3-session target and 0.7331 for a 5-session target. These horizon comparisons are descriptive, use fewer realized test rows for the longer horizons, and do not replace the primary next-session target.

## Remaining submission work

- Include the small regularized LSTM and GRU comparisons and explain their limited benefit because daily samples and news coverage are constrained.
- Treat the sequence models as comparison models rather than preferred final approaches.
- Add final per-stock, regime, calibration, news, and SEC tables to the report.
- Add actual acknowledgements and group contributions; the repository URL and data description are now in `FINAL_REPORT_OUTLINE.md`.
- Keep the final video human-created and within 5–6 minutes.
- Explain why the enhanced feature set was tested but not promoted to the primary model, and include its validation/test comparison if space permits.

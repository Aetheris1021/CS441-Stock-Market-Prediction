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
- Uncertainty: 20-day block bootstrap of paired per-row log-loss differences.

## Current aggregate results

Mean metrics across the three target stocks:

| Split | Feature set | Model | Log loss | Brier | Accuracy | ROC-AUC |
|---|---|---|---:|---:|---:|---:|
| Validation | F1 technical | XGBoost | 0.7009 | 0.2536 | 0.5126 | 0.5049 |
| Validation | F2 technical + market | Logistic Regression | 0.7095 | 0.2576 | 0.5073 | 0.5026 |
| Validation | F3 + earnings | XGBoost | 0.7020 | 0.2541 | 0.5173 | 0.5064 |
| Test | F1 technical | XGBoost | 0.6946 | 0.2506 | 0.5500 | 0.5665 |
| Test | F2 technical + market | XGBoost | 0.6999 | 0.2529 | 0.5485 | 0.5637 |
| Test | F3 + earnings | XGBoost | 0.6985 | 0.2524 | 0.5227 | 0.5514 |
| Validation | F1 technical | Small LSTM | 0.6948 | 0.2509 | 0.5060 | 0.4933 |
| Validation | F1 technical | Small GRU | 0.6975 | 0.2521 | 0.4907 | 0.4863 |
| Test | F1 technical | Small LSTM | 0.6980 | 0.2522 | 0.5182 | 0.5169 |
| Test | F1 technical | Small GRU | 0.6906 | 0.2487 | 0.5242 | 0.5454 |
| Test | F1 XGBoost + GRU equal blend | Ensemble | 0.6872 | 0.2471 | 0.5561 | 0.5647 |

## Interpretation

1. No model and feature set shows a stable improvement over the constant-probability baseline.
2. Validation mean log loss is worse than the baseline for all current model configurations.
3. Test performance is mixed by ticker and feature set. The best aggregate test result among the current tabular models is F1 XGBoost, with mean accuracy 0.5500 and mean log loss 0.6946, but this is not a statistically established improvement.
4. The current results do not support a 65% accuracy claim.
5. Adding market context or earnings does not consistently improve the models.
6. The representative-date GDELT news ablation contains 62 matched ticker-session rows across 21 dates from 2015–2025. It remains too sparse for a full daily news model.
7. The small LSTM and GRU are unstable across stocks and splits. The GRU has the best current average sequence-model test log loss (0.6906), but this single comparison is not sufficient to establish a reliable advantage.
8. The equal-weight XGBoost/GRU blend has the best current test log loss (0.6872), but its validation log loss (0.6961) remains worse than the constant baseline (about 0.6900). It should therefore be reported as exploratory rather than selected as a proven final model.

## Bootstrap conclusion

For validation, XGBoost model-minus-baseline log-loss differences are positive on average, with intervals close to or crossing zero under the current block bootstrap. This does not establish a reliable improvement over the constant baseline.

For the held-out test, all aggregate bootstrap intervals cross zero. The current data therefore do not support a statistically credible improvement over the constant baseline.

These conclusions are conditional on the current feature definitions and fixed hyperparameters. They are not evidence that no model could ever perform better; they are evidence that the current models do not demonstrate a reliable advantage.

## Additional completed robustness analyses

- Per-ticker test audit: XGBoost F1 test log loss is 0.6775 for AAPL, 0.7046 for MSFT, and 0.7015 for NVDA.
- Volatility-regime audit: XGBoost test log loss is 0.6930 in the high-volatility regime and 0.6959 in the low-volatility regime; this difference is descriptive only.
- Validation-fitted Platt calibration improves MSFT and NVDA probability metrics but worsens AAPL, so raw XGBoost probabilities remain the primary result.
- SEC official-event features do not improve all three tickers consistently and remain a secondary robustness ablation.
- GDELT news is evaluated only on matched representative dates and is not treated as full-history news predictability.
- Enhanced feature ablation: adding strict earnings alignment, gap/ATR/abnormal-volume/rolling-beta features, XLK/SOXX sector context, and selected drawdown, downside-risk, distribution, volume-momentum, relative-return, and correlation features does not produce a reliable test improvement. For XGBoost, mean log loss changes from 0.7004 to 0.6987 on validation and from 0.7066 to 0.7068 on test. Adding IWM, HYG, and 10-year Treasury-yield regime features as F6 changes XGBoost log loss to 0.7013 on validation and 0.7068 on test, while test accuracy falls to 0.4955. Logistic Regression also worsens on the expanded sets. Therefore F3 remains the primary specification and the enhanced panels are secondary robustness analyses.
- Signal diagnostics: the label audit finds zero mismatches between the panel's next-session labels and labels reconstructed from the raw adjusted-close series. Default XGBoost has mean training log loss 0.6103 versus 0.7004 on validation, indicating a substantial generalization gap rather than a simple lack of model capacity. A small validation-only tuning grid selects `max_depth=2`, `learning_rate=0.03`, and `reg_lambda=1.0`; its mean test log loss is 0.6971, but validation performance remains near the constant-probability baseline, so it is exploratory rather than a new primary model. The pooled XGBoost model has test log loss 0.7033 and does not improve the primary conclusion.
- Supplementary horizons: the same F3 XGBoost setup has mean test log loss 0.7287 for a 3-session target and 0.7331 for a 5-session target. These horizon comparisons are descriptive, use fewer realized test rows for the longer horizons, and do not replace the primary next-session target.

## Remaining submission work

- Include the small regularized LSTM and GRU comparisons and explain their limited benefit because daily samples and news coverage are constrained.
- Treat the sequence models as comparison models rather than preferred final approaches.
- Add final per-stock, regime, calibration, news, and SEC tables to the report.
- Document group contributions, acknowledgements, code link, and data description.
- Keep the final video human-created and within 5–6 minutes.
- Explain why the enhanced feature set was tested but not promoted to the primary model, and include its validation/test comparison if space permits.

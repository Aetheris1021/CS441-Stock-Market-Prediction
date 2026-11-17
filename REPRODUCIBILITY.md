# Reproducibility and Final Analysis Notes

## Environment

- Python environment: `~/venvs/ml`
- Notebook kernel: `Python (ML)`
- Target tickers: `AAPL`, `MSFT`, `NVDA`
- Market context: `SPY`, `QQQ`, `TLT`, `^VIX`; optional sector context: `XLK`, `SOXX`
- Random seed used in model notebooks: `441`

## Evaluation design

- Label: `1` when the next observed trading session's adjusted close is greater than the current adjusted close.
- Primary train period: 2010–2023.
- Primary validation period: 2024–2025.
- Primary held-out test period: 2026-01-01 through 2026-11-16.
- Primary probability metric: log loss.
- Secondary metrics: Brier score, accuracy, F1, ROC-AUC where both classes are present.
- Test rows in the primary panel: 220 per ticker.

## Suggested execution order

1. `03_market_data_and_labels.ipynb`
2. `04_feature_engineering.ipynb`
3. `21_feature_enhancement.ipynb` (optional enhanced-panel audit; requires local `XLK.csv` and `SOXX.csv`)
4. `22_enhanced_feature_ablation.ipynb`
5. `05_splits_and_baselines.ipynb`
6. `06_logistic_and_boosted_trees.ipynb`
7. `07_calibration_and_significance.ipynb`
8. `08_lstm_baseline_comparison.ipynb`
9. `09_ensemble_comparison.ipynb`
10. `10_pooled_model_comparison.ipynb`
11. `19_final_model_audit.ipynb`
12. `20_probability_calibration.ipynb`

News and official-event feasibility notebooks are separate from the primary panel:

- `11_historical_news_and_sec_feasibility.ipynb`
- `12_cross_year_gdelt_analysis.ipynb`
- `15_news_matched_date_feature_table.ipynb`
- `16_representative_gdelt_coverage.ipynb`
- `17_news_ablation_exploratory.ipynb`
- `18_sec_event_ablation.ipynb`

## Important limitations

- GDELT GKG 2.1 news begins later than the 2010 market panel and has sparse, uneven ticker matching.
- The news ablation uses representative dates rather than a complete daily historical news panel.
- 2020 GDELT archive availability is incomplete and is recorded as missing, not as zero news.
- SEC event coverage begins later for MSFT and NVDA than for AAPL.
- Calibration is fit on validation predictions only; raw probabilities remain the primary result unless a calibrated choice is justified without test tuning.
- Weak or negative model results are valid outcomes and should be reported without a fixed accuracy claim.
- `21_feature_enhancement.ipynb` writes `data/processed/feature_panel_enhanced.csv` separately; the frozen primary panel and reported primary results are not silently replaced.

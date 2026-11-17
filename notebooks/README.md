# Notebook Guide

## Core pipeline

- `01_data_feasibility.ipynb`: initial Alpha Vantage and GDELT feasibility checks.
- `02_news_point_in_time_alignment.ipynb`: causal news-date alignment.
- `03_market_data_and_labels.ipynb`: market data validation and next-session labels.
- `04_feature_engineering.ipynb`: technical, market, earnings, and sparse-news feature panel.
- `05_splits_and_baselines.ipynb`: chronological splits and trivial baselines.
- `06_logistic_and_boosted_trees.ipynb`: Logistic Regression and XGBoost.
- `07_calibration_and_significance.ipynb`: calibration and block-bootstrap analysis.
- `08_lstm_baseline_comparison.ipynb`: small LSTM and GRU comparisons.
- `09_ensemble_comparison.ipynb`: exploratory probability blending.
- `10_pooled_model_comparison.ipynb`: optional pooled-stock comparison.

## Historical coverage and robustness

- `11_historical_news_and_sec_feasibility.ipynb`: historical news and official-event source feasibility.
- `12_cross_year_gdelt_analysis.ipynb`: cross-year GDELT coverage, overlap, and Tone analysis.
- `13_gdelt_false_positive_review.ipynb`: false-positive triage and manual review sample.
- `14_sec_point_in_time_alignment.ipynb`: SEC filing availability alignment.
- `15_news_matched_date_feature_table.ipynb`: matched-date news feature construction.
- `16_representative_gdelt_coverage.ipynb`: representative archive coverage checks.
- `17_news_ablation_exploratory.ipynb`: limited matched-date news ablation.
- `18_sec_event_ablation.ipynb`: SEC official-event ablation.
- `19_final_model_audit.ipynb`: split, per-ticker, regime, and calibration audit.
- `20_probability_calibration.ipynb`: validation-fitted probability calibration.
- `21_feature_enhancement.ipynb`: strict earnings timing, risk/volume features, and XLK/SOXX sector context.
- `22_enhanced_feature_ablation.ipynb`: comparison of the frozen F3 panel with enhanced F5 features.

The numbered sequence is intentional: `12` is now the cross-year GDELT analysis notebook; the former planning-only notebook was removed.

# Notebook Guide

## Notebook map

- `01_data_feasibility.ipynb`: Alpha Vantage earnings and GDELT source feasibility.
- `02_market_data_and_features.ipynb`: market validation, next-session labels, technical/market features, and point-in-time earnings.
- `03_baselines_and_boosted_trees.ipynb`: chronological baseline, Logistic Regression, and XGBoost comparisons.
- `04_sequence_ensemble_and_pooled.ipynb`: LSTM/GRU, blending, and optional pooled-stock experiments.
- `05_evaluation_and_diagnostics.ipynb`: calibration, expanding walk-forward validation, joint date-block uncertainty, final audit, and signal diagnostics.
- `06_feature_extension_and_ablation.ipynb`: optional risk, sector, relative, and market-regime features plus ablation.
- `07_news_analysis.ipynb`: point-in-time alignment, cross-year coverage, false-positive review, matched-date features, and limited news ablation.
- `08_sec_analysis.ipynb`: SEC filing alignment and official-event ablation.

Each consolidated notebook preserves section headings from the former standalone notebooks. The primary workflow is `02` → `03` → `04` → `05`; `06`–`08` are supplementary analyses.

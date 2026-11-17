# CS 441 Stock Market Prediction

This project is a proof-of-concept machine-learning application for estimating the probability that AAPL, MSFT, or NVDA will increase on the next trading session.

## Project layout

- `notebooks/`: reproducible data, feature, model, news, SEC, and robustness analyses. See [`notebooks/README.md`](notebooks/README.md).
- `src/`: reusable GDELT, SEC EDGAR, and trading-calendar utilities.
- `results/report/`: report-ready tables.
- `results/`: intermediate model, news, SEC, calibration, and audit outputs.
- `data/raw/` and `data/processed/`: locally collected/generated data; excluded from Git because of size and credentials/privacy concerns.

## Main workflow

1. Run `03_market_data_and_labels.ipynb` and `04_feature_engineering.ipynb`.
2. Run `05_splits_and_baselines.ipynb` through `10_pooled_model_comparison.ipynb` for the primary model experiments.
3. Run `19_final_model_audit.ipynb` and `20_probability_calibration.ipynb` for final checks.
4. Use `21_feature_enhancement.ipynb` and `22_enhanced_feature_ablation.ipynb` only for the optional enhanced-feature robustness analysis.

Historical news and official-event feasibility work is documented in notebooks `01–02` and `11–18`.

## Evaluation design

- Targets: AAPL, MSFT, NVDA.
- Label: next-session adjusted-close direction.
- Train: 2010–2023; validation: 2024–2025; held-out test: 2026-01-01 through 2026-11-16.
- Primary metric: log loss; secondary metrics include Brier score, accuracy, F1, ROC-AUC, and calibration.
- The primary comparison includes a prevalence baseline, Logistic Regression, XGBoost, and small LSTM/GRU sequence models.

## Data sources and limitations

Market data is collected from Yahoo Finance; earnings are collected from Alpha Vantage; official filing events use SEC EDGAR; historical news feasibility uses GDELT GKG archives. GDELT news matching is sparse and noisy, so news is reported as a limited matched-date ablation rather than as a complete daily historical feature.

See [`REPRODUCIBILITY.md`](REPRODUCIBILITY.md), [`REPORT_RESULTS_SUMMARY.md`](REPORT_RESULTS_SUMMARY.md), and [`FINAL_REPORT_OUTLINE.md`](FINAL_REPORT_OUTLINE.md) for the current results and limitations.

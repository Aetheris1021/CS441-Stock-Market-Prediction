# CS 441 Stock Market Prediction

This project is a proof-of-concept machine-learning application for estimating the probability that AAPL, MSFT, or NVDA will increase on the next trading session.

## Project layout

- `notebooks/`: reproducible data, feature, model, news, SEC, and robustness analyses. See [`notebooks/README.md`](notebooks/README.md).
- `src/`: reusable GDELT, SEC EDGAR, trading-calendar, purged-split, model-regeneration, and signal-diagnostic utilities.
- `results/report/`: report-ready tables.
- `results/`: intermediate model, news, SEC, calibration, and audit outputs.
- `data/raw/` and `data/processed/`: locally collected/generated data; excluded from Git because of size and credentials/privacy concerns.

## Main workflow

1. Use `01_data_feasibility.ipynb` to inspect market/earnings/news sources and coverage.
2. Run `02_market_data_and_features.ipynb` to build adjusted-close labels and the feature panel.
3. Run `03_baselines_and_boosted_trees.ipynb` for the chronological baseline and tabular comparisons.
4. Use `04_sequence_ensemble_and_pooled.ipynb` for the secondary model comparisons.
5. Run `05_evaluation_and_diagnostics.ipynb` for calibration, uncertainty, audits, and signal diagnostics.
6. Use `06_feature_extension_and_ablation.ipynb` for optional feature robustness tests; `07_news_analysis.ipynb` and `08_sec_analysis.ipynb` contain supplementary data-source analyses.

## Evaluation design

- Targets: AAPL, MSFT, NVDA.
- Label: next-session adjusted-close direction.
- Train: 2010–2023; validation: 2024–2025; held-out test: 2026-01-01 through 2026-11-16.
- Labels that resolve beyond a train/validation cutoff are excluded from that split; see `results/final_audit/split_boundary_purge.csv`.
- Primary metric: log loss; secondary metrics include Brier score, accuracy, F1, ROC-AUC, and calibration.
- The primary comparison includes a prevalence baseline, Logistic Regression, XGBoost, and small LSTM/GRU sequence models.

## Data sources and limitations

Market data is collected from Yahoo Finance; earnings are collected from Alpha Vantage; official filing events use SEC EDGAR; historical news feasibility uses GDELT GKG archives. GDELT news matching is sparse and noisy, so news is reported as a limited matched-date ablation rather than as a complete daily historical feature.

See [`REPRODUCIBILITY.md`](REPRODUCIBILITY.md), [`REPORT_RESULTS_SUMMARY.md`](REPORT_RESULTS_SUMMARY.md), and [`FINAL_REPORT_OUTLINE.md`](FINAL_REPORT_OUTLINE.md) for the current results and limitations.

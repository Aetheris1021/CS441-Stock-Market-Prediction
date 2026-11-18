# Reproducibility and Final Analysis Notes

## Environment

- Python environment: `~/venvs/ml`
- Notebook kernel: `Python (ML)`
- Target tickers: `AAPL`, `MSFT`, `NVDA`
- Market context: `SPY`, `QQQ`, `TLT`, `^VIX`; optional sector context: `XLK`, `SOXX`; optional regime context: `IWM`, `HYG`, `^TNX`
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

1. `02_market_data_and_features.ipynb`
2. `03_baselines_and_boosted_trees.ipynb`
3. `04_sequence_ensemble_and_pooled.ipynb` (secondary comparisons)
4. `05_evaluation_and_diagnostics.ipynb`
5. `06_feature_extension_and_ablation.ipynb` (optional; requires local `XLK.csv`, `SOXX.csv`, `IWM.csv`, `HYG.csv`, and `TNX.csv`)

News and official-event analyses are supplementary and live in `07_news_analysis.ipynb` and `08_sec_analysis.ipynb`.

## Important limitations

- GDELT GKG 2.1 news begins later than the 2010 market panel and has sparse, uneven ticker matching.
- The news ablation uses representative dates rather than a complete daily historical news panel.
- 2020 GDELT archive availability is incomplete and is recorded as missing, not as zero news.
- SEC event coverage begins later for MSFT and NVDA than for AAPL.
- Calibration is fit on validation predictions only; raw probabilities remain the primary result unless a calibrated choice is justified without test tuning.
- Weak or negative model results are valid outcomes and should be reported without a fixed accuracy claim.
- `06_feature_extension_and_ablation.ipynb` writes `data/processed/feature_panel_enhanced.csv` separately; the frozen primary panel and reported primary results are not silently replaced.
- Regime inputs are daily Yahoo Finance series collected locally; `^TNX` is represented by the downloaded local filename `TNX.csv` and contributes yield changes rather than an equity return.
- Signal-diagnostic outputs are saved under `results/signal_diagnostics/`; 3- and 5-session horizon results are supplementary because the primary target remains next-session direction.

# Next-session stock direction: CS 441

A proof-of-concept study of whether historical market information improves the probability that **AAPL, MSFT or NVDA** will rise at the next trading session. The output is a probability, not a price forecast or a trading recommendation.

## Main result

The tested models did not establish a reliable improvement over the constant probability equal to each stock's **training-period positive prevalence**. Primary metric: log loss (lower is better). The table below uses equal-weight means of per-stock metrics on 220 test sessions per stock; it is not 660 independent trials.

| Model, F1 technical inputs | Test log loss | Accuracy |
|---|---:|---:|
| Constant training prevalence | 0.6942 | 0.5015 |
| Logistic Regression | 0.7076 | 0.4894 |
| XGBoost | 0.6927 | 0.5409 |
| Small LSTM | 0.6945 | 0.5076 |
| Small GRU | 0.7015 | 0.4924 |

XGBoost's model-minus-baseline log-loss difference is **−0.00158**, with a paired 20-session date-block 95% interval **[−0.01205, +0.00835]**. Resampling keeps all three stocks together by date. The interval crosses zero: a favorable point estimate is not a demonstrated improvement. See the [primary table](results/report/final_primary_model_table.csv), [uncertainty table](results/robustness/joint_date_block_bootstrap.csv) and [result guide](REPRODUCIBILITY.md#authoritative-inputs).

## Data and experiment

- **Inputs:** Yahoo Finance daily OHLCV; market context from SPY, QQQ, TLT and VIX; Alpha Vantage earnings; supplementary GDELT article metadata and SEC filing events. We construct the labels and evaluation sample, rather than using a prepared ML benchmark.
- **Target:** 1 if the next observed session's adjusted close exceeds today's, otherwise 0. The last raw session has no realized label.
- **Chronology:** train 2010–2023; validation 2024–2025; test 2026-01-01 through **2026-11-16**, realized using prices through Nov 17. Six train/validation boundary labels are purged. Eligible counts are 10,563 / 1,503 / 660.
- **Feature sets:** F1 = 13 stock technical inputs; F2 = 33 inputs with market context; F3 = 36 with earnings. Small LSTM/GRU use F1 sequences of 20 sessions. Imputation/scaling use training rows; model choices and sequence early stopping use validation.
- **Supplementary:** pooled models, probability blends, calibration, extended features and event studies are separate diagnostics, not a single interchangeable leaderboard. News uses only 62 matched ticker-days over 21 historical dates; its exploratory 2025 test has five observations.

## Start here

1. Read the [reproducibility guide](REPRODUCIBILITY.md) for data provenance and authoritative result sources.
2. Replay the saved results without acquiring data or training models:

   ```bash
   # From the repository root, using the project's existing Python environment:
   python src/result_replay.py --check
   # To regenerate derived tables and the reliability figure:
   python src/result_replay.py --replay
   ```

   Replay preserves canonical probabilities. Dependencies, inputs, verification scope and full rebuild instructions are in [Reproducibility](REPRODUCIBILITY.md).
3. Follow the [notebook guide](notebooks/README.md): source preparation → 02 features → 03 tabular models → 04 sequences/pooling → 05 diagnostics. Notebooks 06–08 are supplementary; their data requirements are explicit. Running model notebooks is **not** necessary to inspect the submission.

## Repository map

| Location | Purpose |
|---|---|
| [notebooks/](notebooks/) | Eight readable analyses, including visible ML training and evaluation logic |
| [src/](src/) | Shared alignment/split helpers, fixed-model regeneration, diagnostics and result replay |
| [results/report/](results/report/) | Report-facing derived tables; regenerated from the documented sources |
| [results/](results/) | Canonical saved predictions, source metrics, diagnostics and historical provenance |
| Local data directory | Ignored raw feeds and processed panels; see the [data card and access instructions](REPRODUCIBILITY.md#data-sources-and-access) |

## Interpretation and limitations

This is a **retrospective daily-bar experiment**, not a verified live 16:00 ET system. Earnings categories are aligned conservatively, but vendor snapshots are not historical as-of vintages. Same-day VIX bars may finish after the equity close. The frozen range feature mixes High/Low with adjusted Close, and adjusted-dollar MACD depends on adjustment scale. These known feature limitations are disclosed, not silently changed while retaining old scores.

The three selected technology stocks and one test period do not establish general market predictability or profitability. Later exploratory analyses and correctness reruns are distinguished from frozen primary comparisons. Source coverage, exact replay guarantees and the [executed verification record](results/final_audit/reproduction_verification.json) are documented in [Reproducibility](REPRODUCIBILITY.md).

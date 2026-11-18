# CS 441 Final Project Report Outline

Working draft organized around the grading sections. Replace bracketed placeholders before submission.

## 1. Problem Description

### Goal and motivation

This project studies whether historical market information can improve probabilistic prediction of whether AAPL, MSFT, or NVDA will increase on the next trading session. The goal is not to claim reliable trading profits or a fixed accuracy threshold. The goal is to compare several ML approaches under a strict chronological evaluation design.

### Use case

An individual investor could inspect the predicted probability after the market close as one additional piece of information before a later investment decision. The output is not a trading recommendation. It is a calibrated probability estimate whose usefulness depends on comparison with simple baselines and honest uncertainty reporting.

### ML formulation

For ticker `s` and session `t`, the target is:

`y(s,t) = 1` if adjusted close at the next trading session is greater than adjusted close at `t`; otherwise `0`.

Each model outputs `P(y(s,t)=1)` between 0 and 1. The decision cutoff is after the US market close on session `t`; features must be available by that close. Pre-market earnings are assigned to their report session, post-market releases to the next trading session, and missing or unknown report times are conservatively delayed one session.

## 2. ML Approach

### Models

- Majority-class classifier.
- Constant probability equal to the training positive prevalence.
- Regularized Logistic Regression.
- Gradient-boosted trees using XGBoost.
- Small regularized one-layer LSTM with sequence length 20.

### Feature sets

- F1: target-stock technical features.
- F2: F1 plus SPY, QQQ, TLT, and VIX context.
- F3: F2 plus point-in-time earnings events.
- F4: F3 plus GDELT news aggregates, evaluated only on representative matched dates as an exploratory ablation.
- F5: F3 with strict earnings timing, gap/ATR/abnormal-volume/rolling-beta features, XLK/SOXX sector context, and selected drawdown, downside-risk, distribution, volume-momentum, relative-return, and correlation features; evaluated as a robustness ablation.
- F6: F5 plus IWM, HYG, and 10-year Treasury-yield regime features; evaluated as a final market-regime robustness ablation.

### Training and selection

The chronological split is fixed before model comparison:

- Train: 2010–2023.
- Validation: 2024–2025.
- Test: 2026-01-01 through 2026-11-16.

Imputation, scaling, and sequence preprocessing are fitted from training rows only. Model choices are based on training/validation results. The held-out test period is used for final reporting only. Each stock has 220 test labels through 2026-11-16; all were checked against the next observed adjusted close on 2026-11-17, with zero mismatches.

## 3. Data

### Sources

- Yahoo Finance: daily OHLCV and adjusted prices for target and market-context tickers.
- Alpha Vantage: historical quarterly earnings fields and report-time categories. Historical surprise/estimate values are vendor snapshots, not timestamped point-in-time vintages.
- GDELT GKG 2.1: historical news metadata and general article tone.

### Collection and curation

The project downloads raw sources and constructs its own labels and evaluation rows. For earnings, 153 reports dated before the 2010 market-calendar start are excluded rather than mapped onto the first market session; all 203 remaining in-calendar earnings features match both the primary and enhanced panels exactly. One NVDA post-market report dated 2026-11-17 is after the test cutoff and is excluded from the test feature window. Alpha Vantage does not provide historical vendor vintages here, so report-time alignment is causal by the recorded category but cannot rule out later revisions to old EPS estimates. The project does not use a Kaggle, benchmark, or pre-curated ML test set. GDELT URLs are normalized and deduplicated. Company entities are filtered using `V2Organizations`, with explicit review of `Apple App`, `Apple Daily`, `Apple Store`, and similar false positives.

### Coverage limitations

Market data covers 2010-01-04 through 2026-11-17. Each target ticker has 4,245 trading rows and 4,244 realized labels. Earnings coverage contains 357 records across the three tickers. GDELT representative-date tests cover 21 dates from 2015–2025 and produce 62 matched ticker-session rows; coverage remains sparse and uneven, so F4 is exploratory rather than a full daily news model. SEC EDGAR is used separately as an official-event robustness source.

The primary model panel is daily by **trading session**, not by calendar day: F1/F2/F3 tabular models use each eligible ticker-session from the 2010–2026 panel. A six-row boundary purge removes three 2023-12-29 labels that resolve in 2024 and three 2025-12-31 labels that resolve in 2026. The resulting primary split has 10,563 training rows, 1,503 validation rows (501 per ticker), and 660 held-out test rows (220 per ticker). News is not daily: only 12 ticker-session rows in the main panel have news available, while the separate matched-date news ablation has 62 rows over 21 dates. Earnings and SEC features are event-based and are absent on most sessions.

## 4. Experiments and Analysis

### Metrics

Primary metric: log loss. Additional metrics: Brier score, accuracy, F1, ROC-AUC where both classes are present, and reliability/calibration summaries.

### Report-ready tables and figure

- [Primary model comparison](results/report/final_primary_model_table.csv)
- [Per-ticker held-out test results](results/report/final_per_ticker_test_table.csv)
- [Earnings and market feature ablations](results/report/feature_ablation_summary.csv)
- [Calibration summary](results/report/final_calibration_table.csv)
- [Joint date-block uncertainty intervals](results/robustness/joint_date_block_bootstrap.csv)
- [Validation reliability diagram](results/analysis/validation_reliability.png)

![Validation reliability diagram](results/analysis/validation_reliability.png)

### Current results

The current models do not show a stable improvement over the constant-probability baseline. Mean test results include:

| Model / feature set | Log loss | Accuracy | ROC-AUC |
|---|---:|---:|---:|
| Constant training prevalence | 0.6942 | 0.5015 | 0.5000 |
| Logistic Regression / F1 | 0.7076 | 0.4894 | 0.5049 |
| XGBoost / F1 | 0.6927 | 0.5409 | 0.5663 |
| Small LSTM / F1 | 0.6945 | 0.5076 | 0.5104 |
| Small GRU / F1 | 0.7015 | 0.4924 | 0.4860 |

Values are macro-averages of the per-ticker metrics in `results/report/final_primary_model_table.csv`; ROC-AUC is averaged across tickers, and the held-out test contains 220 rows per ticker. The exploratory equal-weight XGBoost/LSTM blend has pooled test log loss 0.6890 and accuracy 0.5515 (pooled ROC-AUC 0.5580). Its validation log loss (0.6968) is worse than the constant baseline (0.6900), so it is not treated as a selected model. The pooled blend ROC-AUC should not be compared directly with the macro-averaged per-ticker ROC-AUC values in the table.

The best individual ticker result among the primary per-ticker XGBoost models is AAPL with F1 XGBoost, with test log loss 0.6728 and accuracy 0.5773. This is not sufficient evidence of a general advantage.

Additional analyses include per-ticker results, volatility-regime summaries, validation-fitted probability calibration, a matched-date GDELT news ablation, a SEC official-event robustness ablation, and an enhanced-feature ablation. The enhanced feature set produces only a small validation improvement for XGBoost and no test improvement. F1 is the simpler daily tabular reference; F3 is reported as an earnings ablation, with additional caution because historical vendor vintages are unavailable. These analyses do not establish a reliable predictive edge.

### Statistical analysis

Paired 20-session moving-block bootstrap loss differences are computed against the constant baseline, with all three tickers resampled together by calendar date. For XGBoost, validation differences are positive and the intervals are above zero for F1/F2/F3; test intervals cross zero. Four expanding pre-test validation folds also show no F1/F2/F3 Logistic Regression or XGBoost combination beating the prevalence baseline in mean log loss. The current results do not establish a statistically credible test-set improvement.

### Conclusions

The current evidence supports a cautious conclusion: next-session direction is difficult to predict from the available features, and the tested models do not reliably outperform a simple prevalence baseline. The result is useful because it identifies the limits of the proposed application and avoids unsupported performance claims.

## 5. Video Plan

The video must be created manually and remain within 5–6 minutes. Suggested structure:

- 0:00–1:00: problem, motivation, and investor use case.
- 1:00–3:30: ML formulation, data collection, label definition, baselines, and models.
- 3:30–5:00: results, calibration, uncertainty, and limitations.
- 5:00–5:45: final conclusion and what would be needed for improvement.

No AI-generated slides or video should be used.

## Submission checklist

- Code: [GitHub repository](https://github.com/Aetheris1021/CS441-Stock-Market-Prediction) (confirm evaluator access).
- Data description: raw source files are organized under `data/raw/market/`, `data/raw/earnings/`, and the cached GDELT/SEC directories; curated features and next-session labels are in `data/processed/feature_panel.csv`. GDELT coverage is sparse and incomplete as described above.
- Acknowledgements: `[complete with actual acknowledgements]`
- Group members and contributions: `[complete with actual names and contributions]`
- Test cutoff verification: 2026-11-16 labels checked against 2026-11-17 adjusted closes; see `results/final_audit/test_cutoff_label_verification.csv`.

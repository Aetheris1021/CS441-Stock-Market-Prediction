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

Each model outputs `P(y(s,t)=1)` between 0 and 1. Inputs are causal features available by the chosen close-time cutoff.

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

Imputation, scaling, and sequence preprocessing are fitted from training rows only. Model choices are based on training/validation results. The held-out test period is used for final reporting only.

## 3. Data

### Sources

- Yahoo Finance: daily OHLCV and adjusted prices for target and market-context tickers.
- Alpha Vantage: historical quarterly earnings fields and report timing.
- GDELT GKG 2.1: historical news metadata and general article tone.

### Collection and curation

The project downloads raw sources and constructs its own labels and evaluation rows. It does not use a Kaggle, benchmark, or pre-curated ML test set. GDELT URLs are normalized and deduplicated. Company entities are filtered using `V2Organizations`, with explicit review of `Apple App`, `Apple Daily`, `Apple Store`, and similar false positives.

### Coverage limitations

Market data covers 2010-01-04 through 2026-11-17. Each target ticker has 4,245 trading rows and 4,244 realized labels. Earnings coverage contains 357 records across the three tickers. GDELT representative-date tests cover 21 dates from 2015–2025 and produce 62 matched ticker-session rows; coverage remains sparse and uneven, so F4 is exploratory rather than a full daily news model. SEC EDGAR is used separately as an official-event robustness source.

## 4. Experiments and Analysis

### Metrics

Primary metric: log loss. Additional metrics: Brier score, accuracy, F1, ROC-AUC where both classes are present, and reliability/calibration summaries.

### Current results

The current models do not show a stable improvement over the constant-probability baseline. Mean test results include:

| Model / feature set | Log loss | Accuracy | ROC-AUC |
|---|---:|---:|---:|
| Gradient-boosted trees / F1 | 0.6977 | 0.5379 | 0.5639 |
| Logistic Regression / F1 | 0.7079 | 0.4909 | 0.5055 |
| Small LSTM / F1 | 0.6956 | 0.4985 | 0.4999 |
| Constant training prevalence | 0.6942 | 0.5015 | not applicable |

The best individual ticker result among the primary per-ticker XGBoost models is AAPL with F1 XGBoost, with test log loss about 0.6775 and accuracy about 0.5727. This is not sufficient evidence of a general advantage.

Additional analyses include per-ticker results, volatility-regime summaries, validation-fitted probability calibration, a matched-date GDELT news ablation, a SEC official-event robustness ablation, and an enhanced-feature ablation. The enhanced feature set produces only a small validation improvement for XGBoost and no test improvement, so F3 remains primary. These analyses do not establish a reliable predictive edge.

### Statistical analysis

Paired 20-day block bootstrap loss differences are computed against the constant baseline. Validation differences are generally positive, indicating worse loss than the baseline for the current configurations. Test intervals cross zero, so the current results do not establish a statistically credible improvement.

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

- Code link: `[insert GitHub repository URL]`
- Data link or description: `[insert repository data path and source description]`
- Acknowledgements: `[insert]`
- Group members and contributions: `[insert]`
- Final test cutoff and realized-label verification: `[insert final checked date]`

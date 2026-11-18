# CS 441 Final Project — Codex Handoff and Repository Instructions

## Project identity

- Course: UIUC CS 441 Applied Machine Learning, Fall 2026.
- Repository: `CS441-Stock-Market-Prediction`.
- Local repository: `/Users/dinghaoyang/Documents/UIUC/CS441/Final-Project`.
- Deadline: Sunday, December 13, 2026 at 11:59 PM (course timezone).
- Goal: proof-of-concept ML application predicting the **probability of next-trading-day stock price increases**.
- Target tickers: `AAPL`, `MSFT`, `NVDA`. These are individual targets, **not** SPY as the sole prediction target.
- Market-context tickers: `SPY`, `QQQ`, `TLT`, `^VIX`.
- Proposal originally named Logistic Regression and LSTM; instructor feedback recommended a trivial majority-class baseline and gradient-boosted trees, and cautioned about limited daily samples and overfitting.

## Required course constraints

- Final evaluation data must be **collected/curated by the student for this application**, not a ready-made ML benchmark/Kaggle test set. Raw market/filing/news feeds are acceptable inputs if we construct labels and evaluation ourselves.
- Compare approaches quantitatively; report results with tables/plots and discuss statistical significance appropriately.
- Final report must include valid code link, data link or description, acknowledgements, and group contributions.
- Final video is 5–6 minutes; course specification prohibits using AI to generate the video or slides. Do not generate the video/slides.
- Verify the latest local course rubric and instructions before finalizing work. No late days.
- Avoid claiming that 65% next-day directional accuracy is an achievable or necessary threshold. Report honest performance, including weak or negative results.

## Research questions

1. How do majority-class, Logistic Regression, XGBoost/gradient-boosted trees, and LSTM compare for next-day price-movement probability prediction?
2. Do technical indicators, market context, earnings features, and news sentiment add incremental predictive value?
3. Are probability predictions calibrated and model differences statistically credible? How do results vary by stock or market regime?

## Proposed data and features

- Individual stock OHLCV for `AAPL`, `MSFT`, `NVDA` from Yahoo Finance/yfinance.
- Context features from `SPY`, `QQQ`, `TLT`, and `^VIX`.
- Technical features: lagged returns, price-range ratios, moving-average ratios, RSI, MACD, rolling volatility, volume ratios. Avoid using unadjusted price levels indiscriminately.
- Earnings: Alpha Vantage `EARNINGS` historical response (e.g. `reportedDate`, `reportTime`, `reportedEPS`, `estimatedEPS`, `surprise`, `surprisePercentage`); SEC EDGAR as a possible verification source.
- Historical news: GDELT GKG 2.1 ZIP snapshots from `https://data.gdeltproject.org/gdeltv2/{YYYYMMDDHHMMSS}.gkg.csv.zip`; parse as 27-column tab-separated data. `V2Tone` first comma-separated number is the general article tone, **not** a ticker-specific financial-sentiment probability.
- FinBERT is a possible extension only if timestamped historical article/headline text is reliably obtainable; GDELT GKG metadata alone does not guarantee text availability.
- Preserve source provenance, availability timestamps and extraction dates. Company name regex matches are noisy and need manual precision checks; prevent duplicates across GKG snapshots.

## Prediction and leakage controls

- Define `y_{ticker,t} = 1` iff the chosen, consistently adjusted closing price at the **next trading session** exceeds the current session's adjusted closing price; otherwise 0.
- Specify exact prediction cutoff (initial assumption: **at/after US market close on date t** with only then-public information). Reconcile after-hours earnings/news carefully: after-market releases are not automatically available at the closing cutoff.
- Use data available as of prediction time only. For earnings, the `reportedDate` and `reportTime` need verification; historical vendor revisions and undated analyst estimates may make some seemingly available features unsafe.
- Build rolling features causally, and fit scalers/imputers/selection/calibrators on training/validation data only. No future rows used to construct features at t.
- Proposed split: train 2010–2023, validation 2024–2025, held-out test 2026 to a **fixed documented cutoff with fully realized next-session labels**. If news history is incomplete, use a shorter, *matched-date* sample for the news ablation without silently changing the base experiment.
- Keep chronological/purged evaluation as appropriate; document split boundaries and avoid target leakage at adjacent boundaries.

## Models and evaluation

- Trivial majority-label classifier for directional accuracy. Also use a constant probability equal to *training* positive prevalence as the probabilistic null baseline.
- Logistic Regression (linear baseline).
- XGBoost or comparable gradient-boosted trees (tabular nonlinear model).
- Small, regularized LSTM for sequences; compare same target dates and prevent overfitting. LSTM is not assumed to win.
- Start with per-stock models; pooled models across tickers are an optional later comparison.
- Feature-set ablations: (F1) stock price/technical, (F2) + market context, (F3) + earnings, (F4) + news sentiment, **on matched dates** when comparing increments.
- Primary probability metric: log loss. Additional metrics: Brier score, accuracy, F1, ROC-AUC where defined, reliability/calibration plots. Assess significance with paired/time-series-aware analysis, e.g. block bootstrap for loss differences; don't treat overlapping stock-days as independent.
- Do not optimize directly on the held-out test set. No profit claims without rigorous trading simulation/costs.

## Historical feasibility checkpoint — uploaded notebook verified 2026-11-17

The following bullets record the state at the original feasibility checkpoint. They are not the current project status; see the 2026-11-18 modeling update below.

- Git repository was previously initialized and pushed; Codex should verify the **local** Git status and remote before touching anything.
- Python environment: `~/venvs/ml`; VS Code Jupyter kernel `Python (ML)`.
- Latest shared notebook contains 12 code cells. The first cell consolidates imports, project directories, Alpha Vantage key loading, ticker configuration, 27 `GKG_COLUMNS`, and API URLs. Its output metadata oddly contains the four-snapshot result despite a null execution count: do not use cell order/metadata as proof of a fresh end-to-end run; inspect local code and rerun only what is needed.
- Alpha Vantage `EARNINGS`: AAPL 123 reports (from 1996-04-17), MSFT 123 (from 1996-04-18), NVDA 111 (from 1999-05-18). The displayed coverage table shows 4 report entries per year for all three tickers in 2010–2025. Missing estimated EPS: AAPL ~8.13%, MSFT 0%, NVDA ~0.90% in the displayed overall quality summary.
- A notebook cell printed paths after saving local CSVs under `data/raw/earnings/{TICKER}_earnings.csv`; Codex must verify these files actually exist in the local repository before relying on them. Note NVDA's latest shown report date is 2026-11-17, so verify publication status before using any data as of a prior cutoff.
- GDELT historical GKG 2.1 four-snapshot test for 2023-11-15 has displayed successful results: 00:00 UTC 2,113 rows, 06:00 1,360, 12:00 1,506, 18:00 2,489; total 7,468 records and 7,468 distinct `DocumentIdentifier` values across **these four snapshots**, not a full day.
- At that checkpoint, the earlier one-snapshot naive `Organizations` regex matched 1 article per company (AAPL, MSFT, NVDA), and follow-up coverage checks were still open. Subsequent representative-date matching, duplicate/Tone checks, and false-positive review are documented in the news analysis notebook.
- GDELT DOC API returned HTTP 429 with a server message limiting requests to one every five seconds; historical GKG archive ZIPs are the planned data source. The archives do not guarantee available headline/full text for FinBERT.
- The notebook has some older duplicate setup (e.g. earlier `columns` declaration); inspect for consistent identifiers and re-run safety without indiscriminately deleting analysis.
- The earlier feasibility-stage status above is historical and has been superseded by completed feature engineering, daily panel construction, model comparisons, and held-out 2026 evaluation.

## Current verified modeling status — 2026-11-18

- Daily panel: 4,245 trading-session rows and 4,244 next-session labels per target, covering 2010-01-04 through 2026-11-17. The primary test cutoff is 2026-11-16, with 220 realized test labels per ticker verified against 2026-11-17.
- Primary chronological split purges any target whose next-session label is realized after the split cutoff. Six rows are excluded as supervised targets: 2023-12-29 and 2025-12-31 for each ticker. Counts: 10,563 train rows, 1,503 validation rows (501 per ticker), and 660 test rows.
- Primary Logistic Regression/XGBoost, LSTM/GRU, ensemble, pooled, enhanced-feature and cached SEC analyses have been regenerated with this boundary rule. XGBoost validation refit and five-repeat audits reproduce saved results exactly.
- News remains sparse, not a daily information source: 12 rows in the main panel have news availability; the representative-date ablation contains 62 ticker-session rows across 21 dates. Earnings and SEC are event-based.
- The next project work is report/video completion and final course rubric verification. Do not start bulk data collection, change the held-out test, or push without explicit user authorization.

## Preferred working style

- Communicate in **Chinese**, with English technical names, formulas and code when useful.
- Work incrementally; explain each substantive change and why. For potentially expensive API calls, new dependencies, bulk downloads, destructive operations, or pushing to GitHub, first explain the scope and seek approval.
- Do not invent success results, numeric metrics, sources, availability claims, or missing local files.
- Keep notebooks readable, modularize reusable parsing functions into `src/` if useful; preserve existing correct results and file paths.
- Before reporting completion, show actual checks performed (e.g. syntax/runtime/data-quality check), with limits and remaining TODOs.

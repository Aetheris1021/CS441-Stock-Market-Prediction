# CS 441 Final Project — Grading Alignment Checklist

This checklist maps the current implementation to the Fall 2026 project rubric. It is a working document, not a substitute for the final report template or grading tab.

## 1. Problem Description — 15 points

- [x] Goal: predict the probability that AAPL, MSFT, or NVDA increases on the next trading session.
- [x] Use case: an after-close or pre-decision information aid for an individual investor.
- [x] ML formulation: binary target with probabilistic output in `[0, 1]`.
- [ ] Final report/video must explain motivation and limitations in plain language.

## 2. ML Approach — 40 points

- [x] Trivial majority-class baseline.
- [x] Constant training-prevalence probability baseline.
- [x] Logistic Regression with documented imputation, scaling, `C=0.1`, and `max_iter=2000`.
- [x] XGBoost with documented estimator count, depth, learning rate, subsampling, and regularization settings.
- [x] Small regularized LSTM added as a controlled comparison; it does not show a stable advantage and is documented as such.
- [x] Small regularized GRU added as a lightweight sequence-model comparison under the same split and feature setup.
- [x] Equal-weight and validation-selected XGBoost/GRU blends tested; an equal-weight XGBoost/LSTM blend is also reported as exploratory.
- [ ] Final report must explain training procedure, hyperparameters, and model-selection policy.

## 3. Data — 40 points

- [x] Yahoo Finance market data collected for AAPL, MSFT, NVDA, SPY, QQQ, TLT, and ^VIX.
- [x] Alpha Vantage earnings data collected and exported locally.
- [x] GDELT GKG archives downloaded and cached for feasibility/sparse-date tests.
- [x] SEC EDGAR submissions collected for point-in-time official-event feasibility and alignment.
- [x] Labels constructed from adjusted closing prices and next trading sessions.
- [x] Point-in-time earnings mapping audited; pre-2010 out-of-calendar reports excluded from both feature panels.
- [x] URL normalization, duplicate control, company entity filtering, Tone parsing, and manual relevance review.
- [x] Feature panel and provenance-oriented files generated locally; raw and processed data are gitignored, so the report must provide a clear data description/access path.
- [x] Representative GDELT coverage expanded across 21 dates from 2015–2025; 2020 archive gaps are documented.
- [x] Final report describes collection dates, coverage limits, raw/processed data paths, and the configured GitHub code link.

## 4. Experiments and Analysis — 40 points

- [x] Chronological train/validation/test split is frozen.
- [x] Six split-boundary targets whose next-session labels fell beyond the train/validation cutoff are purged and recorded in the audit output.
- [x] Split consistency audit confirms models use the same validation/test date sets.
- [x] Log loss, Brier score, accuracy, F1, and ROC-AUC are computed where defined.
- [x] Feature ablations F1/F2/F3 are implemented.
- [x] News F4 is implemented as a 62-row representative matched-date exploratory ablation, not as a full daily model.
- [x] SEC official-event ablation is implemented separately from media news and earnings.
- [x] Enhanced feature audit adds strict earnings timing, stock risk/volume features, and XLK/SOXX sector context.
- [x] Enhanced feature ablation uses the same chronological split and does not replace the frozen primary results.
- [x] Reliability summaries and validation reliability plot generated.
- [x] Per-ticker test, volatility-regime, calibration, news-ablation, and SEC-ablation tables generated.
- [x] Enhanced-feature ablation metrics and data-quality audit generated.
- [x] Block-bootstrap loss differences against the constant baseline generated.
- [x] Four expanding walk-forward validation folds added with next-session label purging at each training cutoff.
- [x] Joint 20-session date-block bootstrap added, resampling all three stocks together by date.
- [x] Add report-ready model, per-ticker, ablation, calibration, and block-bootstrap tables plus the validation reliability plot; explain uncertainty without treating ticker-days as independent.
- [x] Freeze the final 2026 cutoff and document that all test labels were realized (2026-11-16 cutoff; 2026-11-17 next-session close verified for all 660 rows).

## 5. Video — 30 points

- [ ] Prepare a 5–6 minute human-created video.
- [ ] Cover motivation/use case in about 1 minute.
- [ ] Cover ML task, inputs/outputs, collection, baseline, and models in 2–3 minutes.
- [ ] Cover results and conclusions in 1–2 minutes.
- [ ] Do not use AI-generated slides or video.
- [ ] Keep the video under six minutes.

## Checklist deductions to avoid

- [ ] The configured GitHub code URL is in the report; verify that course evaluators can access the repository.
- [x] Include a detailed data description and repository paths in the report.
- [ ] Include acknowledgements.
- [ ] Include group members and contribution breakdown.
- [ ] Do not use a benchmark/Kaggle dataset as the final evaluation set.

## Current artifacts

- `notebooks/01_data_feasibility.ipynb`
- `notebooks/02_market_data_and_features.ipynb`
- `notebooks/03_baselines_and_boosted_trees.ipynb`
- `notebooks/04_sequence_ensemble_and_pooled.ipynb`
- `notebooks/05_evaluation_and_diagnostics.ipynb`
- `notebooks/06_feature_extension_and_ablation.ipynb`
- `notebooks/07_news_analysis.ipynb`
- `notebooks/08_sec_analysis.ipynb`

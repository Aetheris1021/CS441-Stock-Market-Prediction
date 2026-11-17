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
- [x] Equal-weight and validation-selected XGBoost/GRU probability blends tested as secondary ensemble analysis.
- [ ] Final report must explain training procedure, hyperparameters, and model-selection policy.

## 3. Data — 40 points

- [x] Yahoo Finance market data collected for AAPL, MSFT, NVDA, SPY, QQQ, TLT, and ^VIX.
- [x] Alpha Vantage earnings data collected and exported locally.
- [x] GDELT GKG archives downloaded and cached for feasibility/sparse-date tests.
- [x] SEC EDGAR submissions collected for point-in-time official-event feasibility and alignment.
- [x] Labels constructed from adjusted closing prices and next trading sessions.
- [x] URL normalization, duplicate control, company entity filtering, Tone parsing, and manual relevance review.
- [x] Feature panel and provenance-oriented raw/processed files saved in the repository.
- [x] Representative GDELT coverage expanded across 21 dates from 2015–2025; 2020 archive gaps are documented.
- [ ] Final report must describe collection dates, coverage limits, and data links/descriptions.

## 4. Experiments and Analysis — 40 points

- [x] Chronological train/validation/test split is frozen.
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
- [ ] Add final tables/plots to the report and explain uncertainty without treating ticker-days as fully independent.
- [ ] Freeze the final 2026 cutoff and document that all test labels were realized.

## 5. Video — 30 points

- [ ] Prepare a 5–6 minute human-created video.
- [ ] Cover motivation/use case in about 1 minute.
- [ ] Cover ML task, inputs/outputs, collection, baseline, and models in 2–3 minutes.
- [ ] Cover results and conclusions in 1–2 minutes.
- [ ] Do not use AI-generated slides or video.
- [ ] Keep the video under six minutes.

## Checklist deductions to avoid

- [ ] Include a valid code link.
- [ ] Include a data link or detailed data description.
- [ ] Include acknowledgements.
- [ ] Include group members and contribution breakdown.
- [ ] Do not use a benchmark/Kaggle dataset as the final evaluation set.

## Current artifacts

- `notebooks/01_data_feasibility.ipynb`
- `notebooks/02_news_point_in_time_alignment.ipynb`
- `notebooks/03_market_data_and_labels.ipynb`
- `notebooks/04_feature_engineering.ipynb`
- `notebooks/05_splits_and_baselines.ipynb`
- `notebooks/06_logistic_and_boosted_trees.ipynb`
- `notebooks/07_calibration_and_significance.ipynb`
- `notebooks/08_lstm_baseline_comparison.ipynb`
- `notebooks/09_ensemble_comparison.ipynb`
- `notebooks/10_pooled_model_comparison.ipynb`
- `notebooks/11_historical_news_and_sec_feasibility.ipynb`
- `notebooks/12_cross_year_gdelt_analysis.ipynb`
- `notebooks/13_gdelt_false_positive_review.ipynb`
- `notebooks/14_sec_point_in_time_alignment.ipynb`
- `notebooks/15_news_matched_date_feature_table.ipynb`
- `notebooks/16_representative_gdelt_coverage.ipynb`
- `notebooks/17_news_ablation_exploratory.ipynb`
- `notebooks/18_sec_event_ablation.ipynb`
- `notebooks/19_final_model_audit.ipynb`
- `notebooks/20_probability_calibration.ipynb`
- `notebooks/21_feature_enhancement.ipynb`
- `notebooks/22_enhanced_feature_ablation.ipynb`

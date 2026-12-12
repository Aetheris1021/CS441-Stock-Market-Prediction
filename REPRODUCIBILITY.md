# Reproducibility and data card

There are three verification levels: **results replay** (no training or vendor access), **frozen-source data reconstruction**, and **model reproduction** using the original configuration. A successful replay verifies reported calculations, not historical as-of data availability. Frozen-source reconstruction and original-configuration model fitting were also executed separately in isolated copies; see the verification summary below.

## Environment

The verified local interpreter is Python 3.12.16. [requirements-reproducibility.txt](requirements-reproducibility.txt) records observed direct packages, including notebook/acquisition tools. The primary model versions and parameters also appear in [regeneration metadata](results/robustness/xgboost_primary_regeneration_metadata.json). These pins describe the working environment, not a claim that a fresh package installation was tested. Reuse an existing compatible environment; no global install is needed.

From the repository root, use a compatible Python 3.12 environment. For a new environment, install the requirements with that environment's `python -m pip install -r requirements-reproducibility.txt`. Acquisition and training dependencies are not needed just to read CSVs. A temporary isolated installation was validated; existing user environments were not changed.

## Results replay

```bash
python src/result_replay.py --check
python src/result_replay.py --replay
python src/result_replay.py --check
```

`--check` recomputes derived reporting outputs and checks the existing files. `--replay` regenerates those outputs. Neither command downloads data, fits models, changes source predictions, or requires the ignored raw/processed data directories. Use the command's error message to identify missing or stale artifacts; don't replace predictions to satisfy a check.

### Authoritative inputs

| Experiment | Frozen prediction / source artifact |
|---|---|
| Per-stock F1/F2/F3 | [analysis/model_predictions.csv](results/analysis/model_predictions.csv); includes labels, stock, date, split and training-prevalence probability |
| LSTM / GRU | [models/sequence_model_predictions.csv](results/models/sequence_model_predictions.csv) |
| Platt calibration | [calibration/calibrated_test_predictions.csv](results/calibration/calibrated_test_predictions.csv); validation-fitted probabilities already saved |
| Enhanced, news, SEC | Prediction CSVs in [enhanced_ablation](results/enhanced_ablation/), [news_ablation](results/news_ablation/), [sec_ablation](results/sec_ablation/) |
| Walk-forward | [robustness/walk_forward_validation_predictions.csv](results/robustness/walk_forward_validation_predictions.csv) |
| Regimes | [final_audit/test_regime_summary.csv](results/final_audit/test_regime_summary.csv); canonical summary from a training-period volatility threshold. The replay checks the retained subgroup summary but does not reconstruct its training-period threshold without the full input panel. |
| Pooled, tuning, train-gap, longer horizons | [pooled_model_metrics.csv](results/models/pooled_model_metrics.csv) and [signal diagnostics](results/signal_diagnostics/). No complete per-row predictions were saved; these are inspected source metrics, not independently replayable probability files. |

Metrics use threshold 0.5, log loss, Brier score, accuracy, F1 and ROC-AUC only where both classes exist. Primary tables average per-stock metrics; pooled/blended AUC is explicitly different. Probability evaluation uses training prevalence, not a clipped hard majority prediction. ECE uses ten rank-based equal-count bins in the retained calibration source table. Reliability curves disclose their own binning. Joint uncertainty resamples contiguous 20-session date blocks jointly across stocks (5,000 samples, seed 441).

Retained supplementary experiments answer distinct questions, including valid negative results. The per-stock bootstrap uses nonoverlapping 20-session blocks, 1,000 draws and seed 441; the primary cross-stock inference uses the joint moving-block analysis.

## Data sources and access

This section is the project's **data description/data card**. The repository contains canonical labeled evaluation predictions and supporting source metrics for inspection. Full raw feeds and processed training panels are local and gitignored; the repository is not a distributable frozen training-data bundle. If a grader needs the exact inputs, the author must arrange access or supply a permitted snapshot. No statement here asserts a vendor redistribution license or that the data is confidential merely because it is ignored.

| Source | Local input and construction | Coverage / provenance limitation |
|---|---|---|
| [Yahoo Finance](https://finance.yahoo.com/) | `data/raw/market/{ticker}.csv` with Date, Adj Close, Close, High, Low, Open, Volume. Targets AAPL/MSFT/NVDA; SPY/QQQ/TLT/VIX context. Extra XLK/SOXX/IWM/HYG/TNX for extensions. Vendor symbols `^VIX`, `^TNX` use filenames VIX, TNX. | Frozen primary dates 2010-01-04 through 2026-11-17; later download can revise history. Exact original market download timestamp/settings are not fully recorded; preserve provided CSVs to reproduce frozen values. |
| [Alpha Vantage EARNINGS](https://www.alphavantage.co/documentation/#earnings) | `data/raw/earnings/{ticker}_earnings.csv`; notebook 01 requests EARNINGS per stock using `ALPHA_VANTAGE_API_KEY` from a local ignored environment file. Keep the key private. | 357 quarterly reports. Use reportedDate/reportTime, not fiscal period end, for availability. 153 before calendar start excluded, 203 mapped; one late NVDA report outside the usable feature window. Historical estimates/surprises may be revised. |
| [GDELT GKG 2.1](https://www.gdeltproject.org/data.html) | Cached 27-column tab-separated ZIP snapshots; four UTC times 00/06/12/18 on sampled July/November dates. URLs and cache expectations in [representative manifest](results/gdelt_representative_coverage/representative_archive_manifest.csv). Local absolute paths in this historical manifest describe the original acquisition, not portable execution paths. | 21 usable representative dates (not all articles/all days); 2020 gaps. Deduplicate normalized URLs, retain general article Tone, sample company-name matches. First sampled observation is an availability proxy, not publication time. |
| [SEC submissions](https://www.sec.gov/search-filings/edgar-application-programming-interfaces) | Cached CIK0000320193/0000789019/0001045810 JSON under `data/raw/sec/`; parsed filing acceptance timestamps and daily event features under [sec_feasibility](results/sec_feasibility/). | Recent submission snapshots have unequal coverage; event sample starts 2015 for AAPL, 2020 for MSFT/NVDA. No event is not proof the provider returned complete history. Comply with SEC identification/access requirements if reacquiring. |

### Exact frozen-input inventory for a grader

The smallest local input set for **primary F1–F3 reconstruction and fitting** is the seven market CSVs (`AAPL`, `MSFT`, `NVDA`, `SPY`, `QQQ`, `TLT`, `VIX`) plus three earnings CSVs, with the columns and date range above. Notebook 02 can regenerate the calendar and labels. Its tracked sparse early-news aggregate is optional to primary model columns but needed to reproduce the complete stored 50-column panel. The **enhanced** experiment additionally needs its frozen `data/processed/feature_panel_enhanced.csv` because the later builder is unavailable. The **SEC** study needs three cached CIK JSONs (or their retained normalized filing table), and **news** reconstruction needs the 84 selected GDELT ZIPs in the [representative archive manifest](results/gdelt_representative_coverage/representative_archive_manifest.csv). These are distinct from the results-only replay inputs, which are already tracked.

The source files are gitignored and are **not** accessible from the public repository. A grader wishing to rerun training needs a permitted snapshot/access arrangement from the author; provider documentation links alone cannot recover the exact frozen bytes. Sharing terms have not been verified here, so no raw bundle was uploaded. Before final submission, link an accessible data-card description and, if exact-input access is required, arrange a provider-compliant private transfer or explicitly state the access limitation. Do not include the Alpha Vantage key or local environment file.

**Proposed smallest packages, not published:** For the primary F1–F3 experiment, preserve `data/raw/market/{AAPL,MSFT,NVDA,SPY,QQQ,TLT,VIX}.csv` (seven files) and `data/raw/earnings/{AAPL,MSFT,NVDA}_earnings.csv` (three files), retaining their relative paths and SHA-256 values from [the input manifest](results/robustness/frozen_input_hashes.json). These ten files occupy approximately 4 MB; the full 12-market-file directory is 5.55 MB. Supplementary reconstruction additionally uses three SEC JSON files (0.95 MB), the frozen enhanced panel (19.21 MB), and 84 selected GDELT ZIP files (728.32 MB) listed in the [representative manifest](results/gdelt_representative_coverage/representative_archive_manifest.csv). Existing tracked prediction CSVs suffice for results-only replay and need not be duplicated in a dataset package. The complete frozen raw directory has 111 files, including 93 GDELT ZIPs (773.97 MB). A private exact-input bundle should contain only the experiments the grader intends to rerun, never `.env` or an API key. A fresh downloader may return revised data and cannot substitute for exact-input verification.

The course template asks for a data link, or a **linked data-card-type document** if data is private; the specification asks for a data link or description if confidential. This page supplies the description, but its hosted link and any exact-input access mechanism have not been published or tested. [GDELT's terms](https://www.gdeltproject.org/about.html) permit redistribution with attribution; [SEC's developer guidance](https://www.sec.gov/about/developer-resources) describes public access and fair-use limits. The checked [Yahoo terms](https://legal.yahoo.com/us/en/yahoo/terms/otos/index.html) and [Alpha Vantage terms](https://www.alphavantage.co/terms_of_service/) did not establish an unconditional right to republish these particular frozen exports, so obtain permission or use restricted course-grader access before sharing them. These are source-policy observations, not legal clearance.

### Dataset definition

The primary panel has 4,245 sessions per ticker and 4,244 realized next-session labels. Target 1 means next adjusted Close > current adjusted Close; ties are 0; final missing future Close remains unlabeled. Observed trading dates, not generic weekdays, define the next session. Split sizes are 3,521 train / 501 validation / 220 test per ticker after purging six boundary labels. All 660 test labels use their **own** next session; only the final three labels use Nov 17.

Reconstruction uncovered a correction to the immutable audit: the stored VIX CSV has 4,247 dates, including 2026-05-25 and 2026-09-07 outside the 4,245-session target/SPY calendar. The frozen pipeline computes VIX trailing features on that feed's own dates before joining to target dates. The source calendar discrepancy is retained and disclosed, not silently filtered while keeping existing predictions.

The news panel contains 62 matched ticker-days over 21 dates, with train 2015–2023 / validation 2024 / exploratory test 2025 (only five test observations). Its AUC can be defined for just one ticker; it is not the primary 2026 holdout. SEC comparisons use matched source-coverage dates; enhanced comparisons keep the primary chronological rules.

### Frozen methodology limitations

- Rolling indices and target splitting are causal in observation dates, but historical adjusted prices are not vintage snapshots. The frozen range ratio uses `(High - Low) / adjusted_close` although High/Low use the Close basis; MACD is in adjusted-price units. These definitions are retained to match the saved experiment.
- The modeled equity-close information rule and actual daily feed availability are distinct. [Cboe VIX methodology](https://cdn.cboe.com/resources/indices/Volatility_Index_Methodology_Cboe_Volatility_Index.pdf) extends regular VIX calculation beyond 16:00 ET; same-date bars cannot be certified available at that exact equity close. No timestamped replay was available.
- Premarket earnings map to the same session; postmarket and unknown-time reports map forward. SEC/news use recorded timestamps and a fixed 16:00 threshold, not an early-close calendar. Event categories and historical values do not establish vendor vintage correctness.
- The test period was observed in earlier analysis and then used in correctness reruns and exploratory extensions. Inspected fitting/grid code uses train/validation only, but the full development process is not a new prospective trial. Do not select the best test blend as the final winner.

Changing price basis, normalizing MACD, lagging VIX, would alter observed features and require separately approved regenerated experiments. The RSI positive-gain/zero-loss edge was corrected to 100 after verifying zero affected frozen target rows; it does not change saved predictions. Existing scores describe the frozen definitions only. The GDELT parser now warns about too-many-field records while keeping the same skip behavior; short rows remain missing-field records.

## Full experimental reproduction

Work from a separate copy when reconstructing data or fitting models: notebooks write outputs. The [notebook guide](notebooks/README.md) identifies exact dependencies. The recovered construction cells use existing local sources; acquiring fresh vendor snapshots is a distinct operation and need not reproduce the frozen bytes.

1. Obtain the exact source CSV/JSON files above and, for news reconstruction, the sampled archive ZIPs. Notebook 01 demonstrates provider queries; market inputs need the schema above and the fixed historical endpoint. Do not silently replace missing feeds with contemporary downloads.
2. Notebook 02 builds labels/calendar and the primary feature panel from those sources; event helpers enforce the recorded alignment rules. News features are optional for F1–F3 but necessary to reproduce the stored 50-column panel byte-for-byte.
3. Notebook 03 fits the fixed tabular comparisons; notebook 04 fits sequences and pooled comparisons. Preserve the documented features, seeds, splits and hyperparameters; do not tune on test. Run later analyses only after their documented inputs exist; result replay needs the retained prediction and source-metric files.
4. Notebook 05 runs diagnostics/calibration/walk-forward checks; 06 evaluates the supplied frozen enhanced panel (the complete later feature builder is not preserved in Git history); 07 reconstructs news and SEC alignment prerequisites; 08 evaluates SEC. Follow cell dependencies rather than blindly running every notebook in numeric order (e.g. 07 supplies 08, and news reconstruction needs 02's base features/calendar).
5. Finish with the result replay/check commands. Match row-level predictions and the primary panel hash before claiming the frozen run was reproduced. Merely matching aggregate accuracy is insufficient.

## Executed verification, December 12, 2026

An isolated checkout-equivalent copy contained only the intended repository files plus explicitly supplied frozen source inputs. No key, network call, vendor re-download or output from the original checkout was used as hidden input. The local Python 3.12.16 environment on CPU reproduced the pipeline using its documented input files; full source acquisition from live vendors was **not** tested.

| Stage | Result of actual isolated execution |
|---|---|
| Raw inputs and GDELT | All 111 original raw-file hashes unchanged. All 93 ZIPs parsed sequentially; 84 selected archives (185,826 records) yielded 1,587 first-observed entity/document matches, 1,155 eligible before close, and 62 ticker-days. Reconstructed first-observed, daily and matched-label outputs were byte-identical. |
| Calendar, labels, features, SEC, sequences | Calendar and SEC normalized/events/daily outputs were byte-identical. Labels, primary feature panel, SEC matched panel and news panel had matching dates, columns, missing values and labels with maximum numeric difference 3.84e−13; column ordering/serialization prevent a byte-hash claim for some panels. Nine 20×13 sequence input groups matched dates/labels; maximum value difference 2.16e−13. |
| Primary Logistic Regression / XGBoost | Final-code run from reconstructed primary panel: 12,978 aligned predictions; no missing/extra rows or label mismatches. XGBoost probabilities exact; LR maximum absolute difference 2.17e−11, mean 1.76e−13. All 36 real source metric groups numerically matched. |
| LSTM / GRU, pooled and blend | All 4,326 sequence probabilities exactly matched. All saved pooled and blend metric rows matched; older pooled probabilities were not retained, so historical row-wise pooled comparison is unavailable. |
| Calibration / regimes / walk-forward | Calibration's 1,320 rows matched within 1.59e−13 for raw and 4.04e−14 for Platt probabilities. Regime and calibration scores matched numerically. Four-fold walk-forward 42,147 probabilities and its metrics matched; joint bootstrap's 12 rows, including intervals, exactly matched. |
| Enhanced / news / SEC models | From the supplied **frozen enhanced panel**, 12,978 predictions matched exactly. News 44 predictions differed at most 4.67e−15; SEC 8,652 at most 7.70e−13. Labels/counts matched. Complete raw-to-enhanced-panel construction is still unavailable. |
| Other diagnostics and report | Native-missing signal diagnostics regenerated all nine CSV outputs. The data-independent result replay checks current canonical inputs and produces six unique derived report artifacts; three regression tests passed in a clean data-free copy. |

All matched prediction comparisons used ticker/date/model/feature-set/split keys where available. The comparison threshold was set to 1e−7 before evaluation, not loosened afterward. Zero differences are described as exact; small nonzero differences as numerical equivalence. Torch used the CPU, seed 441, six intra-op and twelve inter-op threads; deterministic-algorithms mode was off as in the original notebook. Full enhanced-feature reconstruction lacks preserved formulas for later drawdown, distribution, relative-return and regime fields, so only its **frozen-panel model** was reproduced. An independent fresh installation and live vendor reacquisition remain unverified.

The concise [executed verification record](results/final_audit/reproduction_verification.json) gives row counts, comparison statuses, run environment and maximum differences without duplicating predictions. The [frozen-input hash manifest](results/robustness/frozen_input_hashes.json) records exact source-data and canonical-result hashes. Missing raw inputs in a clean checkout are expected, not a license to substitute different snapshots.

**Validation scope:** the original primary-panel SHA-256 is `67393c5a708c5841be5866dfcabf4abc0eb1dd5d3ea2ae18c6830b8af435b667`. Saved model metadata documents original fixed parameters and repeated validation fits. Remediation checks source/prediction hashes, syntax/imports, derived metrics, and the results-replay path. The frozen-source construction and frozen-configuration model training were executed in isolated temporary directories and compared at the row level. Complete enhanced-feature construction remains unavailable because its later builder was not preserved; independent reacquisition from vendors is also not guaranteed byte-identical.

**Fresh environment check, December 12:** Python 3.12.16 in a newly created temporary virtual environment accepted all pinned direct dependencies (113 packages including transitive requirements; downloaded wheel sizes included Torch 132.1 MiB). Imports, `python -B src/result_replay.py --check`, and all three regression tests passed; small separate Logistic Regression and two-tree XGBoost fits/predictions also passed. One combined exploratory smoke process exited with code 139, but separate Torch tensor and tabular-model checks passed; its cause was not established, so this is not evidence of a reproducible full training run in the fresh environment. Full frozen training was independently demonstrated in the original compatible environment. The temporary environment was removed after verification; no existing environment was modified.

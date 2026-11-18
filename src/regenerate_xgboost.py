"""Refit the fixed primary XGBoost models and refresh dependent result tables."""

# cspell:ignore qcut lbfgs

import hashlib
import importlib.metadata
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    brier_score_loss,
    f1_score,
    log_loss,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline

from evaluation_splits import assign_chronological_splits, read_session_dates
from robustness_validation import _feature_sets
from signal_diagnostics import (
    TARGET_TICKERS,
    make_logistic,
    make_xgb,
)


def _metric_values(y: np.ndarray, p: np.ndarray) -> dict[str, float]:
    p = np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6)
    return {
        "log_loss": float(log_loss(y, p, labels=[0, 1])),
        "brier_score": float(brier_score_loss(y, p)),
        "accuracy": float(accuracy_score(y, p >= 0.5)),
        "f1": float(f1_score(y, p >= 0.5, zero_division=0)),
        "roc_auc": float(roc_auc_score(y, p)) if np.unique(y).size == 2 else np.nan,
    }


def _ece(y: np.ndarray, p: np.ndarray, bins: int = 10) -> float:
    frame = pd.DataFrame({"y": y, "p": p})
    frame["bin"] = pd.qcut(
        frame["p"].rank(method="first"), q=bins, labels=False, duplicates="drop"
    )
    groups = frame.groupby("bin").agg(
        mean_p=("p", "mean"), mean_y=("y", "mean"), n=("y", "size")
    )
    weighted_error = (
        groups["n"]
        / groups["n"].sum()
        * (groups["mean_p"] - groups["mean_y"]).abs()
    )
    return float(weighted_error.sum())


def _logit(probability: pd.Series) -> np.ndarray:
    values = probability.to_numpy(dtype=float)
    values = np.clip(values, 1e-6, 1 - 1e-6)
    return np.log(values / (1 - values))


def regenerate_primary_models(project_root: Path) -> dict[str, pd.DataFrame]:
    """Refit frozen per-ticker Logistic Regression and XGBoost models.

    The 2026 test split is scored for final reporting only. No tuning or model
    selection is performed. Previous tabular predictions are archived.
    """
    project_root = project_root.resolve()
    panel_path = project_root / "data/processed/feature_panel.csv"
    panel_bytes = panel_path.read_bytes()
    panel_hash = hashlib.sha256(panel_bytes).hexdigest()
    panel = pd.read_csv(panel_path, parse_dates=["Date"])
    panel = panel[panel["Ticker"].isin(TARGET_TICKERS)].copy()
    panel = panel.dropna(subset=["target_up_next_session"])
    panel["target_up_next_session"] = panel["target_up_next_session"].astype(int)
    panel = assign_chronological_splits(panel, read_session_dates(project_root))
    panel = panel[panel["Date"].le(pd.Timestamp("2026-11-16"))].copy()
    features = _feature_sets(panel)

    fresh: list[pd.DataFrame] = []
    metric_rows: list[dict[str, object]] = []
    for feature_set, columns in features.items():
        for ticker in TARGET_TICKERS:
            subset = panel[panel["Ticker"].eq(ticker)]
            train = subset[subset["split"].eq("train")]
            prevalence = float(train["target_up_next_session"].mean())
            models = {
                "logistic_regression": make_logistic(),
                "xgboost": Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="median")),
                        ("model", make_xgb()),
                    ]
                ),
            }
            for model_name, model in models.items():
                model.fit(train[columns], train["target_up_next_session"])
                for split in ("validation", "test"):
                    current = subset[subset["split"].eq(split)]
                    probability = model.predict_proba(current[columns]).astype(float)[
                        :, 1
                    ]
                    y = current["target_up_next_session"].to_numpy()
                    fresh.append(
                        pd.DataFrame(
                            {
                                "Date": current["Date"].to_numpy(),
                                "Ticker": ticker,
                                "split": split,
                                "target_up_next_session": y,
                                "Feature Set": feature_set,
                                "Model": model_name,
                                "predicted_probability": probability,
                                "baseline_probability": prevalence,
                            }
                        )
                    )
                    metric_rows.append(
                        {
                            "Feature Set": feature_set,
                            "Model": model_name,
                            "Ticker": ticker,
                            "Split": split,
                            "Rows": len(current),
                            **_metric_values(y, probability),
                        }
                    )
    new_predictions = pd.concat(fresh, ignore_index=True)
    new_metrics = pd.DataFrame(metric_rows)

    results_dir = project_root / "results"
    analysis_dir = results_dir / "analysis"
    audit_dir = results_dir / "robustness"
    audit_dir.mkdir(parents=True, exist_ok=True)
    split_audit_dir = results_dir / "final_audit"
    split_audit_dir.mkdir(parents=True, exist_ok=True)
    panel.loc[
        panel["split_boundary_purged"],
        [
            "Ticker",
            "Date",
            "split_before_purge",
            "label_realization_date",
            "split_boundary_purge_reason",
        ],
    ].to_csv(split_audit_dir / "split_boundary_purge.csv", index=False)
    prediction_path = analysis_dir / "model_predictions.csv"
    old_predictions = pd.read_csv(prediction_path, parse_dates=["Date"])
    old_xgb = old_predictions[old_predictions["Model"].eq("xgboost")].copy()
    backup_path = audit_dir / "legacy_xgboost_predictions.csv"
    if not backup_path.exists():
        old_xgb.to_csv(backup_path, index=False)
    current_predictions_path = audit_dir / "primary_tabular_predictions_current.csv"
    new_predictions.to_csv(current_predictions_path, index=False)
    new_predictions.to_csv(
        audit_dir / "xgboost_primary_predictions_current.csv",
        index=False,
        float_format="%.17g",
    )
    replaced_models = ["logistic_regression", "xgboost"]
    combined = pd.concat(
        [
            old_predictions[~old_predictions["Model"].isin(replaced_models)],
            new_predictions,
        ],
        ignore_index=True,
    ).sort_values(["Date", "Ticker", "Feature Set", "Model"])
    prevalence_by_ticker = {
        ticker: float(
            panel.loc[
                panel["Ticker"].eq(ticker) & panel["split"].eq("train"),
                "target_up_next_session",
            ].mean()
        )
        for ticker in TARGET_TICKERS
    }
    combined["baseline_probability"] = combined["Ticker"].map(prevalence_by_ticker)
    combined.to_csv(prediction_path, index=False)
    _refresh_baseline_outputs(panel, results_dir)

    metric_path = results_dir / "models/logistic_boosted_tree_metrics.csv"
    model_metrics = pd.read_csv(metric_path)
    model_metrics = pd.concat(
        [model_metrics[~model_metrics["Model"].isin(replaced_models)], new_metrics],
        ignore_index=True,
    )
    model_metrics.to_csv(metric_path, index=False)

    report_path = results_dir / "report/all_model_results.csv"
    report = pd.read_csv(report_path)
    report_xgb = new_metrics[
        [
            "Feature Set",
            "Model",
            "Ticker",
            "Split",
            "log_loss",
            "brier_score",
            "accuracy",
            "f1",
            "roc_auc",
        ]
    ]
    report = pd.concat(
        [report[~report["Model"].isin(replaced_models)], report_xgb], ignore_index=True
    )
    report.to_csv(report_path, index=False)

    ablation_path = results_dir / "report/feature_ablation_summary.csv"
    new_metrics.to_csv(ablation_path, index=False)

    per_ticker_results_path = results_dir / "report/per_ticker_test_results.csv"
    per_ticker_results = pd.read_csv(per_ticker_results_path)
    refreshed_ticker_test = new_metrics[
        new_metrics["Split"].eq("test")
    ].rename(columns={"Rows": "Rows"})
    per_ticker_results = pd.concat(
        [
            per_ticker_results[
                ~per_ticker_results["Model"].isin(replaced_models)
            ],
            refreshed_ticker_test[
                [
                    "Feature Set",
                    "Model",
                    "Ticker",
                    "Split",
                    "log_loss",
                    "brier_score",
                    "accuracy",
                    "f1",
                    "roc_auc",
                ]
            ],
        ],
        ignore_index=True,
    )
    per_ticker_results.to_csv(per_ticker_results_path, index=False)

    primary_path = results_dir / "report/final_primary_model_table.csv"
    primary = pd.read_csv(primary_path)
    primary_rows = []
    for (split, feature_set, model_name), group in new_metrics.groupby(
        ["Split", "Feature Set", "Model"]
    ):
        primary_rows.append(
            {
                "Split": split,
                "Feature Set": feature_set,
                "Model": model_name,
                "rows": group["Ticker"].nunique(),
                **{
                    column: group[column].mean()
                    for column in [
                        "log_loss",
                        "brier_score",
                        "accuracy",
                        "f1",
                        "roc_auc",
                    ]
                },
            }
        )
    primary = pd.concat(
        [primary[~primary["Model"].isin(replaced_models)], pd.DataFrame(primary_rows)],
        ignore_index=True,
    )
    primary.to_csv(primary_path, index=False)

    per_ticker_path = results_dir / "report/final_per_ticker_test_table.csv"
    per_ticker = pd.read_csv(per_ticker_path)
    f1_test = new_metrics[
        new_metrics["Feature Set"].eq("F1_technical") & new_metrics["Split"].eq("test")
    ].rename(columns={"Rows": "rows"})
    keep = per_ticker[~per_ticker["Model"].isin(replaced_models)]
    per_ticker = pd.concat(
        [
            keep,
            f1_test[
                [
                    "Ticker",
                    "Model",
                    "rows",
                    "log_loss",
                    "brier_score",
                    "accuracy",
                    "roc_auc",
                ]
            ],
        ],
        ignore_index=True,
    )
    per_ticker.to_csv(per_ticker_path, index=False)

    _refresh_calibration(combined, results_dir)
    ensemble = _refresh_ensemble(combined, results_dir)
    metadata = {
        "models": {
            "logistic_regression": {
                "C": 0.1,
                "max_iter": 2000,
                "random_state": 441,
                "preprocessing": ["training-median imputation", "standard scaling"],
            },
            "xgboost": "XGBClassifier in a training-median-imputation pipeline",
        },
        "parameters": {
            "n_estimators": 150,
            "max_depth": 3,
            "learning_rate": 0.05,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "reg_lambda": 1.0,
            "objective": "binary:logistic",
            "eval_metric": "logloss",
            "random_state": 441,
            "n_jobs": 1,
            "verbosity": 0,
        },
        "feature_sets": {name: columns for name, columns in features.items()},
        "train_end_inclusive": "2023-12-31; labels must be realized by this date",
        "validation_start": "2024-01-01",
        "validation_end_inclusive": "2025-12-31; labels must be realized by this date",
        "boundary_purged_rows": int(panel["split_boundary_purged"].sum()),
        "test_start": "2026-01-01",
        "test_end_inclusive": "2026-11-16",
        "feature_panel_sha256": panel_hash,
        "python_packages": {
            name: importlib.metadata.version(name)
            for name in ["numpy", "pandas", "scikit-learn", "xgboost"]
        },
        "test_usage": (
            "Scored with the frozen model configuration for reporting; "
            "not used for tuning or model selection."
        ),
        "legacy_xgboost_predictions": "results/robustness/legacy_xgboost_predictions.csv",
        "pre_earnings_boundary_fix_predictions": (
            "results/robustness/"
            "pre_earnings_calendar_boundary_fix_model_predictions.csv"
        ),
    }
    (audit_dir / "xgboost_primary_regeneration_metadata.json").write_text(
        json.dumps(metadata, indent=2, default=str) + "\n"
    )
    return {
        "predictions": new_predictions,
        "metrics": new_metrics,
        "ensemble": ensemble,
    }


def _refresh_baseline_outputs(panel: pd.DataFrame, results_dir: Path) -> None:
    """Recompute majority and prevalence baselines from purged training rows."""
    baseline_rows: list[dict[str, object]] = []
    for ticker in TARGET_TICKERS:
        ticker_panel = panel[panel["Ticker"].eq(ticker)]
        train = ticker_panel[ticker_panel["split"].eq("train")]
        prevalence = float(train["target_up_next_session"].mean())
        majority = int(prevalence >= 0.5)
        for split in ("validation", "test"):
            current = ticker_panel[ticker_panel["split"].eq(split)]
            y = current["target_up_next_session"].to_numpy(dtype=int)
            majority_probability = np.full(
                len(current), 1 - 1e-6 if majority else 1e-6
            )
            for model_name, probability in (
                ("majority_class", majority_probability),
                ("constant_train_prevalence", np.full(len(current), prevalence)),
            ):
                baseline_rows.append(
                    {
                        "Ticker": ticker,
                        "Split": split,
                        "Model": model_name,
                        "Train positive prevalence": prevalence,
                        "Train majority class": majority,
                        **_metric_values(y, probability),
                    }
                )
    baseline = pd.DataFrame(baseline_rows)
    baseline_path = results_dir / "baselines" / "baseline_metrics.csv"
    baseline.to_csv(baseline_path, index=False)

    report_dir = results_dir / "report"
    detailed = baseline.assign(**{"Feature Set": "baseline"})
    detail_columns = [
        "Feature Set",
        "Model",
        "Ticker",
        "Split",
        "log_loss",
        "brier_score",
        "accuracy",
        "f1",
        "roc_auc",
    ]
    detailed = detailed[detail_columns]

    all_results_path = report_dir / "all_model_results.csv"
    all_results = pd.read_csv(all_results_path)
    all_results = pd.concat(
        [
            all_results[
                ~all_results["Model"].isin(
                    ["majority_class", "constant_train_prevalence"]
                )
            ],
            detailed,
        ],
        ignore_index=True,
    )
    all_results.to_csv(all_results_path, index=False)

    ticker_test_path = report_dir / "per_ticker_test_results.csv"
    ticker_test = pd.read_csv(ticker_test_path)
    ticker_test = pd.concat(
        [
            ticker_test[
                ~ticker_test["Model"].isin(
                    ["majority_class", "constant_train_prevalence"]
                )
            ],
            detailed[detailed["Split"].eq("test")],
        ],
        ignore_index=True,
    )
    ticker_test.to_csv(ticker_test_path, index=False)

    primary_path = report_dir / "final_primary_model_table.csv"
    primary = pd.read_csv(primary_path)
    baseline_primary = baseline.groupby(["Split", "Model"], as_index=False).agg(
        rows=("Ticker", "nunique"),
        log_loss=("log_loss", "mean"),
        brier_score=("brier_score", "mean"),
        accuracy=("accuracy", "mean"),
        f1=("f1", "mean"),
    )
    auc = baseline.groupby(["Split", "Model"])["roc_auc"].mean().reset_index()
    baseline_primary = baseline_primary.merge(auc, on=["Split", "Model"])
    baseline_primary.insert(1, "Feature Set", "baseline")
    primary = pd.concat(
        [
            primary[
                ~primary["Model"].isin(
                    ["majority_class", "constant_train_prevalence"]
                )
            ],
            baseline_primary,
        ],
        ignore_index=True,
    )
    primary.to_csv(primary_path, index=False)


def regenerate_primary_xgboost(project_root: Path) -> dict[str, pd.DataFrame]:
    """Backward-compatible name for regenerating both primary tabular models."""
    return regenerate_primary_models(project_root)


def _refresh_calibration(predictions: pd.DataFrame, results_dir: Path) -> None:
    predictions = predictions[predictions["Feature Set"].eq("F1_technical")].copy()
    rows: list[dict[str, object]] = []
    calibrated: list[pd.DataFrame] = []
    for (ticker, model_name), group in predictions.groupby(["Ticker", "Model"]):
        validation = group[group["split"].eq("validation")].copy()
        test = group[group["split"].eq("test")].copy()
        if validation["target_up_next_session"].nunique() < 2 or test.empty:
            continue
        calibrator = LogisticRegression(
            C=1e6, solver="lbfgs", max_iter=2000, random_state=441
        )
        calibrator.fit(
            _logit(validation["predicted_probability"]).reshape(-1, 1),
            validation["target_up_next_session"],
        )
        p = calibrator.predict_proba(
            _logit(test["predicted_probability"]).reshape(-1, 1)
        )[:, 1]
        y = test["target_up_next_session"].to_numpy()
        for kind, prob in [
            ("raw", test["predicted_probability"].to_numpy()),
            ("platt_calibrated", p),
        ]:
            metrics = _metric_values(y, prob)
            rows.append(
                {
                    "Ticker": ticker,
                    "Model": model_name,
                    "Probability": kind,
                    "Rows": len(test),
                    "log_loss": metrics["log_loss"],
                    "brier_score": metrics["brier_score"],
                    "ece": _ece(y, prob),
                }
            )
        test["calibrated_probability"] = p
        calibrated.append(
            test[
                [
                    "Date",
                    "Ticker",
                    "Model",
                    "target_up_next_session",
                    "predicted_probability",
                    "calibrated_probability",
                ]
            ]
        )
    calibration_dir = results_dir / "calibration"
    calibration_results = pd.DataFrame(rows)
    calibration_results.to_csv(calibration_dir / "calibration_results.csv", index=False)
    calibration_results.to_csv(
        results_dir / "report/final_calibration_table.csv", index=False
    )
    output = pd.concat(calibrated, ignore_index=True)
    output.to_csv(calibration_dir / "calibrated_test_predictions.csv", index=False)
    raw_xgb = output[output["Model"].eq("xgboost")]
    audit_rows = []
    for ticker, group in raw_xgb.groupby("Ticker"):
        y = group["target_up_next_session"].to_numpy()
        p = group["predicted_probability"].to_numpy()
        audit_rows.append(
            {
                "Ticker": ticker,
                "Model": "xgboost",
                "rows": len(group),
                "brier_score": float(brier_score_loss(y, p)),
                "ece": _ece(y, p),
            }
        )
    audit_path = results_dir / "final_audit/test_calibration_summary.csv"
    audit = pd.read_csv(audit_path)
    audit = pd.concat(
        [audit[~audit["Model"].eq("xgboost")], pd.DataFrame(audit_rows)],
        ignore_index=True,
    )
    audit.to_csv(audit_path, index=False)


def _refresh_ensemble(predictions: pd.DataFrame, results_dir: Path) -> pd.DataFrame:
    tabular = predictions[
        predictions["Feature Set"].eq("F1_technical")
        & predictions["Model"].isin(["logistic_regression", "xgboost"])
    ]
    tabular = tabular.pivot(
        index=["Date", "Ticker", "split", "target_up_next_session"],
        columns="Model",
        values="predicted_probability",
    ).reset_index()
    sequence = pd.read_csv(
        results_dir / "models/sequence_model_predictions.csv", parse_dates=["Date"]
    )
    sequence = (
        sequence[["Date", "Ticker", "Split", "Model", "predicted_probability"]]
        .pivot(
            index=["Date", "Ticker", "Split"],
            columns="Model",
            values="predicted_probability",
        )
        .reset_index()
        .rename(columns={"Split": "split"})
    )
    merged = tabular.merge(
        sequence, on=["Date", "Ticker", "split"], how="inner"
    )

    def metric(y: pd.Series, p: pd.Series) -> dict[str, float]:
        return {
            "log_loss": float(log_loss(y, p, labels=[0, 1])),
            "brier_score": float(brier_score_loss(y, p)),
            "accuracy": float(accuracy_score(y, p >= 0.5)),
            "roc_auc": float(roc_auc_score(y, p)),
        }

    rows = []
    validation = merged[merged["split"].eq("validation")]
    weights = np.linspace(0, 1, 101)
    weight = float(
        min(
            weights,
            key=lambda w: log_loss(
                validation["target_up_next_session"],
                w * validation["xgboost"] + (1 - w) * validation["small_gru"],
                labels=[0, 1],
            ),
        )
    )
    for split in ["validation", "test"]:
        current = merged[merged["split"].eq(split)]
        y = current["target_up_next_session"]
        blends = {
            "xgboost": current["xgboost"],
            "small_gru": current["small_gru"],
            "xgboost_gru_equal": (current["xgboost"] + current["small_gru"]) / 2,
            "xgboost_lstm_equal": (current["xgboost"] + current["small_lstm"]) / 2,
            "xgboost_gru_lstm_equal": (
                current["xgboost"]
                + current["small_gru"]
                + current["small_lstm"]
            )
            / 3,
            "xgboost_gru_validation_weighted": weight * current["xgboost"]
            + (1 - weight) * current["small_gru"],
        }
        for name, probability in blends.items():
            rows.append(
                {
                    "Split": split,
                    "Model": name,
                    "Weight": weight
                    if name.endswith("validation_weighted")
                    else np.nan,
                    **metric(y, probability),
                }
            )
    result = pd.DataFrame(rows)
    result.to_csv(results_dir / "analysis/ensemble_metrics.csv", index=False)
    return result

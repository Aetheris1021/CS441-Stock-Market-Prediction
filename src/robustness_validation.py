"""Walk-forward validation and date-block uncertainty analysis."""

import hashlib
import importlib.metadata
import json
import sys
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, brier_score_loss, log_loss, roc_auc_score
from sklearn.pipeline import Pipeline

from result_replay import bootstrap_table
from signal_diagnostics import (
    EARNINGS_FEATURES,
    TARGET_TICKERS,
    TECHNICAL_FEATURES,
    make_logistic,
    make_xgb,
)

WALK_FORWARD_FOLDS = [
    ("2018-2019", "2017-12-31", "2018-01-01", "2019-12-31"),
    ("2020-2021", "2019-12-31", "2020-01-01", "2021-12-31"),
    ("2022-2023", "2021-12-31", "2022-01-01", "2023-12-31"),
    ("2024-2025", "2023-12-31", "2024-01-01", "2025-12-31"),
]


def _feature_sets(panel: pd.DataFrame) -> dict[str, list[str]]:
    market: list[str] = [
        column
        for column in panel.columns
        if isinstance(column, str) and column.startswith("market_")
    ]
    return {
        "F1_technical": TECHNICAL_FEATURES,
        "F2_technical_market": TECHNICAL_FEATURES + market,
        "F3_technical_market_earnings": TECHNICAL_FEATURES
        + market
        + EARNINGS_FEATURES,
    }


def _metrics(y_true: np.ndarray, probability: np.ndarray) -> dict[str, float]:
    probability = np.clip(probability, 1e-6, 1 - 1e-6)
    return {
        "rows": float(len(y_true)),
        "log_loss": float(log_loss(y_true, probability, labels=[0, 1])),
        "brier_score": float(brier_score_loss(y_true, probability)),
        "accuracy": float(accuracy_score(y_true, probability >= 0.5)),
        "roc_auc": float(roc_auc_score(y_true, probability))
        if np.unique(y_true).size == 2
        else np.nan,
    }


def _make_primary_xgboost() -> Pipeline:
    """Match the median-imputation pipeline used in the primary model notebook."""
    return Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("model", make_xgb()),
        ]
    )


def run_walk_forward_validation(
    project_root: Path, output_dir: Path
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Evaluate fixed F1/F2/F3 models on four expanding, pre-2026 folds.

    Training rows are purged unless their next-session label was realized by the
    fold's training cutoff. The 2026 held-out test rows are never used here.
    """
    panel = pd.read_csv(
        project_root / "data" / "processed" / "feature_panel.csv",
        parse_dates=["Date"],
    )
    panel = panel[panel["Ticker"].isin(TARGET_TICKERS)].copy()
    panel = panel.sort_values(["Ticker", "Date"])
    panel["label_realization_date"] = panel.groupby("Ticker")["Date"].shift(-1)
    panel = panel.dropna(subset=["target_up_next_session"]).copy()
    panel["target_up_next_session"] = panel["target_up_next_session"].astype(int)
    features = _feature_sets(panel)

    metric_rows: list[dict[str, object]] = []
    prediction_frames: list[pd.DataFrame] = []
    for fold, train_end_text, validation_start_text, validation_end_text in (
        WALK_FORWARD_FOLDS
    ):
        train_end = pd.Timestamp(train_end_text)
        validation_start = pd.Timestamp(validation_start_text)
        validation_end = pd.Timestamp(validation_end_text)
        for ticker in TARGET_TICKERS:
            ticker_panel = panel[panel["Ticker"].eq(ticker)]
            train = ticker_panel[
                ticker_panel["Date"].le(train_end)
                & ticker_panel["label_realization_date"].le(train_end)
            ].copy()
            validation = ticker_panel[
                ticker_panel["Date"].between(validation_start, validation_end)
                & ticker_panel["label_realization_date"].le(validation_end)
            ].copy()
            if train.empty or validation.empty:
                raise ValueError(f"Empty data in fold {fold} for {ticker}.")
            prevalence = float(train["target_up_next_session"].mean())
            if not 0 < prevalence < 1:
                raise ValueError(f"Single-class training labels in {fold}/{ticker}.")

            prediction_frames.append(
                pd.DataFrame(
                    {
                        "Date": validation["Date"].to_numpy(),
                        "Ticker": ticker,
                        "fold": fold,
                        "Feature Set": "baseline",
                        "Model": "constant_train_prevalence",
                        "target_up_next_session": validation[
                            "target_up_next_session"
                        ].to_numpy(),
                        "predicted_probability": prevalence,
                    }
                )
            )
            metric_rows.append(
                {
                    "fold": fold,
                    "train_end": train_end.date().isoformat(),
                    "validation_start": validation_start.date().isoformat(),
                    "validation_end": validation_end.date().isoformat(),
                    "Ticker": ticker,
                    "Feature Set": "baseline",
                    "Model": "constant_train_prevalence",
                    "train_rows": len(train),
                    **_metrics(
                        validation["target_up_next_session"].to_numpy(),
                        np.full(len(validation), prevalence),
                    ),
                }
            )

            for feature_set, columns in features.items():
                for model_name, model_factory in (
                    ("logistic_regression", make_logistic),
                    ("xgboost", _make_primary_xgboost),
                ):
                    model = model_factory()
                    model.fit(
                        train[columns], train["target_up_next_session"]
                    )
                    probability = model.predict_proba(validation[columns])[:, 1]
                    y_true = validation["target_up_next_session"].to_numpy()
                    prediction_frames.append(
                        pd.DataFrame(
                            {
                                "Date": validation["Date"].to_numpy(),
                                "Ticker": ticker,
                                "fold": fold,
                                "Feature Set": feature_set,
                                "Model": model_name,
                                "target_up_next_session": y_true,
                                "predicted_probability": probability,
                            }
                        )
                    )
                    metric_rows.append(
                        {
                            "fold": fold,
                            "train_end": train_end.date().isoformat(),
                            "validation_start": validation_start.date().isoformat(),
                            "validation_end": validation_end.date().isoformat(),
                            "Ticker": ticker,
                            "Feature Set": feature_set,
                            "Model": model_name,
                            "train_rows": len(train),
                            **_metrics(y_true, probability),
                        }
                    )

    metrics = pd.DataFrame(metric_rows)
    predictions = pd.concat(prediction_frames, ignore_index=True)
    fold_summary = (
        metrics.groupby(["fold", "Feature Set", "Model"], as_index=False)
        .agg(
            tickers=("Ticker", "nunique"),
            rows=("rows", "sum"),
            mean_log_loss=("log_loss", "mean"),
            mean_brier_score=("brier_score", "mean"),
            mean_accuracy=("accuracy", "mean"),
            mean_roc_auc=("roc_auc", "mean"),
        )
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    metrics.to_csv(output_dir / "walk_forward_validation_metrics.csv", index=False)
    predictions.to_csv(
        output_dir / "walk_forward_validation_predictions.csv", index=False
    )
    fold_summary.to_csv(output_dir / "walk_forward_validation_summary.csv", index=False)
    return metrics, predictions, fold_summary


def run_joint_date_block_bootstrap(
    project_root: Path,
    output_dir: Path,
    block_sessions: int = 20,
    repetitions: int = 5000,
    seed: int = 441,
) -> pd.DataFrame:
    """Bootstrap loss differences while sampling dates jointly across tickers."""
    predictions = pd.read_csv(
        project_root / "results" / "analysis" / "model_predictions.csv",
        parse_dates=["Date"],
    )
    predictions = predictions.rename(columns={
        "split": "Split", "target_up_next_session": "y_true"
    })
    result = bootstrap_table(
        predictions, joint=True, block_sessions=block_sessions,
        repetitions=repetitions, seed=seed,
    )
    result = result[[
        "Feature Set", "Model", "Split", "mean_log_loss_difference_vs_baseline",
        "bootstrap_ci_low", "bootstrap_ci_high", "unique_dates", "tickers_per_date",
        "block_sessions", "repetitions",
    ]]
    output_dir.mkdir(parents=True, exist_ok=True)
    result.to_csv(output_dir / "joint_date_block_bootstrap.csv", index=False)
    return result


def run_robustness_analyses(project_root: Path) -> dict[str, pd.DataFrame]:
    output_dir = project_root / "results" / "robustness"
    metrics, predictions, summary = run_walk_forward_validation(
        project_root, output_dir
    )
    bootstrap = run_joint_date_block_bootstrap(project_root, output_dir)
    panel_path = project_root / "data" / "processed" / "feature_panel.csv"
    metadata = {
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "python_version": sys.version.split()[0],
        "package_versions": {
            package: importlib.metadata.version(package)
            for package in ["numpy", "pandas", "scikit-learn", "xgboost"]
        },
        "feature_panel_sha256": hashlib.sha256(panel_path.read_bytes()).hexdigest(),
        "walk_forward_folds": [
            {
                "fold": fold,
                "train_end": train_end,
                "validation_start": validation_start,
                "validation_end": validation_end,
            }
            for fold, train_end, validation_start, validation_end in WALK_FORWARD_FOLDS
        ],
        "walk_forward_models": [
            "constant_train_prevalence",
            "logistic_regression",
            "xgboost",
        ],
        "walk_forward_feature_sets": [
            "F1_technical",
            "F2_technical_market",
            "F3_technical_market_earnings",
        ],
        "walk_forward_train_label_purge": (
            "next-session outcome must be realized by the training cutoff"
        ),
        "held_out_2026_test_used_for_walk_forward": False,
        "bootstrap": {
            "source": "existing results/analysis/model_predictions.csv",
            "jointly_resampled_tickers": TARGET_TICKERS,
            "block_sessions": 20,
            "repetitions": 5000,
            "seed": 441,
        },
    }
    (output_dir / "robustness_run_metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n"
    )
    return {
        "walk_forward_metrics": metrics,
        "walk_forward_predictions": predictions,
        "walk_forward_summary": summary,
        "joint_date_block_bootstrap": bootstrap,
    }

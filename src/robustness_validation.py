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

from evaluation_splits import assign_chronological_splits, read_session_dates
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
    predictions = predictions[
        predictions["Feature Set"].isin(
            [
                "F1_technical",
                "F2_technical_market",
                "F3_technical_market_earnings",
            ]
        )
    ].copy()
    predictions["predicted_probability"] = predictions[
        "predicted_probability"
    ].clip(1e-6, 1 - 1e-6)
    predictions["baseline_probability"] = predictions["baseline_probability"].clip(
        1e-6, 1 - 1e-6
    )
    y = predictions["target_up_next_session"].to_numpy()
    p = predictions["predicted_probability"].to_numpy()
    p0 = predictions["baseline_probability"].to_numpy()
    predictions["loss_difference"] = -(
        y * np.log(p)
        + (1 - y) * np.log(1 - p)
        - y * np.log(p0)
        - (1 - y) * np.log(1 - p0)
    )

    rng = np.random.default_rng(seed)
    rows: list[dict[str, object]] = []
    group_columns = ["Feature Set", "Model", "split"]
    for keys, group in predictions.groupby(group_columns, sort=True):
        daily = group.groupby("Date").agg(
            mean_loss_difference=("loss_difference", "mean"),
            tickers=("Ticker", "nunique"),
        )
        if not daily["tickers"].eq(len(TARGET_TICKERS)).all():
            raise ValueError(f"Incomplete ticker dates in bootstrap group {keys}.")
        values = daily["mean_loss_difference"].to_numpy()
        n_dates = len(values)
        if n_dates < block_sessions:
            raise ValueError(
                f"Too few dates for {block_sessions}-session blocks: {keys}."
            )
        blocks_per_sample = int(np.ceil(n_dates / block_sessions))
        max_start = n_dates - block_sessions
        bootstrap_means = np.empty(repetitions)
        for index in range(repetitions):
            starts = rng.integers(0, max_start + 1, size=blocks_per_sample)
            sampled = np.concatenate(
                [values[start : start + block_sessions] for start in starts]
            )[:n_dates]
            bootstrap_means[index] = sampled.mean()
        feature_set, model_name, split = keys
        rows.append(
            {
                "Feature Set": feature_set,
                "Model": model_name,
                "Split": split,
                "mean_log_loss_difference_vs_baseline": float(values.mean()),
                "bootstrap_ci_low": float(np.quantile(bootstrap_means, 0.025)),
                "bootstrap_ci_high": float(np.quantile(bootstrap_means, 0.975)),
                "unique_dates": n_dates,
                "tickers_per_date": len(TARGET_TICKERS),
                "block_sessions": block_sessions,
                "repetitions": repetitions,
            }
        )

    result = pd.DataFrame(rows)
    output_dir.mkdir(parents=True, exist_ok=True)
    result.to_csv(output_dir / "joint_date_block_bootstrap.csv", index=False)
    return result


def run_validation_reproduction_audit(
    project_root: Path, output_dir: Path
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Refit the original split and compare validation-only saved predictions."""
    panel = pd.read_csv(
        project_root / "data" / "processed" / "feature_panel.csv",
        parse_dates=["Date"],
    )
    panel = panel[panel["Ticker"].isin(TARGET_TICKERS)].copy()
    panel["target_up_next_session"] = pd.to_numeric(
        panel["target_up_next_session"], errors="coerce"
    )
    panel = panel.dropna(subset=["target_up_next_session"]).copy()
    panel["target_up_next_session"] = panel["target_up_next_session"].astype(int)
    panel = assign_chronological_splits(panel, read_session_dates(project_root))
    feature_sets = _feature_sets(panel)

    saved = pd.read_csv(
        project_root / "results" / "analysis" / "model_predictions.csv",
        parse_dates=["Date"],
    )
    saved = saved.loc[saved["split"].eq("validation")].copy()
    saved = saved[
        saved["Feature Set"].isin(feature_sets)
        & saved["Model"].isin(["logistic_regression", "xgboost"])
    ].copy()

    current_frames: list[pd.DataFrame] = []
    for ticker in TARGET_TICKERS:
        ticker_panel = panel[panel["Ticker"].eq(ticker)]
        train = ticker_panel[ticker_panel["split"].eq("train")]
        current_validation = ticker_panel[ticker_panel["split"].eq("validation")]
        for feature_set, columns in feature_sets.items():
            for model_name, factory in (
                ("logistic_regression", make_logistic),
                ("xgboost", _make_primary_xgboost),
            ):
                model = factory()
                model.fit(train[columns], train["target_up_next_session"])
                probability = model.predict_proba(current_validation[columns])[:, 1]
                current_frames.append(
                    pd.DataFrame(
                        {
                            "Date": current_validation["Date"].to_numpy(),
                            "Ticker": ticker,
                            "Feature Set": feature_set,
                            "Model": model_name,
                            "target_up_next_session": current_validation[
                                "target_up_next_session"
                            ].to_numpy(),
                            "current_probability": probability,
                        }
                    )
                )

    current = pd.concat(current_frames, ignore_index=True)
    keys = ["Date", "Ticker", "Feature Set", "Model"]
    saved = saved[
        keys + ["target_up_next_session", "predicted_probability"]
    ]
    saved["predicted_probability"] = saved["predicted_probability"].clip(
        1e-6, 1 - 1e-6
    )
    comparison = current.merge(
        saved,
        on=keys,
        how="outer",
        suffixes=("_current", "_saved"),
        indicator=True,
        validate="one_to_one",
    )
    comparison["absolute_probability_difference"] = (
        comparison["current_probability"] - comparison["predicted_probability"]
    ).abs()
    comparison["target_matches"] = comparison[
        "target_up_next_session_current"
    ].eq(comparison["target_up_next_session_saved"])

    rows: list[dict[str, object]] = []
    for (feature_set, model_name), group in comparison.groupby(
        ["Feature Set", "Model"], sort=True
    ):
        matched = group[group["_merge"].eq("both")]
        rows.append(
            {
                "Feature Set": feature_set,
                "Model": model_name,
                "current_rows": int(group["current_probability"].notna().sum()),
                "saved_validation_rows": int(
                    group["predicted_probability"].notna().sum()
                ),
                "matched_rows": len(matched),
                "current_only_rows": int(group["_merge"].eq("left_only").sum()),
                "saved_only_rows": int(group["_merge"].eq("right_only").sum()),
                "target_mismatches": int((~matched["target_matches"]).sum()),
                "saved_log_loss": float(
                    log_loss(
                        matched["target_up_next_session_saved"],
                        matched["predicted_probability"],
                        labels=[0, 1],
                    )
                ),
                "current_log_loss": float(
                    log_loss(
                        matched["target_up_next_session_current"],
                        matched["current_probability"],
                        labels=[0, 1],
                    )
                ),
                "mean_abs_probability_difference": float(
                    matched["absolute_probability_difference"].mean()
                ),
                "max_abs_probability_difference": float(
                    matched["absolute_probability_difference"].max()
                ),
            }
        )

    audit = pd.DataFrame(rows)
    output_dir.mkdir(parents=True, exist_ok=True)
    current.to_csv(
        output_dir / "current_environment_validation_refit_predictions.csv",
        index=False,
    )
    audit.to_csv(output_dir / "validation_reproduction_audit.csv", index=False)
    return audit, current


def run_xgboost_repeatability_audit(
    project_root: Path,
    output_dir: Path,
    repetitions: int = 5,
) -> pd.DataFrame:
    """Repeat fixed-split XGBoost fits and compare only validation predictions."""
    panel = pd.read_csv(
        project_root / "data" / "processed" / "feature_panel.csv",
        parse_dates=["Date"],
    )
    panel = panel[panel["Ticker"].isin(TARGET_TICKERS)].copy()
    panel["target_up_next_session"] = pd.to_numeric(
        panel["target_up_next_session"], errors="coerce"
    )
    panel = panel.dropna(subset=["target_up_next_session"]).copy()
    panel["target_up_next_session"] = panel["target_up_next_session"].astype(int)
    panel = assign_chronological_splits(panel, read_session_dates(project_root))
    feature_sets = _feature_sets(panel)

    saved = pd.read_csv(
        project_root / "results" / "analysis" / "model_predictions.csv",
        parse_dates=["Date"],
    )
    saved = saved.loc[saved["split"].eq("validation")].copy()
    saved = saved[
        saved["Model"].eq("xgboost") & saved["Feature Set"].isin(feature_sets)
    ].copy()

    rows: list[dict[str, object]] = []
    first_run_predictions: list[pd.DataFrame] = []
    for feature_set, columns in feature_sets.items():
        for ticker in TARGET_TICKERS:
            ticker_panel = panel[panel["Ticker"].eq(ticker)]
            train = ticker_panel[ticker_panel["split"].eq("train")]
            validation = ticker_panel[
                ticker_panel["split"].eq("validation")
            ].sort_values("Date")
            archived = saved[
                saved["Ticker"].eq(ticker)
                & saved["Feature Set"].eq(feature_set)
            ].sort_values("Date")
            current_dates = validation["Date"].reset_index(drop=True)
            archived_dates = archived["Date"].reset_index(drop=True)
            dates_match = current_dates.equals(archived_dates)
            labels_match = (
                dates_match
                and validation["target_up_next_session"]
                .reset_index(drop=True)
                .equals(archived["target_up_next_session"].reset_index(drop=True))
            )
            if not dates_match or not labels_match:
                raise ValueError(
                    f"Validation rows or labels differ for {feature_set}/{ticker}."
                )
            archived_probability = archived["predicted_probability"].to_numpy()
            archived_log_loss = float(
                log_loss(
                    archived["target_up_next_session"],
                    archived_probability,
                    labels=[0, 1],
                )
            )
            first_probability: np.ndarray | None = None

            for repeat in range(1, repetitions + 1):
                model = _make_primary_xgboost()
                model.fit(train[columns], train["target_up_next_session"])
                probability = model.predict_proba(validation[columns])[:, 1]
                if first_probability is None:
                    first_probability = probability.copy()
                    first_run_predictions.append(
                        pd.DataFrame(
                            {
                                "Date": current_dates,
                                "Ticker": ticker,
                                "Feature Set": feature_set,
                                "Model": "xgboost",
                                "target_up_next_session": validation[
                                    "target_up_next_session"
                                ].to_numpy(),
                                "predicted_probability": probability,
                            }
                        )
                    )
                rows.append(
                    {
                        "Feature Set": feature_set,
                        "Ticker": ticker,
                        "repeat": repeat,
                        "train_rows": len(train),
                        "validation_rows": len(validation),
                        "dates_match_archived": dates_match,
                        "labels_match_archived": labels_match,
                        "log_loss": float(
                            log_loss(
                                validation["target_up_next_session"],
                                probability,
                                labels=[0, 1],
                            )
                        ),
                        "max_abs_diff_vs_repeat_1": float(
                            np.max(np.abs(probability - first_probability))
                        ),
                        "mean_abs_diff_vs_archived": float(
                            np.mean(np.abs(probability - archived_probability))
                        ),
                        "max_abs_diff_vs_archived": float(
                            np.max(np.abs(probability - archived_probability))
                        ),
                        "archived_log_loss": archived_log_loss,
                    }
                )

    result = pd.DataFrame(rows)
    first_predictions = pd.concat(first_run_predictions, ignore_index=True)
    output_dir.mkdir(parents=True, exist_ok=True)
    result.to_csv(output_dir / "xgboost_reproducibility_runs.csv", index=False)
    first_predictions.to_csv(
        output_dir / "xgboost_repeat_1_validation_predictions.csv", index=False
    )
    model = _make_primary_xgboost()
    metadata = {
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "python_version": sys.version.split()[0],
        "package_versions": {
            package: importlib.metadata.version(package)
            for package in ["numpy", "pandas", "scikit-learn", "xgboost"]
        },
        "feature_panel_sha256": hashlib.sha256(
            (project_root / "data" / "processed" / "feature_panel.csv").read_bytes()
        ).hexdigest(),
        "model_parameters": model.named_steps["model"].get_params(),
        "training_rows_date_cutoff": pd.Timestamp("2023-12-31").date().isoformat(),
        "validation_date_range": [
            pd.Timestamp("2024-01-01").date().isoformat(),
            pd.Timestamp("2025-12-31").date().isoformat(),
        ],
        "repetitions_per_ticker_feature_set": repetitions,
        "ticker_count": len(TARGET_TICKERS),
        "feature_set_count": len(feature_sets),
        "held_out_2026_test_refit_or_scored": False,
    }
    (output_dir / "xgboost_reproducibility_metadata.json").write_text(
        json.dumps(metadata, indent=2, default=str) + "\n"
    )
    return result


def run_robustness_analyses(project_root: Path) -> dict[str, pd.DataFrame]:
    output_dir = project_root / "results" / "robustness"
    metrics, predictions, summary = run_walk_forward_validation(
        project_root, output_dir
    )
    bootstrap = run_joint_date_block_bootstrap(project_root, output_dir)
    reproduction_audit, current_validation_predictions = (
        run_validation_reproduction_audit(project_root, output_dir)
    )
    xgboost_repeatability = run_xgboost_repeatability_audit(
        project_root, output_dir
    )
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
        "validation_reproduction_audit": {
            "saved_predictions_filtered_to": "validation only",
            "refit_train_cutoff": "2023-12-31",
            "validation_range": ["2024-01-01", "2025-12-31"],
            "test_model_refit": False,
            "archived_writer": (
                "commit 4a01370, pre-merge notebook, cell 4"
            ),
            "archived_writer_config_matches_current_primary_pipeline": True,
            "archived_notebook_execution_metadata_recorded": False,
            "archived_xgboost_runtime_version_recorded": False,
        },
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
        "validation_reproduction_audit": reproduction_audit,
        "current_validation_predictions": current_validation_predictions,
        "xgboost_repeatability": xgboost_repeatability,
    }

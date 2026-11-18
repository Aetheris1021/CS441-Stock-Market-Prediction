"""Diagnostics for label quality, feature stability, model fit, and horizons."""

from itertools import product
from pathlib import Path
from typing import cast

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
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from evaluation_splits import assign_chronological_splits, read_session_dates

TARGET_TICKERS = ["AAPL", "MSFT", "NVDA"]
TRAIN_END = pd.Timestamp("2023-12-31")
VALIDATION_END = pd.Timestamp("2025-12-31")
TEST_START = pd.Timestamp("2026-01-01")
TEST_CUTOFF = pd.Timestamp("2026-11-16")

TECHNICAL_FEATURES = [
    "return_1d",
    "return_5d",
    "return_20d",
    "range_ratio",
    "close_to_ma_10",
    "close_to_ma_20",
    "close_to_ma_50",
    "rolling_volatility_20d",
    "volume_ratio_20d",
    "rsi_14",
    "macd",
    "macd_signal",
    "macd_histogram",
]
EARNINGS_FEATURES = ["earnings_event", "earnings_surprise", "earnings_surprise_pct"]


def assign_split(date: pd.Timestamp) -> str:
    if date <= TRAIN_END:
        return "train"
    if date <= VALIDATION_END:
        return "validation"
    if TEST_START <= date <= TEST_CUTOFF:
        return "test"
    return "excluded"


def load_panel(project_root: Path) -> pd.DataFrame:
    panel = pd.read_csv(
        project_root / "data" / "processed" / "feature_panel.csv", parse_dates=["Date"]
    )
    panel = panel[panel["Ticker"].isin(TARGET_TICKERS)].copy()
    return assign_chronological_splits(panel, read_session_dates(project_root))


def f3_columns(panel: pd.DataFrame) -> list[str]:
    market = [column for column in panel.columns if column.startswith("market_")]
    return TECHNICAL_FEATURES + market + EARNINGS_FEATURES


def metric_row(y_true: pd.Series, probability: np.ndarray) -> dict[str, float]:
    predicted = (probability >= 0.5).astype(int)
    return {
        "rows": float(len(y_true)),
        "log_loss": float(log_loss(y_true, probability, labels=[0, 1])),
        "brier_score": float(brier_score_loss(y_true, probability)),
        "accuracy": float(accuracy_score(y_true, predicted)),
        "f1": float(f1_score(y_true, predicted, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, probability))
        if y_true.nunique() == 2
        else np.nan,
    }


def make_xgb(**overrides: object) -> XGBClassifier:
    params: dict[str, object] = {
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
    }
    params.update(overrides)
    return XGBClassifier(**params)


def make_logistic() -> Pipeline:
    return Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("model", LogisticRegression(C=0.1, max_iter=2000, random_state=441)),
        ]
    )


def run_label_audit(
    panel: pd.DataFrame, project_root: Path, output_dir: Path
) -> pd.DataFrame:
    rows = []
    for ticker in TARGET_TICKERS:
        raw = pd.read_csv(
            project_root / "data" / "raw" / "market" / f"{ticker}.csv",
            parse_dates=["Date"],
        )
        raw = raw.sort_values("Date").copy()
        expected = raw["Adj Close"].shift(-1).gt(raw["Adj Close"])
        expected = expected.where(
            raw["Adj Close"].notna() & raw["Adj Close"].shift(-1).notna()
        )
        observed = panel.loc[
            panel["Ticker"].eq(ticker), ["Date", "target_up_next_session"]
        ]
        check = observed.merge(
            raw[["Date"]].assign(expected=expected), on="Date", how="left"
        )
        comparable = check.dropna(subset=["target_up_next_session", "expected"])
        rows.append(
            {
                "Ticker": ticker,
                "panel_rows": len(check),
                "comparable_rows": len(comparable),
                "target_missing": int(check["target_up_next_session"].isna().sum()),
                "raw_label_missing": int(check["expected"].isna().sum()),
                "label_mismatches": int(
                    (
                        comparable["target_up_next_session"].astype(int)
                        != comparable["expected"].astype(int)
                    ).sum()
                ),
            }
        )
    result = pd.DataFrame(rows)
    result.to_csv(output_dir / "label_audit.csv", index=False)
    return result


def run_feature_audit(
    panel: pd.DataFrame, columns: list[str], output_dir: Path
) -> tuple[pd.DataFrame, pd.DataFrame]:
    usable = panel[panel["split"].isin(["train", "validation", "test"])].copy()
    missing = pd.DataFrame(
        {
            "feature": columns,
            "missing_rate_all": [usable[c].isna().mean() for c in columns],
            "missing_rate_train": [
                usable.loc[usable["split"].eq("train"), c].isna().mean()
                for c in columns
            ],
        }
    )
    train = usable[usable["split"].eq("train")]
    validation = usable[usable["split"].eq("validation")]
    stability_rows = []
    for column in columns:
        train_mean = train[column].mean()
        train_std = train[column].std()
        validation_mean = validation[column].mean()
        stability_rows.append(
            {
                "feature": column,
                "train_mean": train_mean,
                "validation_mean": validation_mean,
                "train_std": train_std,
                "standardized_mean_shift": abs(validation_mean - train_mean) / train_std
                if train_std
                else np.nan,
            }
        )
    stability = pd.DataFrame(stability_rows).sort_values(
        "standardized_mean_shift", ascending=False
    )
    corr = usable[columns].corr().abs()
    pairs = []
    for left, right in product(columns, columns):
        correlation_value = cast(float, corr.at[left, right])
        if left < right and correlation_value >= 0.95:
            pairs.append(
                {
                    "feature_a": left,
                    "feature_b": right,
                    "absolute_correlation": correlation_value,
                }
            )
    high_corr = pd.DataFrame(pairs).sort_values("absolute_correlation", ascending=False)
    missing.to_csv(output_dir / "feature_missingness.csv", index=False)
    stability.to_csv(output_dir / "feature_stability.csv", index=False)
    high_corr.to_csv(output_dir / "high_correlation_pairs.csv", index=False)
    return stability, high_corr


def evaluate_per_ticker(
    panel: pd.DataFrame, columns: list[str], output_dir: Path
) -> pd.DataFrame:
    rows = []
    for ticker in TARGET_TICKERS:
        ticker_data = panel[
            (panel["Ticker"].eq(ticker))
            & panel["split"].isin(["train", "validation", "test"])
        ].copy()
        train = ticker_data[ticker_data["split"].eq("train")].dropna(
            subset=["target_up_next_session"]
        )
        model = make_xgb()
        model.fit(train[columns], train["target_up_next_session"])
        for split in ["train", "validation", "test"]:
            current = ticker_data[ticker_data["split"].eq(split)].dropna(
                subset=["target_up_next_session"]
            )
            probability = model.predict_proba(current[columns])[:, 1]
            rows.append(
                {
                    "Ticker": ticker,
                    "Split": split,
                    **metric_row(current["target_up_next_session"], probability),
                }
            )
    result = pd.DataFrame(rows)
    result.to_csv(output_dir / "training_validation_gap.csv", index=False)
    return result


def run_xgb_tuning(
    panel: pd.DataFrame, columns: list[str], output_dir: Path
) -> tuple[pd.DataFrame, pd.DataFrame]:
    candidates = list(product([2, 3], [0.03, 0.05], [1.0, 10.0]))
    tuning_rows = []
    for depth, learning_rate, reg_lambda in candidates:
        ticker_losses = []
        for ticker in TARGET_TICKERS:
            ticker_data = panel[
                (panel["Ticker"].eq(ticker))
                & panel["split"].isin(["train", "validation"])
            ].dropna(subset=["target_up_next_session"])
            train = ticker_data[ticker_data["split"].eq("train")]
            validation = ticker_data[ticker_data["split"].eq("validation")]
            model = make_xgb(
                max_depth=depth, learning_rate=learning_rate, reg_lambda=reg_lambda
            )
            model.fit(train[columns], train["target_up_next_session"])
            probability = model.predict_proba(validation[columns])[:, 1]
            ticker_losses.append(
                log_loss(
                    validation["target_up_next_session"], probability, labels=[0, 1]
                )
            )
        tuning_rows.append(
            {
                "max_depth": depth,
                "learning_rate": learning_rate,
                "reg_lambda": reg_lambda,
                "validation_log_loss_mean": float(np.mean(ticker_losses)),
            }
        )
    tuning = pd.DataFrame(tuning_rows).sort_values("validation_log_loss_mean")
    best = tuning.iloc[0].to_dict()
    rows = []
    for ticker in TARGET_TICKERS:
        ticker_data = panel[
            (panel["Ticker"].eq(ticker))
            & panel["split"].isin(["train", "validation", "test"])
        ].dropna(subset=["target_up_next_session"])
        train = ticker_data[ticker_data["split"].eq("train")]
        test = ticker_data[ticker_data["split"].eq("test")]
        model = make_xgb(
            max_depth=int(best["max_depth"]),
            learning_rate=float(best["learning_rate"]),
            reg_lambda=float(best["reg_lambda"]),
        )
        model.fit(train[columns], train["target_up_next_session"])
        probability = model.predict_proba(test[columns])[:, 1]
        rows.append(
            {
                "Ticker": ticker,
                "selected_by": "validation_only",
                **best,
                **metric_row(test["target_up_next_session"], probability),
            }
        )
    selected_test = pd.DataFrame(rows)
    tuning.to_csv(output_dir / "xgb_validation_tuning.csv", index=False)
    selected_test.to_csv(output_dir / "xgb_selected_test_metrics.csv", index=False)
    return tuning, selected_test


def run_pooled(
    panel: pd.DataFrame, columns: list[str], output_dir: Path
) -> pd.DataFrame:
    pooled = (
        panel[panel["split"].isin(["train", "validation", "test"])]
        .dropna(subset=["target_up_next_session"])
        .copy()
    )
    for ticker in TARGET_TICKERS:
        pooled[f"ticker_{ticker}"] = pooled["Ticker"].eq(ticker).astype(int)
    pooled_columns = columns + [f"ticker_{ticker}" for ticker in TARGET_TICKERS]
    rows = []
    models = {"pooled_logistic": make_logistic(), "pooled_xgboost": make_xgb()}
    train = pooled[pooled["split"].eq("train")]
    for model_name, model in models.items():
        model.fit(train[pooled_columns], train["target_up_next_session"])
        for split in ["validation", "test"]:
            current = pooled[pooled["split"].eq(split)]
            probability = model.predict_proba(current[pooled_columns])[:, 1]
            rows.append(
                {
                    "Model": model_name,
                    "Split": split,
                    **metric_row(current["target_up_next_session"], probability),
                }
            )
    result = pd.DataFrame(rows)
    result.to_csv(output_dir / "pooled_diagnostics.csv", index=False)
    return result


def run_horizon_comparison(
    panel: pd.DataFrame, columns: list[str], output_dir: Path
) -> pd.DataFrame:
    rows = []
    source = panel.sort_values(["Ticker", "Date"]).copy()
    for horizon in [1, 3, 5]:
        future_close = source.groupby("Ticker")["adjusted_close"].shift(-horizon)
        label_end_date = source.groupby("Ticker")["Date"].shift(-horizon)
        observed = future_close.notna() & source["adjusted_close"].notna()
        source[f"target_h{horizon}"] = future_close.gt(source["adjusted_close"]).where(
            observed
        )
        horizon_data = source[source["Date"].le(TEST_CUTOFF)].copy()
        horizon_data = horizon_data.dropna(subset=[f"target_h{horizon}"])
        horizon_data["target"] = horizon_data[f"target_h{horizon}"].astype(int)
        horizon_data["horizon_split"] = horizon_data["Date"].map(assign_split)
        train_crossing = horizon_data["horizon_split"].eq("train") & label_end_date.loc[
            horizon_data.index
        ].gt(TRAIN_END)
        validation_crossing = horizon_data["horizon_split"].eq(
            "validation"
        ) & label_end_date.loc[horizon_data.index].gt(VALIDATION_END)
        horizon_data.loc[train_crossing | validation_crossing, "horizon_split"] = (
            "purged"
        )
        for ticker in TARGET_TICKERS:
            ticker_data = horizon_data[
                (horizon_data["Ticker"].eq(ticker))
                & horizon_data["horizon_split"].isin(["train", "validation", "test"])
            ]
            train = ticker_data[ticker_data["horizon_split"].eq("train")]
            model = make_xgb()
            model.fit(train[columns], train["target"])
            for split in ["validation", "test"]:
                current = ticker_data[ticker_data["horizon_split"].eq(split)]
                probability = model.predict_proba(current[columns])[:, 1]
                rows.append(
                    {
                        "horizon_sessions": horizon,
                        "Ticker": ticker,
                        "Split": split,
                        **metric_row(current["target"], probability),
                    }
                )
    result = pd.DataFrame(rows)
    result.to_csv(output_dir / "horizon_comparison.csv", index=False)
    return result


def run_all(project_root: Path) -> dict[str, pd.DataFrame]:
    output_dir = project_root / "results" / "signal_diagnostics"
    output_dir.mkdir(parents=True, exist_ok=True)
    panel = load_panel(project_root)
    columns = f3_columns(panel)
    label_audit = run_label_audit(panel, project_root, output_dir)
    stability, high_corr = run_feature_audit(panel, columns, output_dir)
    gap = evaluate_per_ticker(panel, columns, output_dir)
    tuning, selected_test = run_xgb_tuning(panel, columns, output_dir)
    pooled = run_pooled(panel, columns, output_dir)
    horizons = run_horizon_comparison(panel, columns, output_dir)
    return {
        "label_audit": label_audit,
        "feature_stability": stability,
        "high_correlation": high_corr,
        "training_validation_gap": gap,
        "xgb_tuning": tuning,
        "selected_test": selected_test,
        "pooled": pooled,
        "horizons": horizons,
    }


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    outputs = run_all(root)
    for name, frame in outputs.items():
        print(f"\n## {name}\n{frame.head(20).to_string(index=False)}")

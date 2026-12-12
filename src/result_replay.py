"""Rebuild report artifacts from saved predictions without training or raw data."""

from io import BytesIO
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score, brier_score_loss, f1_score, log_loss, roc_auc_score,
)

METRICS = ["log_loss", "brier_score", "accuracy", "f1", "roc_auc"]
GROUPS = ["Feature Set", "Model", "Ticker", "Split"]
TARGET_TICKERS = ["AAPL", "MSFT", "NVDA"]


def metric_values(y, probability):
    """The frozen probability scoring convention, with a 0.5 decision threshold."""
    p = np.clip(np.asarray(probability, dtype=float), 1e-6, 1 - 1e-6)
    return {
        "log_loss": float(log_loss(y, p, labels=[0, 1])),
        "brier_score": float(brier_score_loss(y, p)),
        "accuracy": float(accuracy_score(y, p >= 0.5)),
        "f1": float(f1_score(y, p >= 0.5, zero_division=0)),
        "roc_auc": float(roc_auc_score(y, p)) if np.unique(y).size == 2 else np.nan,
    }


def expected_calibration_error(y, probability, bins=10):
    """Equal-count bins, breaking probability ties by original row order."""
    frame = pd.DataFrame({"y": np.asarray(y), "p": np.asarray(probability)})
    frame["bin"] = pd.qcut(
        frame["p"].rank(method="first"), q=bins, labels=False, duplicates="drop"
    )
    groups = frame.groupby("bin").agg(
        mean_p=("p", "mean"), mean_y=("y", "mean"), n=("y", "size")
    )
    error = (groups.mean_p - groups.mean_y).abs()
    return float((groups["n"] / len(frame) * error).sum())


def read_predictions(path, sequence=False):
    frame = pd.read_csv(path).rename(columns={
        "split": "Split",
        "target_up_next_session": "y_true",
        "probability": "predicted_probability",
    })
    if "Split" not in frame and "fold" in frame:
        frame["Split"] = frame["fold"]
    if sequence:
        frame["Feature Set"] = "F1_technical"
    if frame.duplicated(["Date", *GROUPS]).any():
        raise ValueError(f"Duplicate predictions in {path}")
    valid_labels = frame.y_true.isin([0, 1]).all()
    valid_probabilities = frame.predicted_probability.between(0, 1).all()
    if not valid_labels or not valid_probabilities:
        raise ValueError(f"Invalid labels or probabilities in {path}")
    return frame


def grouped_metrics(predictions):
    rows = []
    for keys, group in predictions.groupby(GROUPS, sort=True):
        row = dict(zip(GROUPS, keys))
        row["Rows"] = len(group)
        row.update(metric_values(group.y_true, group.predicted_probability))
        rows.append(row)
    return pd.DataFrame(rows)


def verify_labels(predictions, reference, matched_dates=False):
    """Compare labels by stock/date; daily primary families also require identical dates."""
    index = ["Date", "Ticker"]
    columns = ["y_true"] if matched_dates else ["y_true", "Split"]
    expected = reference.set_index(index)[columns].sort_index()
    for keys, group in predictions.groupby(["Feature Set", "Model"], sort=True):
        actual = group.set_index(index)[columns].sort_index()
        target = expected.reindex(actual.index) if matched_dates else expected
        pd.testing.assert_frame_equal(
            actual, target, check_dtype=False, obj=f"Labels/dates for {keys}"
        )


def verify_metric_source(actual, saved, keys=GROUPS):
    """Fail before writing when canonical scores disagree with their predictions."""
    columns = [c for c in ["Rows", *METRICS] if c in saved]
    left = actual.set_index(keys).sort_index()[columns]
    right = saved.set_index(keys).sort_index()[columns]
    pd.testing.assert_frame_equal(left, right, check_dtype=False, atol=2e-7, rtol=0)


def macro_table(metrics):
    rows = []
    columns = ["Split", "Feature Set", "Model"]
    for keys, group in metrics.groupby(columns, sort=True):
        row = dict(zip(columns, keys))
        row.update(
            n_tickers=group.Ticker.nunique(),
            n_predictions=int(group.Rows.sum()),
            auc_tickers=int(group.roc_auc.notna().sum()),
        )
        row.update({name: group[name].mean() for name in METRICS})
        rows.append(row)
    return pd.DataFrame(rows)


def loss_differences(predictions, epsilon=1e-6):
    y = predictions.y_true.to_numpy()
    p = predictions.predicted_probability.clip(epsilon, 1 - epsilon).to_numpy()
    p0 = predictions.baseline_probability.clip(epsilon, 1 - epsilon).to_numpy()
    result = predictions.copy()
    result["loss_difference"] = -(
        y * np.log(p) + (1 - y) * np.log(1 - p)
        - y * np.log(p0) - (1 - y) * np.log(1 - p0)
    )
    return result


def bootstrap_table(predictions, joint, block_sessions=20, repetitions=None, seed=441):
    """Replay moving joint blocks or historical nonoverlapping per-stock blocks."""
    frame = loss_differences(predictions, epsilon=1e-6 if joint else 1e-15)
    keys = ["Feature Set", "Model", "Split"] if joint else GROUPS
    rng = np.random.default_rng(seed)
    if repetitions is None:
        repetitions = 5000 if joint else 1000
    rows = []
    for values, group in frame.groupby(keys, sort=True):
        if joint and not group.groupby("Date").Ticker.nunique().eq(3).all():
            raise ValueError(f"Incomplete three-stock dates: {values}")
        daily = group.groupby("Date").loss_difference.mean().to_numpy()
        count = len(daily)
        if count < block_sessions:
            raise ValueError(f"Too few dates for {block_sessions}-session blocks: {values}")
        block_count = int(np.ceil(count / block_sessions))
        samples = np.empty(repetitions)
        if joint:
            for i in range(repetitions):
                starts = rng.integers(0, count - block_sessions + 1, size=block_count)
                sample = np.concatenate([daily[start:start + block_sessions] for start in starts])
                samples[i] = sample[:count].mean()
        else:
            # The original per-stock analysis restarted seed 441 for each group.
            stock_rng = np.random.default_rng(seed)
            blocks = [daily[start:start + block_sessions] for start in range(0, count, block_sessions)]
            for i in range(repetitions):
                chosen = stock_rng.integers(0, len(blocks), size=len(blocks))
                sample = np.concatenate([blocks[index] for index in chosen])
                samples[i] = sample[:count].mean()
        row = dict(zip(keys, values))
        row.update(
            mean_log_loss_difference_vs_baseline=daily.mean(),
            bootstrap_ci_low=np.quantile(samples, .025),
            bootstrap_ci_high=np.quantile(samples, .975),
        )
        row.update(unique_dates=count, block_sessions=block_sessions, repetitions=repetitions)
        if joint:
            row["tickers_per_date"] = 3
        else:
            row["Rows"] = len(group)
        rows.append(row)
    return pd.DataFrame(rows)


def reliability_bins(predictions):
    rows = []
    for keys, group in predictions.groupby(GROUPS, sort=True):
        group = group.copy()
        group["probability_bin"] = pd.qcut(
            group.predicted_probability.rank(method="first"), 5, labels=False
        )
        bins = group.groupby("probability_bin").agg(
            mean_predicted_probability=("predicted_probability", "mean"),
            observed_positive_rate=("y_true", "mean"), rows=("y_true", "size"),
        )
        for number, row in bins.iterrows():
            rows.append(dict(zip(GROUPS, keys), probability_bin=number, **row.to_dict()))
    return pd.DataFrame(rows).rename(columns={"Split": "split"})


def reliability_png(bins):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    figure = Figure(figsize=(10, 3.6), layout="constrained")
    FigureCanvasAgg(figure)
    for axis, ticker in zip(figure.subplots(1, 3), ["AAPL", "MSFT", "NVDA"]):
        axis.plot([0, 1], [0, 1], color="0.6", linestyle="--", label="Perfect calibration")
        current = bins[
            bins.Ticker.eq(ticker) & bins.split.eq("validation")
            & bins["Feature Set"].eq("F1_technical")
        ]
        for model, group in current.groupby("Model", sort=True):
            axis.plot(
                group.mean_predicted_probability, group.observed_positive_rate,
                marker="o", label=model.replace("_", " "),
            )
        axis.set(
            title=ticker, xlabel="Mean predicted probability", xlim=(0, 1), ylim=(0, 1)
        )
        axis.grid(alpha=.2)
    figure.axes[0].set_ylabel("Observed upward fraction")
    figure.axes[-1].legend(fontsize=7, loc="lower right")
    figure.suptitle("F1 validation reliability · five equal-count bins per stock", fontsize=11)
    buffer = BytesIO()
    figure.savefig(buffer, format="png", dpi=160, metadata={"Software": "CS441 results replay"})
    return buffer.getvalue()


def write_baseline_results(panel: pd.DataFrame, results_dir: Path) -> None:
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
                        **metric_values(y, probability),
                    }
                )
    baseline = pd.DataFrame(baseline_rows)
    baseline_path = results_dir / "baselines" / "baseline_metrics.csv"
    baseline_path.parent.mkdir(parents=True, exist_ok=True)
    baseline.to_csv(baseline_path, index=False)


def ensemble_metrics(predictions: pd.DataFrame, results_dir: Path) -> pd.DataFrame:
    """Score the frozen blend definitions from saved row probabilities, without writing."""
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
    return result


def build_report_artifacts(project_root):
    """Return derived file bytes after validating available row-level evidence."""
    results = project_root / "results"
    artifacts = {}

    def add(path, table):
        artifacts[path] = table.to_csv(index=False).encode()

    tabular = read_predictions(results / "analysis/model_predictions.csv")
    sequence = read_predictions(results / "models/sequence_model_predictions.csv", sequence=True)
    tabular_metrics = grouped_metrics(tabular)
    sequence_metrics = grouped_metrics(sequence)
    saved_tabular = pd.read_csv(results / "models/logistic_boosted_tree_metrics.csv")
    verify_metric_source(tabular_metrics, saved_tabular)
    saved_sequence = pd.read_csv(results / "models/sequence_model_metrics.csv")
    saved_sequence["Feature Set"] = "F1_technical"
    verify_metric_source(sequence_metrics, saved_sequence)
    reference = tabular[tabular.Model.eq("xgboost") & tabular["Feature Set"].eq("F1_technical")]
    verify_labels(tabular, reference)
    verify_labels(sequence, reference)
    # Validate blends with the same implementation used by the training workflow.
    ensemble_input = tabular.rename(columns={"Split": "split", "y_true": "target_up_next_session"})
    ensemble_input["Date"] = pd.to_datetime(ensemble_input["Date"])
    ensemble = ensemble_metrics(ensemble_input, results)
    ensemble_keys = ["Split", "Model"]
    saved_ensemble = pd.read_csv(results / "analysis/ensemble_metrics.csv")
    pd.testing.assert_frame_equal(
        ensemble.set_index(ensemble_keys).sort_index(),
        saved_ensemble.set_index(ensemble_keys).sort_index(),
        check_dtype=False, atol=2e-7, rtol=0,
    )
    baseline_rows = []
    for keys, group in reference.groupby(["Ticker", "Split"], sort=True):
        for model in ["constant_train_prevalence", "majority_class"]:
            p = group.baseline_probability.to_numpy()
            if model == "majority_class":
                p = (p >= .5).astype(float)
            row = dict(zip(["Ticker", "Split"], keys))
            row.update(Model=model, Rows=len(group))
            row["Feature Set"] = "baseline"
            row.update(metric_values(group.y_true, p))
            baseline_rows.append(row)
    baseline = pd.DataFrame(baseline_rows)
    split_rows = []
    training_counts = pd.read_csv(results / "signal_diagnostics/training_validation_gap.csv")
    for ticker, group in reference.groupby("Ticker", sort=True):
        count = training_counts.loc[
            training_counts.Ticker.eq(ticker) & training_counts.Split.eq("train"), "rows"
        ].item()
        prevalence = group.baseline_probability.unique()
        if len(prevalence) != 1:
            raise ValueError(f"Inconsistent training prevalence for {ticker}")
        split_rows.append({
            "Ticker": ticker, "split": "train", "rows": int(count),
            "positive_rate": prevalence[0],
        })
        for split, current in group.groupby("Split", sort=True):
            split_rows.append({
                "Ticker": ticker, "split": split, "rows": len(current),
                "positive_rate": current.y_true.mean(),
            })
    add("baselines/split_summary.csv", pd.DataFrame(split_rows).sort_values(["Ticker", "split"]))
    verify_metric_source(
        baseline, pd.read_csv(results / "baselines/baseline_metrics.csv"),
        keys=["Ticker", "Split", "Model"],
    )
    # Majority is a hard-label comparator, not a meaningful probability forecast.
    baseline.loc[
        baseline.Model.eq("majority_class"), ["log_loss", "brier_score", "roc_auc"]
    ] = np.nan
    combined = pd.concat([baseline, tabular_metrics, sequence_metrics], ignore_index=True)
    add("report/final_primary_model_table.csv", macro_table(combined))

    for folder in ["enhanced_ablation", "sec_ablation", "news_ablation"]:
        predictions = read_predictions(results / folder / f"{folder}_predictions.csv")
        verify_labels(predictions, reference, matched_dates=True)
        metrics = grouped_metrics(predictions)
        verify_metric_source(metrics, pd.read_csv(results / folder / f"{folder}_metrics.csv"))
        if folder == "news_ablation":
            table = macro_table(metrics)
            # Only one ticker has both classes; retain auc_tickers, not a headline AUC.
            table["roc_auc"] = np.nan
            add("report/final_news_ablation_table.csv", table)

    calibrated = pd.read_csv(results / "calibration/calibrated_test_predictions.csv")
    calibration_rows = []
    raw_calibration = calibrated.rename(columns={"target_up_next_session": "y_true"})
    raw_calibration["Feature Set"] = "F1_technical"
    raw_calibration["Split"] = "test"
    verify_labels(raw_calibration, reference[reference.Split.eq("test")])
    probability_keys = ["Date", "Ticker", "Model"]
    primary_calibration = tabular[
        tabular.Split.eq("test") & tabular["Feature Set"].eq("F1_technical")
    ]
    pd.testing.assert_series_equal(
        calibrated.set_index(probability_keys).predicted_probability.sort_index(),
        primary_calibration.set_index(probability_keys).predicted_probability.sort_index(),
        atol=1e-12, rtol=0,
    )
    for keys, group in calibrated.groupby(["Ticker", "Model"], sort=True):
        for kind, column in [
            ("raw", "predicted_probability"), ("platt_calibrated", "calibrated_probability")
        ]:
            scores = metric_values(group.target_up_next_session, group[column])
            row = dict(zip(["Ticker", "Model"], keys))
            row.update(
                Probability=kind, Rows=len(group), log_loss=scores["log_loss"],
                brier_score=scores["brier_score"],
                ece=expected_calibration_error(group.target_up_next_session, group[column]),
            )
            calibration_rows.append(row)
    calibration = pd.DataFrame(calibration_rows)
    keys = ["Ticker", "Model", "Probability"]
    saved_calibration = pd.read_csv(results / "calibration/calibration_results.csv")
    pd.testing.assert_frame_equal(
        calibration.set_index(keys).sort_index(),
        saved_calibration.set_index(keys).sort_index(),
        check_dtype=False, atol=2e-7, rtol=0,
    )
    # The full training-volatility series is not shipped; replay the frozen regime summary.
    regimes = pd.read_csv(results / "final_audit/test_regime_summary.csv")
    primary_test = tabular[
        tabular.Split.eq("test") & tabular["Feature Set"].eq("F1_technical")
    ]
    for model, group in regimes.groupby("Model", sort=True):
        current = primary_test[primary_test.Model.eq(model)]
        if group.rows.sum() != len(current):
            raise ValueError(f"Regime row counts disagree for {model}")
        scores = metric_values(current.y_true, current.predicted_probability)
        for metric in ["log_loss", "brier_score", "accuracy"]:
            weighted = np.average(group[metric], weights=group.rows)
            np.testing.assert_allclose(weighted, scores[metric], atol=2e-7, rtol=0)
    bins = reliability_bins(tabular)
    add("analysis/reliability_summary.csv", bins)
    artifacts["analysis/validation_reliability.png"] = reliability_png(bins)
    add("analysis/block_bootstrap_loss_differences.csv", bootstrap_table(tabular, joint=False))
    joint = bootstrap_table(tabular, joint=True)
    columns = pd.read_csv(results / "robustness/joint_date_block_bootstrap.csv")
    pd.testing.assert_frame_equal(
        joint[columns.columns], columns, check_dtype=False, atol=1e-12, rtol=0
    )
    walk = read_predictions(results / "robustness/walk_forward_validation_predictions.csv")
    walk_metrics = grouped_metrics(walk)
    saved_walk = pd.read_csv(results / "robustness/walk_forward_validation_metrics.csv")
    saved_walk = saved_walk.rename(columns={"fold": "Split", "rows": "Rows"})
    verify_metric_source(walk_metrics, saved_walk)
    for _, fold in walk.groupby("Split", sort=True):
        baseline_fold = fold[fold.Model.eq("constant_train_prevalence")]
        verify_labels(fold, baseline_fold)
    walk_summary = macro_table(walk_metrics).rename(columns={
        "Split": "fold", "n_tickers": "tickers", "n_predictions": "rows",
        **{metric: "mean_" + metric for metric in METRICS},
    })
    saved_walk_summary = pd.read_csv(results / "robustness/walk_forward_validation_summary.csv")
    keys = ["fold", "Feature Set", "Model"]
    pd.testing.assert_frame_equal(
        walk_summary[saved_walk_summary.columns].set_index(keys).sort_index(),
        saved_walk_summary.set_index(keys).sort_index(),
        check_dtype=False, atol=2e-7, rtol=0,
    )
    return artifacts


def replay_results(project_root, check=False):
    """Write derived artifacts, or reject stale outputs without modifying them."""
    artifacts = build_report_artifacts(project_root)
    changed = []
    for relative, content in artifacts.items():
        path = project_root / "results" / relative
        if not path.exists() or path.read_bytes() != content:
            changed.append(relative)
    if check and changed:
        raise ValueError("Stale report artifacts: " + ", ".join(changed))
    if not check:
        for relative, content in artifacts.items():
            path = project_root / "results" / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(content)
    action = "Verified" if check else "Replayed"
    print(f"{action} {len(artifacts)} derived artifacts; no training or canonical prediction writes.")
    return artifacts


def main():
    import argparse

    parser = argparse.ArgumentParser(description="Replay report artifacts from frozen predictions; never trains models.")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--replay", action="store_true", help="Regenerate derived tables and reliability figure")
    mode.add_argument("--check", action="store_true", help="Verify canonical scores and derived files without writing")
    args = parser.parse_args()
    replay_results(Path(__file__).resolve().parents[1], check=args.check)


if __name__ == "__main__":
    main()

"""Point-in-time alignment helpers for reported quarterly earnings."""

from pathlib import Path

import numpy as np
import pandas as pd

TARGET_TICKERS = ["AAPL", "MSFT", "NVDA"]
EARNINGS_FEATURE_COLUMNS = [
    "earnings_event",
    "earnings_surprise",
    "earnings_surprise_pct",
]
REPORT_COLUMNS = [
    "Date",
    "Ticker",
    *EARNINGS_FEATURE_COLUMNS,
]


def align_earnings_reports(
    raw_earnings_dir: Path,
    session_dates: pd.Series,
    tickers: list[str] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Map report features to sessions where they are known by that close.

    Pre-market reports map to their report date when it is a trading session.
    Post-market and unrecognized-time reports map no earlier than the next
    trading session. Reports earlier than the first available session and
    reports beyond the calendar are excluded rather than clamped to an edge.
    """
    tickers = tickers or TARGET_TICKERS
    sessions = pd.DatetimeIndex(
        pd.to_datetime(session_dates, errors="coerce").dropna().dt.normalize()
        .drop_duplicates()
        .sort_values()
    )
    if sessions.empty:
        raise ValueError("The trading-session calendar is empty.")

    details: list[pd.DataFrame] = []
    for ticker in tickers:
        reports = pd.read_csv(
            raw_earnings_dir / f"{ticker}_earnings.csv",
            parse_dates=["reportedDate"],
        )
        reports["Ticker"] = ticker
        reports["reportedDate"] = reports["reportedDate"].dt.normalize()
        reports["reportTime"] = (
            reports["reportTime"].fillna("").str.strip().str.lower()
        )
        reports["is_pre_market"] = reports["reportTime"].eq("pre-market")
        reports["is_post_market"] = reports["reportTime"].eq("post-market")
        reports["known_report_time"] = (
            reports["is_pre_market"] | reports["is_post_market"]
        )
        reports["availability_date"] = reports["reportedDate"] + pd.to_timedelta(
            (~reports["is_pre_market"]).astype(int), unit="D"
        )
        positions = sessions.searchsorted(reports["availability_date"], side="left")
        valid = (
            (positions < len(sessions))
            & reports["reportedDate"].ge(sessions[0]).to_numpy()
        )
        assigned = np.full(len(reports), np.datetime64("NaT"), dtype="datetime64[ns]")
        assigned[valid] = sessions.take(positions[valid]).to_numpy()
        reports["assigned_session"] = pd.to_datetime(assigned)
        reports["availability_rule"] = np.select(
            [reports["is_pre_market"], reports["is_post_market"]],
            [
                "pre_market_report_date_or_next_session",
                "post_market_next_trading_session",
            ],
            default="unknown_time_next_trading_session",
        )
        details.append(reports)

    detail = pd.concat(details, ignore_index=True)
    features = detail.dropna(subset=["assigned_session"]).copy()
    features["earnings_event"] = 1
    features["earnings_surprise"] = pd.to_numeric(
        features["surprise"], errors="coerce"
    )
    features["earnings_surprise_pct"] = pd.to_numeric(
        features["surprisePercentage"], errors="coerce"
    )
    features = (
        features.rename(columns={"assigned_session": "Date"})
        .sort_values(["Ticker", "Date", "earnings_surprise"])
        .drop_duplicates(["Date", "Ticker"], keep="last")
    )
    return features[REPORT_COLUMNS].reset_index(drop=True), detail


def replace_earnings_features(
    panel: pd.DataFrame, earnings_features: pd.DataFrame
) -> pd.DataFrame:
    """Replace earnings columns in a feature panel without changing other data."""
    base = panel.drop(columns=EARNINGS_FEATURE_COLUMNS, errors="ignore")
    result = base.merge(earnings_features, on=["Date", "Ticker"], how="left")
    result["earnings_event"] = result["earnings_event"].fillna(0).astype("int64")
    return result


def rebuild_panel_earnings_features(project_root: Path) -> pd.DataFrame:
    """Rebuild earnings columns in both frozen panels from local source files."""
    project_root = project_root.resolve()
    panel_path = project_root / "data/processed/feature_panel.csv"
    panel = pd.read_csv(panel_path, parse_dates=["Date"])
    sessions = pd.read_csv(
        project_root / "data/processed/trading_sessions.csv",
        parse_dates=["session_date"],
    )["session_date"]
    earnings_features, _ = align_earnings_reports(
        project_root / "data/raw/earnings", sessions
    )
    rebuilt = replace_earnings_features(panel, earnings_features)
    rebuilt.to_csv(panel_path, index=False)

    enhanced_path = project_root / "data/processed/feature_panel_enhanced.csv"
    if enhanced_path.exists():
        enhanced = pd.read_csv(enhanced_path, parse_dates=["Date"])
        strict_columns = [
            "earnings_event_strict",
            "earnings_surprise_strict",
            "earnings_surprise_pct_strict",
        ]
        enhanced = enhanced.drop(columns=strict_columns, errors="ignore")
        strict_features = earnings_features.rename(
            columns={
                "earnings_event": "earnings_event_strict",
                "earnings_surprise": "earnings_surprise_strict",
                "earnings_surprise_pct": "earnings_surprise_pct_strict",
            }
        )
        enhanced = enhanced.merge(strict_features, on=["Date", "Ticker"], how="left")
        enhanced["earnings_event_strict"] = (
            enhanced["earnings_event_strict"].fillna(0).astype("int64")
        )
        enhanced.to_csv(enhanced_path, index=False)
    return rebuilt

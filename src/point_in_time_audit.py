"""Audit earnings availability alignment and realized test cutoff labels."""

from numbers import Real
from pathlib import Path

import numpy as np
import pandas as pd

from earnings_alignment import align_earnings_reports

TARGET_TICKERS = ["AAPL", "MSFT", "NVDA"]
TEST_START = pd.Timestamp("2026-01-01")
TEST_CUTOFF = pd.Timestamp("2026-11-16")


def run_point_in_time_audit(project_root: Path) -> dict[str, pd.DataFrame]:
    """Write reproducible earnings-timing and test-label audit tables."""
    project_root = project_root.resolve()
    output_dir = project_root / "results" / "final_audit"
    output_dir.mkdir(parents=True, exist_ok=True)
    sessions = pd.read_csv(
        project_root / "data/processed/trading_sessions.csv",
        parse_dates=["session_date"],
    )["session_date"].sort_values().reset_index(drop=True)
    panel = pd.read_csv(
        project_root / "data/processed/feature_panel.csv", parse_dates=["Date"]
    )
    enhanced_path = project_root / "data/processed/feature_panel_enhanced.csv"
    enhanced_panel = (
        pd.read_csv(enhanced_path, parse_dates=["Date"])
        if enhanced_path.exists()
        else pd.DataFrame()
    )
    earnings_features, events = align_earnings_reports(
        project_root / "data/raw/earnings", sessions
    )

    earnings_summary: list[dict[str, object]] = []
    for ticker in TARGET_TICKERS:
        earnings = events[events["Ticker"].eq(ticker)]
        mapped = earnings.dropna(subset=["assigned_session"])
        ticker_features = earnings_features[
            earnings_features["Ticker"].eq(ticker)
        ]
        expected_event_dates = set(ticker_features["Date"])
        actual_event_dates = set(
            panel.loc[
                panel["Ticker"].eq(ticker) & panel["earnings_event"].eq(1), "Date"
            ]
        )
        if not enhanced_panel.empty:
            expected_strict_dates = set(ticker_features["Date"])
            actual_strict_dates = set(
                enhanced_panel.loc[
                    enhanced_panel["Ticker"].eq(ticker)
                    & enhanced_panel["earnings_event_strict"].eq(1),
                    "Date",
                ]
            )
        else:
            expected_strict_dates = set()
            actual_strict_dates = set()
        matched_count = 0
        strict_matched_count = 0
        for row in ticker_features.itertuples(index=False):
            matches = panel[
                panel["Ticker"].eq(ticker) & panel["Date"].eq(row.Date)
            ]
            if len(matches) != 1:
                continue
            current = matches.iloc[0]
            if (
                int(current["earnings_event"]) == 1
                and _same_numeric(current["earnings_surprise"], row.earnings_surprise)
                and _same_numeric(
                    current["earnings_surprise_pct"], row.earnings_surprise_pct
                )
            ):
                matched_count += 1
            strict_matches = (
                enhanced_panel[
                    enhanced_panel["Ticker"].eq(ticker)
                    & enhanced_panel["Date"].eq(row.Date)
                ]
                if not enhanced_panel.empty
                else enhanced_panel
            )
            if len(strict_matches) == 1:
                strict_current = strict_matches.iloc[0]
                if (
                    int(strict_current["earnings_event_strict"]) == 1
                    and _same_numeric(
                        strict_current["earnings_surprise_strict"],
                        row.earnings_surprise,
                    )
                    and _same_numeric(
                        strict_current["earnings_surprise_pct_strict"],
                        row.earnings_surprise_pct,
                    )
                ):
                    strict_matched_count += 1
        earnings_summary.append(
            {
                "Ticker": ticker,
                "source_records": len(earnings),
                "pre_market_records": int(earnings["is_pre_market"].sum()),
                "post_market_records": int(earnings["is_post_market"].sum()),
                "missing_or_unrecognized_report_time": int(
                    (~earnings["known_report_time"]).sum()
                ),
                "records_mapped_to_calendar": len(mapped),
                "records_before_calendar_start": int(
                    earnings["reportedDate"]
                    .lt(sessions.iloc[0])
                    .sum()
                ),
                "records_after_test_cutoff": int(
                    earnings["reportedDate"].gt(TEST_CUTOFF).sum()
                ),
                "mapped_post_market_same_day_violations": int(
                    (
                        earnings["is_post_market"]
                        & earnings["assigned_session"].notna()
                        & earnings["assigned_session"].le(earnings["reportedDate"])
                    ).sum()
                ),
                "duplicate_ticker_session_events": int(
                    mapped.duplicated("assigned_session", keep=False).sum()
                ),
                "mapped_feature_rows": len(ticker_features),
                "feature_panel_mapping_matches": matched_count,
                "feature_panel_mapping_mismatches": len(ticker_features)
                - matched_count,
                "unexpected_feature_panel_event_rows": len(
                    actual_event_dates - expected_event_dates
                ),
                "missing_feature_panel_event_rows": len(
                    expected_event_dates - actual_event_dates
                ),
                "strict_feature_panel_mapping_matches": strict_matched_count,
                "strict_feature_panel_mapping_mismatches": len(ticker_features)
                - strict_matched_count,
                "unexpected_strict_feature_event_rows": len(
                    actual_strict_dates - expected_strict_dates
                ),
                "missing_strict_feature_event_rows": len(
                    expected_strict_dates - actual_strict_dates
                ),
            }
        )

    detail_columns = [
        "Ticker",
        "fiscalDateEnding",
        "reportedDate",
        "reportTime",
        "availability_date",
        "assigned_session",
        "availability_rule",
        "reportedEPS",
        "estimatedEPS",
        "surprise",
        "surprisePercentage",
    ]
    details = events[detail_columns].sort_values(["Ticker", "reportedDate"])
    details.to_csv(output_dir / "earnings_point_in_time_detail.csv", index=False)
    summary = pd.DataFrame(earnings_summary)
    summary.to_csv(output_dir / "earnings_point_in_time_summary.csv", index=False)

    cutoff_rows: list[dict[str, object]] = []
    for ticker in TARGET_TICKERS:
        ticker_panel = panel[panel["Ticker"].eq(ticker)].sort_values("Date").copy()
        ticker_panel["next_session_date"] = ticker_panel["Date"].shift(-1)
        ticker_panel["next_adjusted_close"] = ticker_panel["adjusted_close"].shift(-1)
        ticker_panel["recomputed_target"] = (
            ticker_panel["next_adjusted_close"] > ticker_panel["adjusted_close"]
        ).astype("float64")
        test = ticker_panel[
            ticker_panel["Date"].between(TEST_START, TEST_CUTOFF)
            & ticker_panel["target_up_next_session"].notna()
        ].copy()
        test["label_matches_next_observed_close"] = np.isclose(
            test["target_up_next_session"].to_numpy(dtype=float),
            test["recomputed_target"].to_numpy(dtype=float),
        )
        final_row = test.sort_values("Date").iloc[-1]
        cutoff_rows.append(
            {
                "Ticker": ticker,
                "test_start": TEST_START.date().isoformat(),
                "test_cutoff": TEST_CUTOFF.date().isoformat(),
                "test_labeled_rows": len(test),
                "verified_labeled_rows": int(
                    test["label_matches_next_observed_close"].sum()
                ),
                "label_mismatches": int(
                    (~test["label_matches_next_observed_close"]).sum()
                ),
                "cutoff_next_session": final_row["next_session_date"].date().isoformat(),
                "cutoff_adjusted_close": float(final_row["adjusted_close"]),
                "next_session_adjusted_close": float(final_row["next_adjusted_close"]),
                "cutoff_target": int(final_row["target_up_next_session"]),
                "recomputed_cutoff_target": int(final_row["recomputed_target"]),
            }
        )
    cutoff_audit = pd.DataFrame(cutoff_rows)
    cutoff_audit.to_csv(
        output_dir / "test_cutoff_label_verification.csv", index=False
    )
    return {
        "earnings_summary": summary,
        "earnings_detail": details,
        "test_cutoff_labels": cutoff_audit,
    }


def _same_numeric(left: object, right: object) -> bool:
    left_value = _as_optional_number(left)
    right_value = _as_optional_number(right)
    if left_value is None or right_value is None:
        return left_value is None and right_value is None
    return bool(np.isclose(left_value, right_value))


def _as_optional_number(value: object) -> float | None:
    if not isinstance(value, Real):
        return None
    numeric_value = float(value)
    return numeric_value if np.isfinite(numeric_value) else None

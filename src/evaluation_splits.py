"""Chronological splits that keep next-session labels inside their split."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

TRAIN_END = pd.Timestamp("2023-12-31")
VALIDATION_END = pd.Timestamp("2025-12-31")
TEST_START = pd.Timestamp("2026-01-01")
TEST_CUTOFF = pd.Timestamp("2026-11-16")


def assign_chronological_splits(
    panel: pd.DataFrame,
    session_dates: pd.Series | pd.DatetimeIndex,
    *,
    date_column: str = "Date",
    train_end: pd.Timestamp = TRAIN_END,
    validation_end: pd.Timestamp = VALIDATION_END,
    test_start: pd.Timestamp = TEST_START,
    test_cutoff: pd.Timestamp = TEST_CUTOFF,
) -> pd.DataFrame:
    """Assign date splits and purge rows whose next-session label crosses a cutoff.

    Purged rows remain in the returned panel as historical context, but have
    ``split == "purged"`` and must not be used as training or evaluation labels.
    """
    result = panel.copy()
    result[date_column] = pd.to_datetime(result[date_column])
    sessions = (
        pd.DatetimeIndex(pd.to_datetime(session_dates))
        .drop_duplicates()
        .sort_values()
    )
    next_session = pd.Series(sessions[1:].to_numpy(), index=sessions[:-1])
    result["label_realization_date"] = result[date_column].map(next_session)

    result["split_before_purge"] = "excluded"
    result.loc[result[date_column].le(train_end), "split_before_purge"] = "train"
    result.loc[
        result[date_column].gt(train_end) & result[date_column].le(validation_end),
        "split_before_purge",
    ] = "validation"
    result.loc[
        result[date_column].between(test_start, test_cutoff), "split_before_purge"
    ] = "test"
    result["split"] = result["split_before_purge"]
    result["split_boundary_purged"] = False
    result["split_boundary_purge_reason"] = ""

    train_crossing = result["split"].eq("train") & result[
        "label_realization_date"
    ].gt(train_end)
    validation_crossing = result["split"].eq("validation") & result[
        "label_realization_date"
    ].gt(validation_end)
    crossing = train_crossing | validation_crossing
    result.loc[crossing, "split"] = "purged"
    result.loc[crossing, "split_boundary_purged"] = True
    result.loc[train_crossing, "split_boundary_purge_reason"] = (
        "next-session label realized after train cutoff"
    )
    result.loc[validation_crossing, "split_boundary_purge_reason"] = (
        "next-session label realized after validation cutoff"
    )
    return result


def read_session_dates(project_root: Path) -> pd.Series:
    """Load the project trading-session calendar without requesting new data."""
    path = project_root / "data" / "processed" / "trading_sessions.csv"
    sessions = pd.read_csv(path, parse_dates=["session_date"])
    return sessions["session_date"]

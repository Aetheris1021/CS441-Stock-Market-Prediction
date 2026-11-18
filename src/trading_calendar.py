"""Trading-session alignment utilities driven by observed market sessions."""

from __future__ import annotations

from typing import Any, cast

import pandas as pd


def normalize_sessions(sessions: pd.Series | pd.Index) -> pd.DatetimeIndex:
    """Return sorted, unique, timezone-naive session dates."""
    values = pd.DatetimeIndex(pd.to_datetime(sessions, errors="coerce"))
    values = values.dropna()
    if values.tz is not None:
        values = values.tz_localize(None)
    return values.normalize().drop_duplicates().sort_values()


def map_to_next_trading_session(
    dates: pd.Series | pd.Index | pd.Timestamp | str,
    sessions: pd.Series | pd.Index,
) -> pd.Series:
    """Map each candidate calendar date to the same or next available session.

    `sessions` must come from actual market data, not a generic business-day
    calendar. Dates after the last available session are returned as NaT.
    """
    session_index = normalize_sessions(sessions)
    parsed_dates = pd.to_datetime(dates, errors="coerce")
    if isinstance(parsed_dates, pd.Timestamp):
        candidate_index = pd.DatetimeIndex([parsed_dates])
        result_index = pd.RangeIndex(1)
    else:
        candidate_index = pd.DatetimeIndex(cast(Any, parsed_dates))
        result_index = (
            dates.index
            if isinstance(dates, pd.Series)
            else pd.RangeIndex(len(candidate_index))
        )
    if candidate_index.tz is not None:
        candidate_index = candidate_index.tz_localize(None)
    candidate_index = candidate_index.normalize()
    positions = session_index.searchsorted(candidate_index, side="left")
    result = pd.Series(pd.NaT, index=result_index, dtype="datetime64[ns]")
    valid_positions = [
        index
        for index, (is_missing, position) in enumerate(
            zip(candidate_index.isna(), positions)
        )
        if not bool(is_missing) and position < len(session_index)
    ]
    if valid_positions:
        selected_positions = positions[valid_positions]
        result.iloc[valid_positions] = session_index.take(selected_positions).to_numpy()
    return result

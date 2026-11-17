"""Trading-session alignment utilities driven by observed market sessions."""

from __future__ import annotations

import numpy as np
import pandas as pd


def normalize_sessions(sessions: pd.Series | pd.Index) -> pd.DatetimeIndex:
    """Return sorted, unique, timezone-naive session dates."""
    values = pd.to_datetime(sessions, errors="coerce")
    if isinstance(values, pd.Series):
        values = values.dropna()
    else:
        values = values[~pd.isna(values)]
    return pd.DatetimeIndex(values).normalize().drop_duplicates().sort_values()


def map_to_next_trading_session(
    dates: pd.Series,
    sessions: pd.Series | pd.Index,
) -> pd.Series:
    """Map each candidate calendar date to the same or next available session.

    `sessions` must come from actual market data, not a generic business-day
    calendar. Dates after the last available session are returned as NaT.
    """
    session_index = normalize_sessions(sessions)
    candidate = pd.to_datetime(dates, errors="coerce").dt.normalize()
    positions = session_index.searchsorted(candidate, side="left")
    valid = positions < len(session_index)
    result = pd.Series(pd.NaT, index=dates.index, dtype="datetime64[ns]")
    if valid.any():
        result.loc[valid] = session_index.take(positions[valid]).to_numpy()
    return result

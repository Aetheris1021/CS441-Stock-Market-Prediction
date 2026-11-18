"""Helpers for a small, point-in-time SEC EDGAR submissions feasibility check."""

from __future__ import annotations

from typing import Any, cast

import pandas as pd

EVENT_FORMS = {"8-K", "10-Q", "10-K", "6-K", "20-F"}


def parse_submissions(payload: dict[str, Any], ticker: str, cik: str) -> pd.DataFrame:
    """Normalize recent SEC submissions and retain accepted filing timestamps."""
    recent = payload.get("filings", {}).get("recent", {})
    if not isinstance(recent, dict):
        return pd.DataFrame()

    frame = pd.DataFrame(recent)
    if frame.empty:
        return frame
    frame["Ticker"] = ticker
    frame["CIK"] = cik
    filing_dates = (
        cast(list[str], frame["filingDate"].astype("string").fillna("").tolist())
        if "filingDate" in frame
        else [""] * len(frame)
    )
    acceptance_times = (
        cast(
            list[str], frame["acceptanceDateTime"].astype("string").fillna("").tolist()
        )
        if "acceptanceDateTime" in frame
        else [""] * len(frame)
    )
    frame["filingDate"] = pd.to_datetime(filing_dates, errors="coerce")
    frame["acceptanceDateTime"] = pd.to_datetime(
        acceptance_times, errors="coerce", utc=True
    )
    if "form" in frame:
        frame["is_event_form"] = frame["form"].isin(EVENT_FORMS)
    else:
        frame["is_event_form"] = False
    return frame


def event_summary(filings: pd.DataFrame, tickers: list[str]) -> pd.DataFrame:
    """Summarize filing coverage by ticker and year without using future data."""
    rows = []
    for ticker in tickers:
        subset = filings[filings["Ticker"].eq(ticker)] if not filings.empty else filings
        events = subset[subset["is_event_form"]] if not subset.empty else subset
        rows.append(
            {
                "Ticker": ticker,
                "all_recent_filings": len(subset),
                "event_form_filings": len(events),
                "earliest_event_filing": events["filingDate"].min()
                if not events.empty
                else pd.NaT,
                "latest_event_filing": events["filingDate"].max()
                if not events.empty
                else pd.NaT,
                "missing_acceptance_timestamp": int(
                    events["acceptanceDateTime"].isna().sum()
                )
                if not events.empty
                else 0,
            }
        )
    return pd.DataFrame(rows)

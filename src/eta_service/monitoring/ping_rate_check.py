"""Data validation that would have caught ML-731 within hours, not weeks."""
from __future__ import annotations

import pandas as pd


def median_ping_interval(pings: pd.DataFrame) -> float:
    d = pings.sort_values(["ride_id", "ts"]).groupby("ride_id")["ts"].diff().dropna()
    return float(d.median())


def check_ping_rate(pings: pd.DataFrame, expected_s: float, tolerance: float = 0.5) -> dict:
    """Alert if the median ping interval drifts more than `tolerance` (50%) from expected."""
    observed = median_ping_interval(pings)
    drift = abs(observed - expected_s) / expected_s
    return {"observed_s": observed, "expected_s": expected_s, "drift": drift, "alert": drift > tolerance}

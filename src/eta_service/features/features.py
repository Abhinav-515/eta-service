"""Feature code shared by TRAINING and SERVING (single source of truth).

ML-731 fix: the old feature used "the last 3 pings", whose time span silently changes
when the app changes its ping rate. The new features use a fixed *time window* and
expose `ping_age_seconds`, so the model knows how fresh the signal is.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

CITY_CODES = {"hyderabad": 0, "bengaluru": 1, "chennai": 2, "delhi": 3}
SERVING_FEATURES = [
    "distance_km", "rain_mm", "rain_bucket", "hour_sin", "hour_cos", "is_peak", "city_code",
    "speed_last", "speed_window_mean", "speed_trend", "ping_age_seconds",
]
LEGACY_FEATURES = [
    "distance_km", "rain_mm", "hour_sin", "hour_cos", "is_peak", "city_code",
    "speed_last3_mean",
]


def add_derived_features(df: pd.DataFrame) -> pd.DataFrame:
    """Pure row-wise features. Called identically offline and online."""
    out = df.copy()
    out["hour_sin"] = np.sin(2 * np.pi * out["hour"] / 24)
    out["hour_cos"] = np.cos(2 * np.pi * out["hour"] / 24)
    out["is_peak"] = (
        out["hour"].between(8, 10) | out["hour"].between(17, 20)
    ).astype(int)
    out["city_code"] = out["city"].map(CITY_CODES).fillna(-1).astype(int)
    rain = out["rain_mm"].fillna(0)
    # 0 = none, 1 = light (up to 5 mm), 2 = heavy (above 5 mm)
    out["rain_bucket"] = np.select([rain <= 0, rain <= 5], [0, 1], default=2)
    return out


def build_ping_features(rides: pd.DataFrame, pings: pd.DataFrame, window_s: int = 60) -> pd.DataFrame:
    """Point-in-time correct: only pings with ts <= request_ts are ever used (no leakage)."""
    m = pings.merge(rides[["ride_id", "request_ts"]], on="ride_id")
    m = m[(m["ts"] <= m["request_ts"])].sort_values(["ride_id", "ts"])

    # legacy feature: mean of last 3 pings, whatever time span they cover
    legacy = m.groupby("ride_id").tail(3).groupby("ride_id")["speed_kmph"].mean()

    w = m[m["ts"] > m["request_ts"] - window_s]
    g = w.groupby("ride_id")
    feats = pd.DataFrame(
        {
            "speed_last": g["speed_kmph"].last(),
            "speed_window_mean": g["speed_kmph"].mean(),
            "speed_first": g["speed_kmph"].first(),
            "ts_first": g["ts"].first(),
            "ts_last": g["ts"].last(),
        }
    )
    span = (feats["ts_last"] - feats["ts_first"]).replace(0, np.nan)
    feats["speed_trend"] = (feats["speed_last"] - feats["speed_first"]) / span
    feats["speed_last3_mean"] = legacy
    feats = feats.reset_index().merge(rides[["ride_id", "request_ts"]], on="ride_id")
    feats["ping_age_seconds"] = feats["request_ts"] - feats["ts_last"]
    return feats.drop(columns=["speed_first", "ts_first", "ts_last", "request_ts"])


def build_training_frame(rides: pd.DataFrame, pings: pd.DataFrame, window_s: int = 60) -> pd.DataFrame:
    frame = rides.merge(build_ping_features(rides, pings, window_s), on="ride_id", how="left")
    return add_derived_features(frame)

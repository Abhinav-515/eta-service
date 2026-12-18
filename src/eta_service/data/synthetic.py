"""Synthetic ride + GPS-ping generator (stand-in for the Kafka -> warehouse data).

In real life this is a SQL/Spark query against the data lake. Here we simulate it so
the repo runs anywhere without touching production data (which contains rider PII).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

CITIES = ["hyderabad", "bengaluru", "chennai", "delhi"]
CITY_SPEED = {"hyderabad": 24.0, "bengaluru": 20.0, "chennai": 23.0, "delhi": 21.0}


def generate(n_rides: int, ping_interval_s: float, seed: int = 0, history_s: int = 120):
    """Return (rides, pings). `rides` holds the label `actual_eta_min`."""
    rng = np.random.default_rng(seed)
    city = rng.choice(CITIES, n_rides)
    hour = rng.integers(0, 24, n_rides)
    rain = np.where(rng.random(n_rides) < 0.2, rng.gamma(2.0, 3.0, n_rides), 0.0)
    distance = np.clip(rng.lognormal(1.5, 0.6, n_rides), 0.5, 40)

    peak = ((hour >= 8) & (hour <= 10)) | ((hour >= 17) & (hour <= 20))
    base = np.array([CITY_SPEED[c] for c in city])
    speed_now = base * np.where(peak, 0.65, 1.0) * np.exp(-0.02 * rain)
    speed_now = np.clip(speed_now + rng.normal(0, 3, n_rides), 5, 50)
    slope = rng.normal(0, 0.08, n_rides)  # km/h change per second (accel / decel)

    future_speed = np.clip(speed_now + slope * 20, 4, 55)
    actual_eta = distance / future_speed * 60 + 1.5 + rng.normal(0, 0.8, n_rides)
    actual_eta = np.clip(actual_eta, 1.0, None)

    request_ts = np.arange(n_rides, dtype=float) * 7.0 + 1_700_000_000.0
    rides = pd.DataFrame(
        {
            "ride_id": np.arange(n_rides),
            "city": city,
            "hour": hour,
            "rain_mm": rain,
            "distance_km": distance,
            "request_ts": request_ts,
            "actual_eta_min": actual_eta,
        }
    )

    k = int(history_s / ping_interval_s) + 1
    last_age = rng.uniform(0, ping_interval_s, n_rides)
    offsets = last_age[:, None] + np.arange(k)[None, :] * ping_interval_s  # seconds before request
    speed = speed_now[:, None] - slope[:, None] * offsets + rng.normal(0, 1.0, (n_rides, k))
    pings = pd.DataFrame(
        {
            "ride_id": np.repeat(np.arange(n_rides), k),
            "ts": (request_ts[:, None] - offsets).ravel(),
            "speed_kmph": np.clip(speed, 0, None).ravel(),
        }
    )
    return rides, pings

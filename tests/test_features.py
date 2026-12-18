import numpy as np
import pandas as pd

from eta_service.data.synthetic import generate
from eta_service.features.features import (
    SERVING_FEATURES,
    add_derived_features,
    build_ping_features,
    build_training_frame,
)


def test_no_future_leakage():
    """Pings AFTER request time must never influence features."""
    rides = pd.DataFrame({"ride_id": [1], "request_ts": [1000.0]})
    pings = pd.DataFrame({"ride_id": [1, 1, 1], "ts": [980.0, 995.0, 1005.0],
                          "speed_kmph": [20.0, 30.0, 999.0]})
    f = build_ping_features(rides, pings, window_s=60).iloc[0]
    assert f["speed_last"] == 30.0
    assert f["ping_age_seconds"] == 5.0


def test_window_is_time_based_not_count_based():
    """ML-731 regression test: feature must stay stable if ping rate changes."""
    feats = {}
    for interval in (3, 10):
        rides, pings = generate(2000, interval, seed=1)
        feats[interval] = build_ping_features(rides, pings, 60)["speed_window_mean"].mean()
    assert abs(feats[3] - feats[10]) < 1.0


def test_derived_features_and_unknown_city():
    df = pd.DataFrame({"city": ["hyderabad", "mars"], "hour": [18, 3], "rain_mm": [0.0, 0.0]})
    out = add_derived_features(df)
    assert out["is_peak"].tolist() == [1, 0]
    assert out["city_code"].tolist() == [0, -1]


def test_training_frame_has_all_serving_features():
    rides, pings = generate(300, 10, seed=2)
    frame = build_training_frame(rides, pings)
    assert set(SERVING_FEATURES) <= set(frame.columns)
    assert len(frame) == len(rides)
    assert not np.isinf(frame[SERVING_FEATURES].select_dtypes("number")).any().any()


def test_rain_bucket_boundaries():
    """ML-732: 0 = none, 1 = light (<= 5 mm), 2 = heavy (> 5 mm); missing rain = none."""
    df = pd.DataFrame({"city": ["delhi"] * 5, "hour": [12] * 5,
                       "rain_mm": [0.0, 0.1, 5.0, 5.1, np.nan]})
    assert add_derived_features(df)["rain_bucket"].tolist() == [0, 1, 1, 2, 0]

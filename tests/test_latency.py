"""ML-733: latency gate. Fails if p99 of /predict exceeds the budget (default 50 ms)."""
import os
import time

import joblib
import pytest
from fastapi.testclient import TestClient
from sklearn.ensemble import HistGradientBoostingRegressor

from eta_service.data.synthetic import generate
from eta_service.features.features import SERVING_FEATURES, build_training_frame
from eta_service.serving import app as serving

PAYLOAD = {"city": "hyderabad", "hour": 18, "distance_km": 6.0, "rain_mm": 2.0,
           "speed_last": 14.0, "speed_window_mean": 15.0, "speed_trend": 0.0,
           "ping_age_seconds": 4.0}
BUDGET_MS = float(os.getenv("LATENCY_P99_MS", "50"))


@pytest.fixture()
def client(tmp_path, monkeypatch):
    rides, pings = generate(1500, 10, seed=5)
    frame = build_training_frame(rides, pings)
    model = HistGradientBoostingRegressor(max_iter=60, random_state=0).fit(
        frame[SERVING_FEATURES], frame["actual_eta_min"])
    joblib.dump({"model": model, "features": SERVING_FEATURES, "version": "test"},
                tmp_path / "m.joblib")
    monkeypatch.setattr(serving, "MODEL_PATH", tmp_path / "m.joblib")
    with TestClient(serving.app) as c:
        yield c


def test_p99_latency_within_budget(client):
    for _ in range(30):  # warm-up
        client.post("/predict", json=PAYLOAD)
    lat = []
    for _ in range(300):
        t0 = time.perf_counter()
        r = client.post("/predict", json=PAYLOAD)
        lat.append((time.perf_counter() - t0) * 1000)
        assert r.status_code == 200 and r.json()["used_fallback"] is False
    p99 = sorted(lat)[int(0.99 * (len(lat) - 1))]
    assert p99 < BUDGET_MS, f"p99 {p99:.1f}ms exceeds {BUDGET_MS}ms"

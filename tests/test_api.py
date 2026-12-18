import joblib
from fastapi.testclient import TestClient

from eta_service.serving import app as serving
from eta_service.serving.app import app

PAYLOAD = {"city": "hyderabad", "hour": 18, "distance_km": 6.0, "rain_mm": 2.0,
           "speed_last": 14.0, "speed_window_mean": 15.0, "speed_trend": 0.0,
           "ping_age_seconds": 4.0}


def test_fallback_when_model_missing(tmp_path, monkeypatch):
    monkeypatch.setattr(serving, "MODEL_PATH", tmp_path / "nope.joblib")
    with TestClient(app) as c:
        r = c.post("/predict", json=PAYLOAD)
    assert r.status_code == 200
    assert r.json()["used_fallback"] is True


def test_validation_rejects_bad_input():
    with TestClient(app) as c:
        assert c.post("/predict", json={**PAYLOAD, "hour": 99}).status_code == 422


def test_real_model_path(tmp_path, monkeypatch):
    import numpy as np
    from sklearn.dummy import DummyRegressor

    from eta_service.features.features import SERVING_FEATURES
    m = DummyRegressor(strategy="constant", constant=12.0).fit(np.zeros((2, 1)), [12, 12])
    joblib.dump({"model": m, "features": SERVING_FEATURES[:1], "version": "test"}, tmp_path / "m.joblib")
    monkeypatch.setattr(serving, "MODEL_PATH", tmp_path / "m.joblib")
    with TestClient(app) as c:
        body = c.post("/predict", json=PAYLOAD).json()
    assert body["used_fallback"] is False and body["eta_minutes"] == 12.0


def test_latency_budget_with_fallback(tmp_path, monkeypatch):
    monkeypatch.setattr(serving, "MODEL_PATH", tmp_path / "nope.joblib")
    with TestClient(app) as c:
        assert c.post("/predict", json=PAYLOAD).json()["latency_ms"] < 50

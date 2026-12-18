"""Train the ETA model and compare it with the legacy (v3-style) model.

Usage:  python -m eta_service.training.train --config configs/train.yaml
Exit code 1 if the quality gate fails, so CI/CD can block a bad model.
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import joblib
import pandas as pd
import yaml
from sklearn.ensemble import HistGradientBoostingRegressor

from eta_service.data.synthetic import generate
from eta_service.features.features import (
    LEGACY_FEATURES,
    SERVING_FEATURES,
    build_training_frame,
)
from eta_service.training.evaluate import metrics, sliced_metrics

log = logging.getLogger("train")


def _fit(cfg: dict, X, y) -> HistGradientBoostingRegressor:
    m = cfg["model"]
    model = HistGradientBoostingRegressor(
        max_iter=m["max_iter"], learning_rate=m["learning_rate"],
        max_depth=m["max_depth"], random_state=cfg["seed"],
    )
    return model.fit(X, y)


def run(cfg: dict) -> dict:
    window = cfg["window_s"]
    # Historical training data: app pinged every 3s
    r_tr, p_tr = generate(cfg["n_train_rides"], cfg["train_ping_interval_s"], cfg["seed"])
    train = build_training_frame(r_tr, p_tr, window)
    # "Today's" traffic: app pings every 10s -> the production skew from ML-731
    r_te, p_te = generate(cfg["n_test_rides"], cfg["test_ping_interval_s"], cfg["seed"] + 1)
    test = build_training_frame(r_te, p_te, window)

    y_tr, y_te = train["actual_eta_min"], test["actual_eta_min"]

    legacy = _fit(cfg, train[LEGACY_FEATURES], y_tr)
    test["pred_legacy"] = legacy.predict(test[LEGACY_FEATURES])

    # New model trained on a mix of ping rates so it is robust to app changes.
    r_mix, p_mix = generate(cfg["n_train_rides"] // 2, cfg["test_ping_interval_s"], cfg["seed"] + 2)
    mixed = build_training_frame(r_mix, p_mix, window)
    train_all = pd.concat([train, mixed], ignore_index=True)
    new = _fit(cfg, train_all[SERVING_FEATURES], train_all["actual_eta_min"])
    test["pred_new"] = new.predict(test[SERVING_FEATURES])

    result = {
        "legacy_on_10s_pings": metrics(y_te, test["pred_legacy"]),
        "new_on_10s_pings": metrics(y_te, test["pred_new"]),
    }
    log.info("legacy: %s", result["legacy_on_10s_pings"])
    log.info("new   : %s", result["new_on_10s_pings"])
    log.info("new model by city:\n%s", sliced_metrics(test, "actual_eta_min", "pred_new", "city"))

    out = Path(cfg["artifacts_dir"])
    out.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": new, "features": SERVING_FEATURES, "version": "v4"}, out / "model.joblib")
    (out / "metrics.json").write_text(json.dumps(result, indent=2))

    gate = cfg["quality_gate"]
    n = result["new_on_10s_pings"]
    result["gate_passed"] = bool(
        n["mape"] <= gate["max_mape"] and n["p90_abs_error_min"] <= gate["max_p90_abs_error_min"]
    )
    return result


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/train.yaml")
    args = ap.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text())
    result = run(cfg)
    if not result["gate_passed"]:
        log.error("QUALITY GATE FAILED")
        return 1
    log.info("Quality gate passed. Model saved.")
    return 0


if __name__ == "__main__":
    sys.exit(main())

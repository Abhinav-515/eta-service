from pathlib import Path

import yaml

from eta_service.training.train import run


def test_model_meets_quality_gate(tmp_path):
    cfg = yaml.safe_load(Path("configs/train.yaml").read_text())
    cfg.update(n_train_rides=6000, n_test_rides=2000, artifacts_dir=str(tmp_path))
    cfg["model"]["max_iter"] = 120
    result = run(cfg)
    assert result["gate_passed"], result
    # new model must not be worse than legacy under the new ping rate
    assert result["new_on_10s_pings"]["mae_min"] <= result["legacy_on_10s_pings"]["mae_min"] * 1.02

from eta_service.data.synthetic import generate
from eta_service.monitoring.ping_rate_check import check_ping_rate


def test_ping_rate_alert_fires_when_app_changes_interval():
    _, pings = generate(500, ping_interval_s=10, seed=3)
    assert check_ping_rate(pings, expected_s=3)["alert"] is True


def test_ping_rate_ok_when_unchanged():
    _, pings = generate(500, ping_interval_s=3, seed=3)
    assert check_ping_rate(pings, expected_s=3)["alert"] is False

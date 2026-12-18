# eta-service (practice repo)

A mini version of a Rapido-style **ETA prediction service**, built to practice how real
industry ML work flows: investigate, fix, test, review, ship, monitor.

## The story (ticket ML-731)
Hyderabad evening-peak ETA error jumped from ~14% to ~27%. Root cause: Android app v5.2
changed the GPS ping interval from 3s to 10s. The old feature `mean(last 3 pings)` silently
covered 9s of history before and 30s after, so the model got stale inputs
(**training-serving skew**).

The fix in this repo:
| Change | File |
|---|---|
| Time-window features + `ping_age_seconds` instead of "last N pings" | `src/eta_service/features/features.py` |
| Train on mixed ping rates, evaluate on today's 10s traffic, enforce a quality gate | `src/eta_service/training/train.py` |
| Fallback ETA if the model fails (never a 500) | `src/eta_service/serving/app.py` |
| Alert when the ping interval drifts (would have caught this in hours) | `src/eta_service/monitoring/ping_rate_check.py` |
| Regression + leakage tests | `tests/` |

## Run it
```bash
python -m venv .venv && source .venv/bin/activate
make install      # deps
make lint         # ruff
make test         # pytest: features, leakage, model quality gate, API, monitoring
make train        # prints legacy vs new metrics, saves artifacts/model.joblib
make serve        # FastAPI on http://127.0.0.1:8000/docs
```

Sample request:
```bash
curl -X POST localhost:8000/predict -H 'content-type: application/json' \
  -d '{"city":"hyderabad","hour":18,"distance_km":6,"rain_mm":2,
       "speed_last":14,"speed_window_mean":15,"speed_trend":0,"ping_age_seconds":4}'
```
Note: run `make train` before `make serve` (the model file is not committed to git).

## Layout
```
src/eta_service/
  data/        synthetic ride + GPS ping generator (stand-in for the data lake)
  features/    feature code shared by training AND serving
  training/    train.py (quality gate), evaluate.py (metrics + slices)
  serving/     FastAPI app with fallback
  monitoring/  data validation checks
tests/         unit, leakage, model-quality, API, monitoring
configs/       train.yaml (no magic numbers in code)
.github/       CI workflow + PR template
```

See `docs/PRACTICE.md` for the Git workflow and exercises.

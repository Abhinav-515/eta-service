"""Load test for the ETA API. Usage:
    python scripts/load_test.py --url http://127.0.0.1:8000/predict --n 500 --max-p99 50
Exit code 1 if p99 latency exceeds --max-p99 (ms)."""
from __future__ import annotations

import argparse
import statistics
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import httpx

PAYLOAD = {"city": "hyderabad", "hour": 18, "distance_km": 6.0, "rain_mm": 2.0,
           "speed_last": 14.0, "speed_window_mean": 15.0, "speed_trend": 0.0,
           "ping_age_seconds": 4.0}


def one_call(client: httpx.Client, url: str) -> float:
    t0 = time.perf_counter()
    r = client.post(url, json=PAYLOAD)
    r.raise_for_status()
    return (time.perf_counter() - t0) * 1000


def pct(values: list[float], p: float) -> float:
    s = sorted(values)
    return s[min(len(s) - 1, round(p / 100 * (len(s) - 1)))]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8000/predict")
    ap.add_argument("--n", type=int, default=500)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--max-p99", type=float, default=50.0)
    args = ap.parse_args()

    with httpx.Client(timeout=5.0) as client:
        for _ in range(20):  # warm-up: first calls are slow (cold start)
            one_call(client, args.url)
        with ThreadPoolExecutor(max_workers=args.workers) as ex:
            lat = list(ex.map(lambda _: one_call(client, args.url), range(args.n)))

    p50, p95, p99 = pct(lat, 50), pct(lat, 95), pct(lat, 99)
    print(f"requests={len(lat)} mean={statistics.mean(lat):.1f}ms "
          f"p50={p50:.1f}ms p95={p95:.1f}ms p99={p99:.1f}ms max={max(lat):.1f}ms")
    if p99 > args.max_p99:
        print(f"FAIL: p99 {p99:.1f}ms > limit {args.max_p99}ms")
        return 1
    print("PASS: latency within budget")
    return 0


if __name__ == "__main__":
    sys.exit(main())

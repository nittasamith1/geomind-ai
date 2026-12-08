"""
GeoMind AI — Asynchronous API Load & Latency Percentile Benchmark.

Fires 100 concurrent HTTP requests via httpx.AsyncClient + ASGITransport against:
  1. POST /predict (XGBoost end-to-end API pipeline)
  2. POST /ai/explain (XGBoost + SHAP TreeExplainer attribution pipeline)

Records Throughput (RPS), Error Rate (%), p50, p95, and p99 latency (ms).

Usage:
  python tests/benchmark_api_load.py
"""

import asyncio
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import httpx

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from api.main import app, limiter
from api.firestore_client import TELEMETRY_FILE
from api.prediction import load_all_models


PREDICT_PAYLOAD = {
    "observation": {
        "date_time": "2026-10-15T08:00:00",
        "temp": 288.15,
        "rain_1h": 0.0,
        "snow_1h": 0.0,
        "clouds_all": 20.0,
        "weather_main": "Clear",
        "road_condition": "Dry / Normal",
        "holiday": "None",
    },
    "model_type": "xgboost",
}

EXPLAIN_PAYLOAD = {
    "date_time": "2026-10-15T08:00:00",
    "temp": 288.15,
    "rain_1h": 0.0,
    "snow_1h": 0.0,
    "clouds_all": 20.0,
    "weather_main": "Clear",
    "holiday": "None",
    "top_n": 6,
}


def _percentile(values: List[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, math.ceil((pct / 100.0) * len(ordered)) - 1))
    return round(ordered[idx], 2)


async def _fire_batch(
    client: httpx.AsyncClient,
    endpoint: str,
    payload: Dict[str, Any],
    total_requests: int = 100,
) -> Dict[str, Any]:
    latencies: List[float] = []
    errors = 0

    async def _single_call():
        nonlocal errors
        t0 = time.perf_counter()
        resp = await client.post(endpoint, json=payload)
        latencies.append((time.perf_counter() - t0) * 1000)
        if resp.status_code != 200:
            errors += 1

    # Warm up 1 request
    await client.post(endpoint, json=payload)

    t_start = time.perf_counter()
    await asyncio.gather(*(_single_call() for _ in range(total_requests)))
    total_sec = time.perf_counter() - t_start

    return {
        "endpoint": endpoint,
        "requests": total_requests,
        "concurrency": total_requests,
        "errors": errors,
        "error_rate_pct": round((errors / total_requests) * 100, 2),
        "rps": round(total_requests / max(total_sec, 1e-6), 1),
        "p50_ms": _percentile(latencies, 50),
        "p95_ms": _percentile(latencies, 95),
        "p99_ms": _percentile(latencies, 99),
        "total_time_s": round(total_sec, 2),
    }


async def run_load_benchmarks(n_requests: int = 100) -> List[Dict[str, Any]]:
    # Preserve local telemetry file state across synthetic load test
    orig_telemetry = TELEMETRY_FILE.read_text(encoding="utf-8") if TELEMETRY_FILE.exists() else None
    orig_limiter_state = limiter.enabled
    orig_gemini_key = os.environ.get("GEMINI_API_KEY")

    # Disable per-IP rate limit for raw ASGI throughput testing; force deterministic local SHAP
    limiter.enabled = False
    os.environ["GEMINI_API_KEY"] = ""
    import ai.llm.llm_provider as lp
    lp._llm_instance = None

    load_all_models()

    try:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://benchmark") as client:
            res_predict = await _fire_batch(client, "/predict", PREDICT_PAYLOAD, n_requests)
            res_explain = await _fire_batch(client, "/ai/explain", EXPLAIN_PAYLOAD, n_requests)
            return [res_predict, res_explain]
    finally:
        limiter.enabled = orig_limiter_state
        if orig_gemini_key is not None:
            os.environ["GEMINI_API_KEY"] = orig_gemini_key
        elif "GEMINI_API_KEY" in os.environ:
            del os.environ["GEMINI_API_KEY"]
        lp._llm_instance = None
        if orig_telemetry is not None:
            TELEMETRY_FILE.write_text(orig_telemetry, encoding="utf-8")


if __name__ == "__main__":
    results = asyncio.run(run_load_benchmarks(n_requests=100))
    print("=" * 78)
    print("  GeoMind AI — Async API Load & Latency Benchmark (100 Concurrent Requests)")
    print("=" * 78)
    print("\n| Endpoint | Concurrency | Error Rate | Throughput | p50 Latency | p95 Latency | p99 Latency |")
    print("| :--- | :---: | :---: | :---: | :---: | :---: | :---: |")
    for row in results:
        print(
            f"| `POST {row['endpoint']}` | {row['concurrency']} | {row['error_rate_pct']}% | "
            f"**{row['rps']} req/s** | {row['p50_ms']} ms | {row['p95_ms']} ms | {row['p99_ms']} ms |"
        )
        assert row["errors"] == 0, f"Errors detected on {row['endpoint']}: {row['errors']}"

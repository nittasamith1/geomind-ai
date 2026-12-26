"""
Health, metrics, model metadata, and analytics telemetry endpoints.
"""

import asyncio
from collections import Counter, defaultdict
from datetime import datetime

from fastapi import APIRouter

from ai.llm import DEFAULT_MODEL, is_llm_configured
from api.core.config import get_settings
from api.core.telemetry import get_process_memory_mb, metrics_tracker
from api.firestore_client import fetch_prediction_records, get_firestore_status
from api.prediction import get_model_status
from api.schemas import HealthResponse

router = APIRouter()


@router.get("/health", response_model=HealthResponse, tags=["Monitoring"])
async def health():
    settings = get_settings()
    model_status = get_model_status()
    core_ok = bool(model_status.get("preprocessor") and model_status.get("xgboost"))
    fs_status = await asyncio.to_thread(get_firestore_status)
    llm_ready = is_llm_configured()

    return HealthResponse(
        status="healthy" if core_ok else "degraded",
        service="GeoMind",
        environment=settings.environment,
        models_loaded=model_status,
        api_version=settings.app_version,
        uptime_seconds=metrics_tracker.uptime_seconds,
        memory_mb=get_process_memory_mb(),
        dependencies={
            "firestore_mode": fs_status.get("mode", "mirror"),
            "gemini_configured": llm_ready,
            "gemini_model": DEFAULT_MODEL,
            "gemini_circuit_breaker": "live_ready" if llm_ready else "offline_fallback",
        },
    )


@router.get("/metrics", tags=["Monitoring"])
async def metrics():
    """Live session metrics — total calls, per-model counts, avg latency, uptime."""
    settings = get_settings()
    return {
        **metrics_tracker.snapshot(),
        "environment": settings.environment,
        "api_version": settings.app_version,
    }


@router.get("/models", tags=["Model Info"])
async def model_info():
    return {
        "available_models": ["xgboost", "random_forest", "ridge_regression"],
        "best_model": "xgboost",
        "dataset": "Metro Interstate Traffic Volume (UCI ML Repository)",
        "target": "traffic volume (vehicles/hr)",
        "infrastructure": {
            "backend": "Google Cloud Run / Render Docker (FastAPI + Uvicorn)",
            "frontend": "Firebase Hosting",
            "database": "Cloud Firestore",
            "storage": "Firebase Storage",
        },
    }


@router.get("/analytics", tags=["Analytics"])
async def get_analytics():
    """Aggregate prediction statistics from Cloud Firestore / local telemetry mirror."""
    records = await asyncio.to_thread(fetch_prediction_records, 200)
    n = len(records)
    avg_volume = round(sum(r.get("volume", 0) for r in records) / max(n, 1), 1)
    avg_ms = round(sum(r.get("inference_ms", 0) for r in records) / max(n, 1), 2)
    by_model = dict(Counter(r.get("model_name", "unknown") for r in records))
    by_level = dict(Counter(r.get("level", "unknown") for r in records))

    hour_buckets = defaultdict(list)
    for record in records:
        try:
            hour = datetime.fromisoformat(record["input_datetime"]).hour
            hour_buckets[hour].append(record.get("volume", 0))
        except Exception:
            continue
    hourly_avg = {h: round(sum(v) / len(v), 1) for h, v in sorted(hour_buckets.items())}

    recent = [
        {
            "datetime": r.get("input_datetime", ""),
            "volume": r.get("volume", 0),
            "level": r.get("level", ""),
        }
        for r in records[:20]
    ]

    return {
        "total_predictions": n,
        "avg_volume_veh_hr": avg_volume,
        "avg_inference_ms": avg_ms,
        "by_model": by_model,
        "by_level": by_level,
        "hourly_avg_volume": hourly_avg,
        "recent": recent,
        "session": {
            "uptime_seconds": metrics_tracker.uptime_seconds,
            "predictions_this_session": metrics_tracker.total_predictions,
        },
    }

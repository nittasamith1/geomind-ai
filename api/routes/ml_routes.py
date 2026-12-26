"""
Classical ML traffic forecasting and multi-model comparison endpoints.
"""

import asyncio
import time

from fastapi import APIRouter, HTTPException, Request, status

from api.core.security import limiter
from api.core.telemetry import metrics_tracker
from api.firestore_client import log_prediction_to_firestore
from api.prediction import predict
from api.schemas import CompareItem, CompareResponse, PredictRequest, PredictResponse
from src.logger import logger

router = APIRouter(tags=["Prediction"])


@router.post("/predict", response_model=PredictResponse)
@limiter.limit("60/minute")
async def predict_traffic(request: Request, body: PredictRequest):
    """Predict traffic volume for a single hour from weather + temporal inputs."""
    t0 = time.perf_counter()
    obs = body.observation.model_dump()

    try:
        volume, level, congestion_pct, summary = await asyncio.to_thread(predict, body.model_type, obs)
    except ValueError as e:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(e)) from e
    except RuntimeError as e:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(e)) from e
    except Exception as e:
        logger.error(f"Prediction error: {e}")
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail="Inference error") from e

    inference_ms = round((time.perf_counter() - t0) * 1000, 2)
    metrics_tracker.record_prediction(body.model_type, inference_ms)

    logger.info(f"[{body.model_type}] {volume} veh/hr | {level} | {inference_ms}ms")

    try:
        await log_prediction_to_firestore(
            model_name=body.model_type,
            input_datetime=body.observation.date_time,
            volume=volume,
            level=level,
            congestion_pct=congestion_pct,
            inference_ms=inference_ms,
            obs=obs,
        )
    except Exception as e:
        logger.warning(f"Firestore log failed (non-fatal): {e}")

    return PredictResponse(
        model_used=body.model_type,
        input_datetime=body.observation.date_time,
        predicted_traffic_volume=volume,
        traffic_level=level,
        congestion_pct=congestion_pct,
        summary=summary,
        inference_ms=inference_ms,
    )


@router.post("/predict/compare", response_model=CompareResponse)
@limiter.limit("20/minute")
async def predict_compare(request: Request, body: PredictRequest):
    """Run all 3 models on the same observation and return a side-by-side comparison."""
    obs = body.observation.model_dump()
    results = []

    for model_name in ("xgboost", "random_forest", "ridge_regression"):
        try:
            t0 = time.perf_counter()
            volume, level, congestion_pct, _ = await asyncio.to_thread(predict, model_name, obs)
            ms = round((time.perf_counter() - t0) * 1000, 2)
            metrics_tracker.record_prediction(model_name, ms)
            results.append(
                CompareItem(
                    model=model_name,
                    predicted_traffic_volume=volume,
                    traffic_level=level,
                    congestion_pct=congestion_pct,
                )
            )
        except Exception as e:
            logger.warning(f"Compare: {model_name} failed: {e}")

    return CompareResponse(
        input_datetime=body.observation.date_time,
        weather=body.observation.weather_main,
        results=results,
    )

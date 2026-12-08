"""
GeoMind AI — Deterministic ML, SHAP & Telemetry Tools.

Consolidates callable tools for:
  - Traffic Volume Forecasting (execute_traffic_prediction)
  - Multi-Model Comparison (execute_model_comparison)
  - SHAP Local Attribution (execute_shap_explanation)
  - Firestore Telemetry Analytics (execute_traffic_analytics)
"""

import time
from collections import Counter, defaultdict
from datetime import datetime, timedelta
from typing import Dict, Any, Optional, List, Literal
from pydantic import BaseModel, Field

from src.logger import logger
from api.prediction import predict
from api.schemas import VALID_WEATHER
from api.firestore_client import fetch_prediction_records
from ai.shap_explainer import explain_prediction


class PredictTrafficInput(BaseModel):
    """Schema for forecasting urban highway traffic volume."""
    date_time: Optional[str] = Field(
        default=None,
        description="Target timestamp in ISO 8601 format (e.g., '2026-10-01T08:00:00'). Defaults to tomorrow 08:00 AM.",
    )
    temp: Optional[float] = Field(
        default=288.15,
        description="Ambient temperature in Kelvin (or Celsius if between -50 and 65). Default 288.15 K (~15°C).",
    )
    weather_main: Optional[str] = Field(
        default="Clear",
        description=f"Primary meteorological category. Options: {', '.join(sorted(VALID_WEATHER))}",
    )
    rain_1h: Optional[float] = Field(default=0.0, description="Rainfall intensity in mm/hour.")
    snow_1h: Optional[float] = Field(default=0.0, description="Snowfall intensity in mm/hour.")
    clouds_all: Optional[float] = Field(default=20.0, description="Cloud coverage percentage (0 to 100).")
    holiday: Optional[str] = Field(default="None", description="US federal holiday name or 'None'.")
    model_type: Optional[Literal["xgboost", "random_forest", "ridge_regression"]] = Field(
        default="xgboost",
        description="Machine learning model to use.",
    )


def normalize_datetime(dt_str: Optional[str]) -> str:
    """Normalize or default date_time string to valid ISO 8601."""
    if not dt_str or dt_str.lower() in ("now", "today", "tomorrow", "default", "none"):
        return (datetime.now() + timedelta(days=1)).strftime("%Y-%m-%dT08:00:00")

    dt_clean = dt_str.strip().replace(" ", "T")
    if len(dt_clean) == 16:
        dt_clean += ":00"
    elif len(dt_clean) == 10:
        dt_clean += "T08:00:00"

    try:
        datetime.fromisoformat(dt_clean)
        return dt_clean
    except ValueError:
        return (datetime.now() + timedelta(days=1)).strftime("%Y-%m-%dT08:00:00")


def normalize_temperature(temp: Optional[float]) -> float:
    """Ensure temperature is in Kelvin (converting Celsius values in [-50, 65])."""
    if temp is None:
        return 288.15
    if -50.0 <= temp <= 65.0:
        return round(temp + 273.15, 2)
    return float(temp)


def _build_normalized_observation(
    date_time: Optional[str] = None,
    temp: Optional[float] = 288.15,
    weather_main: Optional[str] = "Clear",
    rain_1h: Optional[float] = 0.0,
    snow_1h: Optional[float] = 0.0,
    clouds_all: Optional[float] = 20.0,
    holiday: Optional[str] = "None",
) -> Dict[str, Any]:
    """Shared observation builder ensuring consistent normalization across all ML & SHAP tools."""
    return {
        "date_time": normalize_datetime(date_time),
        "temp": normalize_temperature(temp),
        "rain_1h": float(rain_1h or 0.0),
        "snow_1h": float(snow_1h or 0.0),
        "clouds_all": float(clouds_all or 0.0),
        "weather_main": weather_main if weather_main in VALID_WEATHER else "Clear",
        "holiday": holiday or "None",
        "road_condition": "Dry / Normal",
    }


def execute_traffic_prediction(
    date_time: Optional[str] = None,
    temp: Optional[float] = 288.15,
    weather_main: Optional[str] = "Clear",
    rain_1h: Optional[float] = 0.0,
    snow_1h: Optional[float] = 0.0,
    clouds_all: Optional[float] = 20.0,
    holiday: Optional[str] = "None",
    model_type: Optional[str] = "xgboost",
) -> Dict[str, Any]:
    """Execute deterministic ML inference for traffic volume forecasting."""
    obs = _build_normalized_observation(date_time, temp, weather_main, rain_1h, snow_1h, clouds_all, holiday)
    norm_model = model_type if model_type in ("xgboost", "random_forest", "ridge_regression") else "xgboost"

    t0 = time.perf_counter()
    try:
        volume, level, congestion_pct, summary = predict(norm_model, obs)
        latency_ms = round((time.perf_counter() - t0) * 1000, 2)
        return {
            "status": "success",
            "model_used": norm_model,
            "target_datetime": obs["date_time"],
            "predicted_volume": round(volume, 1),
            "unit": "vehicles/hour",
            "traffic_level": level,
            "congestion_capacity_pct": congestion_pct,
            "summary": summary,
            "weather": {
                "weather_main": obs["weather_main"],
                "temp_kelvin": obs["temp"],
                "temp_celsius": round(obs["temp"] - 273.15, 1),
                "rain_1h": obs["rain_1h"],
                "snow_1h": obs["snow_1h"],
                "clouds_all": obs["clouds_all"],
            },
            "inference_ms": latency_ms,
        }
    except Exception as e:
        logger.error(f"Prediction tool error: {e}")
        return {
            "status": "error",
            "error": str(e),
            "model_used": norm_model,
            "target_datetime": obs["date_time"],
        }


def execute_model_comparison(
    date_time: Optional[str] = None,
    temp: Optional[float] = 288.15,
    weather_main: Optional[str] = "Clear",
    rain_1h: Optional[float] = 0.0,
    snow_1h: Optional[float] = 0.0,
    clouds_all: Optional[float] = 20.0,
    holiday: Optional[str] = "None",
    **kwargs: Any,
) -> Dict[str, Any]:
    """Run XGBoost, Random Forest, and Ridge Regression side by side on the same input."""
    obs = _build_normalized_observation(date_time, temp, weather_main, rain_1h, snow_1h, clouds_all, holiday)
    results: List[Dict[str, Any]] = []

    t_total_0 = time.perf_counter()
    for m_name in ("xgboost", "random_forest", "ridge_regression"):
        t0 = time.perf_counter()
        try:
            vol, lvl, cap_pct, _ = predict(m_name, obs)
            results.append({
                "model": m_name,
                "predicted_volume": round(vol, 1),
                "traffic_level": lvl,
                "congestion_capacity_pct": cap_pct,
                "inference_ms": round((time.perf_counter() - t0) * 1000, 2),
            })
        except Exception as e:
            logger.warning(f"Comparison tool failed for {m_name}: {e}")
            results.append({"model": m_name, "error": str(e)})

    valid_vols = [r["predicted_volume"] for r in results if "predicted_volume" in r]
    avg_vol = round(sum(valid_vols) / len(valid_vols), 1) if valid_vols else 0.0
    vol_spread = round(max(valid_vols) - min(valid_vols), 1) if len(valid_vols) >= 2 else 0.0

    return {
        "status": "success",
        "target_datetime": obs["date_time"],
        "weather": obs["weather_main"],
        "temp_celsius": round(obs["temp"] - 273.15, 1),
        "results": results,
        "consensus_average_volume": avg_vol,
        "spread_veh_hr": vol_spread,
        "total_inference_ms": round((time.perf_counter() - t_total_0) * 1000, 2),
    }


def execute_shap_explanation(
    date_time: Optional[str] = None,
    temp: Optional[float] = 288.15,
    weather_main: Optional[str] = "Clear",
    rain_1h: Optional[float] = 0.0,
    snow_1h: Optional[float] = 0.0,
    clouds_all: Optional[float] = 20.0,
    holiday: Optional[str] = "None",
    top_n: int = 6,
    include_llm_summary: bool = True,
    **kwargs: Any,
) -> Dict[str, Any]:
    """Compute local SHAP feature attribution breakdown for an observation."""
    obs = _build_normalized_observation(date_time, temp, weather_main, rain_1h, snow_1h, clouds_all, holiday)
    return explain_prediction(obs, top_n=top_n, include_llm_summary=include_llm_summary)


def execute_traffic_analytics(limit: int = 200) -> Dict[str, Any]:
    """Fetch and aggregate prediction telemetry from Cloud Firestore / local mirror."""
    try:
        records = fetch_prediction_records(limit=limit)
        n = len(records)
        if n == 0:
            return {
                "status": "empty",
                "message": "No historical prediction telemetry recorded yet.",
                "total_records": 0,
            }

        volumes = [r.get("volume", 0) for r in records if r.get("volume") is not None]
        latencies = [r.get("inference_ms", 0) for r in records if r.get("inference_ms") is not None]

        avg_vol = round(sum(volumes) / max(len(volumes), 1), 1)
        avg_lat = round(sum(latencies) / max(len(latencies), 1), 2)
        max_vol = round(max(volumes), 1) if volumes else 0.0
        min_vol = round(min(volumes), 1) if volumes else 0.0

        model_counts = dict(Counter(r.get("model_name", "unknown") for r in records))
        level_counts = dict(Counter(r.get("level", "unknown") for r in records))

        hourly_buckets = defaultdict(list)
        for r in records:
            dt_str = r.get("input_datetime", "")
            if dt_str:
                try:
                    hourly_buckets[datetime.fromisoformat(dt_str).hour].append(r.get("volume", 0))
                except Exception:
                    pass

        hourly_averages = {h: round(sum(v) / len(v), 1) for h, v in sorted(hourly_buckets.items())}
        busiest_hour = max(hourly_averages.items(), key=lambda x: x[1])[0] if hourly_averages else None

        recent_samples = [
            {
                "datetime": r.get("input_datetime", ""),
                "volume": r.get("volume", 0),
                "level": r.get("level", ""),
                "model": r.get("model_name", ""),
            }
            for r in records[:5]
        ]

        return {
            "status": "success",
            "total_predictions_analyzed": n,
            "average_volume_veh_hr": avg_vol,
            "min_volume_veh_hr": min_vol,
            "max_volume_veh_hr": max_vol,
            "average_latency_ms": avg_lat,
            "busiest_hour_of_day": busiest_hour,
            "congestion_level_breakdown": level_counts,
            "model_usage_breakdown": model_counts,
            "hourly_averages": hourly_averages,
            "recent_predictions": recent_samples,
        }
    except Exception as e:
        logger.error(f"Traffic analytics tool error: {e}")
        return {"status": "error", "error": str(e), "total_records": 0}

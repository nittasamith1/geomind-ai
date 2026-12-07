"""
GeoMind AI — Model Comparison Tool.

Executes side-by-side inference across XGBoost, Random Forest, and Ridge Regression
to compare predictive variance, convergence, and latency for a given observation.
"""

import time
from typing import Dict, Any, Optional, List
from pydantic import BaseModel, Field

from src.logger import logger
from api.prediction import predict
from ai.tools.prediction_tool import normalize_datetime, normalize_temperature, VALID_WEATHER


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
    """
    Run all 3 models on the exact same environmental and temporal observation.
    Returns side-by-side predictions and variance metrics.
    """
    norm_dt = normalize_datetime(date_time)
    norm_temp = normalize_temperature(temp)
    norm_weather = weather_main if weather_main in VALID_WEATHER else "Clear"

    obs = {
        "date_time": norm_dt,
        "temp": norm_temp,
        "rain_1h": float(rain_1h or 0.0),
        "snow_1h": float(snow_1h or 0.0),
        "clouds_all": float(clouds_all or 0.0),
        "weather_main": norm_weather,
        "holiday": holiday or "None",
        "road_condition": "Dry / Normal",
    }

    results: List[Dict[str, Any]] = []
    models_to_run = ["xgboost", "random_forest", "ridge_regression"]

    t_total_0 = time.perf_counter()
    for m_name in models_to_run:
        t0 = time.perf_counter()
        try:
            vol, lvl, cap_pct, summary = predict(m_name, obs)
            ms = round((time.perf_counter() - t0) * 1000, 2)
            results.append({
                "model": m_name,
                "predicted_volume": round(vol, 1),
                "traffic_level": lvl,
                "congestion_capacity_pct": cap_pct,
                "inference_ms": ms,
            })
        except Exception as e:
            logger.warning(f"Comparison tool failed for {m_name}: {e}")
            results.append({
                "model": m_name,
                "error": str(e),
            })

    total_elapsed_ms = round((time.perf_counter() - t_total_0) * 1000, 2)

    # Compute variance / consensus if at least 2 models succeeded
    valid_vols = [r["predicted_volume"] for r in results if "predicted_volume" in r]
    avg_vol = round(sum(valid_vols) / len(valid_vols), 1) if valid_vols else 0.0
    vol_spread = round(max(valid_vols) - min(valid_vols), 1) if len(valid_vols) >= 2 else 0.0

    return {
        "status": "success",
        "target_datetime": norm_dt,
        "weather": norm_weather,
        "temp_celsius": round(norm_temp - 273.15, 1),
        "results": results,
        "consensus_average_volume": avg_vol,
        "spread_veh_hr": vol_spread,
        "total_inference_ms": total_elapsed_ms,
    }

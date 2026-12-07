"""
GeoMind AI — ML Prediction Tool.

Encapsulates the classical ML inference engine (XGBoost, Random Forest, Ridge)
as a callable LangChain Tool. Guarantees that numerical traffic forecasts
are always computed deterministically by the trained ML pipeline.
"""

import time
from datetime import datetime, timedelta, timezone
from typing import Dict, Any, Optional, Literal
from pydantic import BaseModel, Field

from src.logger import logger
from api.prediction import predict
from api.schemas import VALID_WEATHER, VALID_HOLIDAYS


class PredictTrafficInput(BaseModel):
    """Parameters for forecasting urban highway traffic volume."""
    date_time: Optional[str] = Field(
        default=None,
        description="Target timestamp in ISO 8601 format (e.g., '2026-10-01T08:00:00'). Defaults to tomorrow 08:00 AM.",
    )
    temp: Optional[float] = Field(
        default=288.15,
        description="Ambient temperature in Kelvin (or Celsius if between -50 and 60). Default 288.15 K (~15°C).",
    )
    weather_main: Optional[str] = Field(
        default="Clear",
        description=f"Primary meteorological category. Options: {', '.join(sorted(VALID_WEATHER))}",
    )
    rain_1h: Optional[float] = Field(
        default=0.0,
        description="Rainfall intensity in mm/hour. Default 0.0.",
    )
    snow_1h: Optional[float] = Field(
        default=0.0,
        description="Snowfall intensity in mm/hour. Default 0.0.",
    )
    clouds_all: Optional[float] = Field(
        default=20.0,
        description="Cloud coverage percentage from 0 to 100. Default 20.0.",
    )
    holiday: Optional[str] = Field(
        default="None",
        description="US federal holiday name or 'None'.",
    )
    model_type: Optional[Literal["xgboost", "random_forest", "ridge_regression"]] = Field(
        default="xgboost",
        description="Machine learning model to use. Default is 'xgboost'.",
    )


def normalize_datetime(dt_str: Optional[str]) -> str:
    """Normalize or default date_time string to valid ISO 8601."""
    if not dt_str or dt_str.lower() in ("now", "today", "tomorrow", "default", "none"):
        # Default to tomorrow at 08:00 AM rush hour
        target = datetime.now() + timedelta(days=1)
        return target.strftime("%Y-%m-%dT08:00:00")
    
    dt_clean = dt_str.strip().replace(" ", "T")
    if len(dt_clean) == 16:  # YYYY-MM-DDTHH:MM
        dt_clean += ":00"
    elif len(dt_clean) == 10:  # YYYY-MM-DD
        dt_clean += "T08:00:00"
    
    try:
        datetime.fromisoformat(dt_clean)
        return dt_clean
    except ValueError:
        target = datetime.now() + timedelta(days=1)
        return target.strftime("%Y-%m-%dT08:00:00")


def normalize_temperature(temp: Optional[float]) -> float:
    """Ensure temperature is in Kelvin. If given in Celsius, convert to Kelvin."""
    if temp is None:
        return 288.15
    if -50.0 <= temp <= 65.0:
        return round(temp + 273.15, 2)
    return float(temp)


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
    """
    Execute real ML inference for traffic volume prediction.
    Never hallucinates or invents traffic figures.
    """
    norm_dt = normalize_datetime(date_time)
    norm_temp = normalize_temperature(temp)
    norm_weather = weather_main if weather_main in VALID_WEATHER else "Clear"
    norm_model = model_type if model_type in ("xgboost", "random_forest", "ridge_regression") else "xgboost"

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

    t0 = time.perf_counter()
    try:
        volume, level, congestion_pct, summary = predict(norm_model, obs)
        latency_ms = round((time.perf_counter() - t0) * 1000, 2)

        return {
            "status": "success",
            "model_used": norm_model,
            "target_datetime": norm_dt,
            "predicted_volume": round(volume, 1),
            "unit": "vehicles/hour",
            "traffic_level": level,
            "congestion_capacity_pct": congestion_pct,
            "summary": summary,
            "weather": {
                "weather_main": norm_weather,
                "temp_kelvin": norm_temp,
                "temp_celsius": round(norm_temp - 273.15, 1),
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
            "target_datetime": norm_dt,
        }

"""
GeoMind AI — SHAP Explanation Tool.

Wraps the SHAP TreeExplainer into a callable tool for the AI assistant and API.
"""

from typing import Dict, Any, Optional
from ai.explainability.shap_explainer import explain_prediction
from ai.tools.prediction_tool import normalize_datetime, normalize_temperature, VALID_WEATHER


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
    """
    Compute SHAP feature attribution breakdown for an observation.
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

    return explain_prediction(obs, top_n=top_n, include_llm_summary=include_llm_summary)

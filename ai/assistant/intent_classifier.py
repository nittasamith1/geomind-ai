"""
GeoMind AI — Intent Classifier & Parameter Extractor.

Parses natural-language queries into structured intents and validated parameters
for ML function calling without vector search or external dependencies.
"""

import re
from datetime import datetime, timedelta
from typing import Dict, Any, Tuple


class TrafficIntent:
    PREDICTION = "prediction"
    COMPARISON = "comparison"
    EXPLANATION = "explanation"
    ANALYTICS = "analytics"
    GENERAL_QA = "general_qa"


def extract_parameters_from_text(query: str) -> Dict[str, Any]:
    """
    Extract temporal and meteorological parameters from a user query.
    Returns normalized dictionary ready for execute_traffic_prediction.
    """
    q = query.lower()
    now = datetime.now()
    target_date = now + timedelta(days=1)  # Default tomorrow

    # 1. Hour detection
    target_hour = 8  # Default morning rush
    hour_ampm_match = re.search(r'\b(\d{1,2})(?::(\d{2}))?\s*(am|pm)\b', q)
    hour_24_match = re.search(r'\b([01]?\d|2[0-3]):([0-5]\d)\b', q)

    if hour_ampm_match:
        h = int(hour_ampm_match.group(1))
        meridiem = hour_ampm_match.group(3)
        if meridiem == "pm" and h < 12:
            target_hour = h + 12
        elif meridiem == "am" and h == 12:
            target_hour = 0
        else:
            target_hour = h % 24
    elif hour_24_match:
        target_hour = int(hour_24_match.group(1))
    elif "late night" in q or "midnight" in q:
        target_hour = 2
    elif "early morning" in q:
        target_hour = 6
    elif "morning" in q:
        target_hour = 8
    elif "midday" in q or "noon" in q:
        target_hour = 12
    elif "afternoon" in q:
        target_hour = 15
    elif "evening" in q or "rush" in q:
        target_hour = 17
    elif "night" in q or "tonight" in q:
        target_hour = 21

    # 2. Day detection
    if "today" in q or "tonight" in q:
        target_date = now
    elif "tomorrow" in q:
        target_date = now + timedelta(days=1)
    elif "weekend" in q or "sunday" in q:
        days_ahead = 6 - now.weekday()
        if days_ahead <= 0:
            days_ahead += 7
        target_date = now + timedelta(days=days_ahead)
    elif "saturday" in q:
        days_ahead = 5 - now.weekday()
        if days_ahead <= 0:
            days_ahead += 7
        target_date = now + timedelta(days=days_ahead)

    iso_datetime = f"{target_date.year:04d}-{target_date.month:02d}-{target_date.day:02d}T{target_hour:02d}:00:00"

    # 3. Weather detection
    weather = "Clear"
    rain = 0.0
    snow = 0.0
    temp_c = 15.0

    if "snow" in q or "blizzard" in q or "freezing" in q:
        weather = "Snow"
        snow = 4.0
        temp_c = -4.0
    elif "thunderstorm" in q or "storm" in q:
        weather = "Thunderstorm"
        rain = 25.0
        temp_c = 18.0
    elif "rain" in q or "shower" in q or "wet" in q:
        weather = "Rain"
        rain = 8.0
        temp_c = 14.0
    elif "cloud" in q or "overcast" in q:
        weather = "Clouds"
        temp_c = 16.0
    elif "fog" in q or "mist" in q:
        weather = "Fog"
        temp_c = 10.0

    # 4. Temperature detection — require explicit temperature unit or 'temp' keyword
    # Prevents matching hour numbers ("8 AM") or years ("2026") as Celsius temperatures.
    temp_unit_match = re.search(
        r'(-?\d{1,3}(?:\.\d+)?)\s*(?:°\s*(c|celsius|k|kelvin)?|(?:deg|degrees)\s*(c|celsius|k|kelvin)?|(c|celsius|k|kelvin))\b',
        q,
    )
    temp_kw_match = re.search(
        r'(?:temp|temperature)\s*(?:of|is|at|=|:)?\s*(-?\d{1,3}(?:\.\d+)?)\b',
        q,
    )
    if temp_unit_match:
        val = float(temp_unit_match.group(1))
        unit = (temp_unit_match.group(2) or temp_unit_match.group(3) or temp_unit_match.group(4) or "").lower()
        if unit in ("k", "kelvin") or val > 150:
            temp_k = val
        else:
            temp_k = round(val + 273.15, 2)
    elif temp_kw_match:
        val = float(temp_kw_match.group(1))
        temp_k = val if val > 150 else round(val + 273.15, 2)
    else:
        temp_k = round(temp_c + 273.15, 2)

    # 5. Model selection
    model_type = "xgboost"
    if "random forest" in q:
        model_type = "random_forest"
    elif "ridge" in q:
        model_type = "ridge_regression"

    return {
        "date_time": iso_datetime,
        "temp": temp_k,
        "weather_main": weather,
        "rain_1h": rain,
        "snow_1h": snow,
        "clouds_all": 40.0 if weather != "Clear" else 15.0,
        "holiday": "None",
        "model_type": model_type,
    }


def classify_user_intent(query: str) -> Tuple[str, Dict[str, Any]]:
    """
    Determine if a user query requires ML prediction, model comparison,
    SHAP explanation, telemetry analytics, or domain QA.
    """
    q = query.lower().strip()

    # 1. General model benchmark QA check
    if any(k in q for k in ["which model performs best", "which ml model performs best", "best model", "most accurate model", "model benchmark"]):
        return TrafficIntent.GENERAL_QA, {}

    # 2. Model comparison intent
    if any(k in q for k in ["compare model", "compare all", "model comparison", "xgboost vs", "compare traffic"]):
        params = extract_parameters_from_text(query)
        return TrafficIntent.COMPARISON, params

    # 3. SHAP Explainability intent
    if any(k in q for k in ["explain", "feature importance", "shap", "why is the prediction", "why is traffic predicted", "what factors drove", "contributing features", "attribution"]):
        params = extract_parameters_from_text(query)
        return TrafficIntent.EXPLANATION, params

    # 4. Telemetry analytics intent
    if any(k in q for k in ["analytic", "telemetry", "recent prediction", "history", "busiest hour", "database log", "summarize prediction"]):
        return TrafficIntent.ANALYTICS, {}

    # 5. ML Prediction intent
    prediction_triggers = [
        "predict", "forecast", "what is traffic", "what will traffic",
        "traffic at", "volume at", "traffic tomorrow", "traffic today",
        "how busy", "congestion at", "expected traffic", "how many vehicles"
    ]
    if any(trigger in q for trigger in prediction_triggers):
        params = extract_parameters_from_text(query)
        return TrafficIntent.PREDICTION, params

    # Default to General Domain QA
    return TrafficIntent.GENERAL_QA, {}

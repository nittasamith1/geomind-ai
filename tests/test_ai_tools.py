"""
Tests for GeoMind AI ML Function Calling (Phase 2).

Validates:
1. ML prediction tool (execute_traffic_prediction).
2. Model comparison tool (execute_model_comparison).
3. Telemetry analytics tool (execute_traffic_analytics).
4. Intent classification and parameter extraction (classify_user_intent).
5. Grounded tool execution within TrafficAssistant.
6. FastAPI /ai/chat endpoint with tool integration.
"""

import sys
from pathlib import Path
import pytest
from fastapi.testclient import TestClient

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from api.main import app
from ai.tools.prediction_tool import (
    execute_traffic_prediction,
    normalize_datetime,
    normalize_temperature,
)
from ai.tools.comparison_tool import execute_model_comparison
from ai.tools.analytics_tool import execute_traffic_analytics
from ai.assistant.intent_classifier import (
    classify_user_intent,
    extract_parameters_from_text,
    TrafficIntent,
)
from ai.assistant.traffic_assistant import get_traffic_assistant

client = TestClient(app)


def test_prediction_tool_execution():
    """Verify ML prediction tool executes actual inference and normalizes inputs."""
    # Test Celsius conversion
    assert normalize_temperature(15.0) == 288.15
    assert normalize_temperature(288.15) == 288.15

    # Run real ML prediction
    res = execute_traffic_prediction(
        date_time="2026-10-01T08:00:00",
        temp=15.0,  # 15°C
        weather_main="Clear",
        model_type="xgboost",
    )
    assert res["status"] == "success"
    assert res["model_used"] == "xgboost"
    assert res["predicted_volume"] > 0
    assert "traffic_level" in res
    assert "summary" in res
    assert res["weather"]["temp_celsius"] == 15.0


def test_comparison_tool_execution():
    """Verify model comparison tool runs all 3 models on the same input."""
    res = execute_model_comparison(
        date_time="2026-10-01T08:00:00",
        temp=20.0,
        weather_main="Clear",
    )
    assert res["status"] == "success"
    assert len(res["results"]) == 3
    models_found = [r["model"] for r in res["results"]]
    assert "xgboost" in models_found
    assert "random_forest" in models_found
    assert "ridge_regression" in models_found
    assert res["consensus_average_volume"] > 0
    assert res["spread_veh_hr"] >= 0


def test_analytics_tool_execution():
    """Verify analytics tool aggregates prediction history cleanly."""
    res = execute_traffic_analytics(limit=50)
    assert res["status"] in ("success", "empty")
    if res["status"] == "success":
        assert res["total_predictions_analyzed"] > 0
        assert "average_volume_veh_hr" in res
        assert "congestion_level_breakdown" in res


def test_intent_classification():
    """Verify user queries are accurately mapped to the correct intent."""
    intent_pred, params_pred = classify_user_intent("Predict traffic tomorrow at 8 AM with rain")
    assert intent_pred == TrafficIntent.PREDICTION
    assert "08:00:00" in params_pred["date_time"]
    assert params_pred["weather_main"] == "Rain"
    # Ensure hour "8 AM" is not misparsed as 8°C (should use Rain default 14°C -> 287.15 K)
    assert params_pred["temp"] == 287.15

    # Explicit temperature unit parsing
    _, params_temp = classify_user_intent("Predict traffic tomorrow at 8 AM with 25C and clear weather")
    assert params_temp["temp"] == 298.15

    intent_comp, _ = classify_user_intent("Compare all models for morning rush hour traffic")
    assert intent_comp == TrafficIntent.COMPARISON

    intent_analytics, _ = classify_user_intent("Show me the recent prediction telemetry and analytics")
    assert intent_analytics == TrafficIntent.ANALYTICS

    intent_qa, _ = classify_user_intent("Why is traffic volume high during morning rush hours?")
    assert intent_qa == TrafficIntent.GENERAL_QA


@pytest.mark.asyncio
async def test_assistant_tool_execution():
    """Verify TrafficAssistant executes ML tools when asked for predictions."""
    assistant = get_traffic_assistant()

    # Prediction query
    res = await assistant.ask("What is the predicted traffic tomorrow at 8 AM?")
    assert res["status"] == "success"
    assert res["intent"] == TrafficIntent.PREDICTION
    assert res["tool_executed"] == "execute_traffic_prediction"
    assert "vehicles/hour" in res["response"]

    # Model comparison query
    res_comp = await assistant.ask("Compare all models for traffic tomorrow at 5 PM")
    assert res_comp["status"] == "success"
    assert res_comp["intent"] == TrafficIntent.COMPARISON
    assert res_comp["tool_executed"] == "execute_model_comparison"


def test_api_chat_tool_calling():
    """Verify POST /ai/chat returns tool execution telemetry in response."""
    payload = {"message": "Predict traffic tomorrow at 8 AM"}
    response = client.post("/ai/chat", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "success"
    assert data["intent"] == "prediction"
    assert data["tool_executed"] == "execute_traffic_prediction"
    assert "vehicles/hour" in data["response"]

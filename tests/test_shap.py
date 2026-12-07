"""
Tests for GeoMind AI Explainable AI (SHAP) Module (Phase 3).

Validates:
1. TreeExplainer initialization and mathematical additivity (Base + SHAP sum = Pred).
2. Local feature attribution extraction (positive vs negative drivers).
3. Tool execution (execute_shap_explanation).
4. FastAPI endpoint POST /ai/explain.
5. AI Assistant SHAP intent recognition and response formatting.
"""

import sys
from pathlib import Path
import pytest
from fastapi.testclient import TestClient

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from api.main import app
from ai.explainability.shap_explainer import get_shap_explainer, explain_prediction
from ai.tools.explanation_tool import execute_shap_explanation
from ai.assistant.traffic_assistant import get_traffic_assistant
from ai.assistant.intent_classifier import classify_user_intent, TrafficIntent

client = TestClient(app)


def test_shap_explainer_initialization_and_additivity():
    """Verify TreeExplainer computes mathematically valid local attributions."""
    explainer = get_shap_explainer()
    assert explainer.explainer is not None

    obs = {
        "date_time": "2026-10-01T08:00:00",
        "temp": 288.15,
        "rain_1h": 0.0,
        "snow_1h": 0.0,
        "clouds_all": 20.0,
        "weather_main": "Clear",
        "holiday": "None",
        "road_condition": "Dry / Normal",
    }

    result = explainer.explain_prediction(obs, top_n=6)
    assert result["status"] == "success"
    assert result["model"] == "xgboost"
    assert result["predicted_volume"] > 0
    assert result["base_value"] > 0
    assert len(result["feature_contributions"]) > 0
    assert len(result["top_positive_features"]) > 0

    # Verify additivity holds approximately
    pred_vol = result["predicted_volume"]
    base_val = result["base_value"]
    net_delta = result["net_delta_veh_hr"]
    assert abs((base_val + net_delta) - pred_vol) < 2.0


def test_shap_explanation_tool():
    """Verify execute_shap_explanation tool executes with normalized parameters."""
    res = execute_shap_explanation(
        date_time="2026-10-01T08:00:00",
        temp=15.0,  # Celsius
        weather_main="Clear",
        top_n=5,
    )
    assert res["status"] == "success"
    assert "top_positive_features" in res
    assert "natural_language_explanation" in res
    assert len(res["feature_contributions"]) <= 5


def test_fastapi_ai_explain_endpoint():
    """Verify POST /ai/explain returns structured SHAP attributions."""
    payload = {
        "date_time": "2026-10-01T08:00:00",
        "temp": 18.0,
        "weather_main": "Clear",
        "rain_1h": 0.0,
        "top_n": 6,
    }
    response = client.post("/ai/explain", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "success"
    assert data["model"] == "xgboost"
    assert data["predicted_volume"] > 0
    assert "base_value" in data
    assert "feature_contributions" in data
    assert len(data["feature_contributions"]) > 0


@pytest.mark.asyncio
async def test_assistant_shap_intent_and_explanation():
    """Verify AI Assistant recognizes explanation requests and returns SHAP attribution."""
    intent, params = classify_user_intent("Explain the prediction for tomorrow at 8 AM")
    assert intent == TrafficIntent.EXPLANATION

    assistant = get_traffic_assistant()
    res = await assistant.ask("Explain the prediction for traffic tomorrow at 8 AM")
    assert res["status"] == "success"
    assert res["intent"] == TrafficIntent.EXPLANATION
    assert res["tool_executed"] == "execute_shap_explanation"
    assert "SHAP" in res["response"]
    assert "Baseline Average" in res["response"] or "Expected Baseline" in res["response"]

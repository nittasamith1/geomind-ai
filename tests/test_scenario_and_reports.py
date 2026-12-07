"""
Tests for GeoMind AI Scenario Simulator and AI Traffic Reports (Phase 5).

Validates:
1. What-If scenario simulation between Scenario A and Scenario B.
2. Metric deltas: delta volume, percent change, capacity shift, level transition.
3. AI executive traffic report generation from telemetry.
4. FastAPI endpoints: POST /ai/scenario and GET /ai/report.
"""

import sys
from pathlib import Path
import pytest
from fastapi.testclient import TestClient

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from api.main import app
from ai.simulator.scenario_simulator import simulate_scenario_comparison
from ai.reports.traffic_reporter import generate_ai_traffic_report

client = TestClient(app)


def test_scenario_simulation_comparison():
    """Verify What-If Simulator calculates accurate empirical deltas between two scenarios."""
    scenario_a = {
        "name": "Rush Hour Clear (20C)",
        "date_time": "2026-10-01T08:00:00",
        "temp": 20.0,
        "weather_main": "Clear",
        "rain_1h": 0.0,
        "clouds_all": 10.0,
        "holiday": "None",
        "model_type": "xgboost",
    }
    scenario_b = {
        "name": "Night Low Volume (10C)",
        "date_time": "2026-10-01T02:00:00",
        "temp": 10.0,
        "weather_main": "Clear",
        "rain_1h": 0.0,
        "clouds_all": 0.0,
        "holiday": "None",
        "model_type": "xgboost",
    }

    result = simulate_scenario_comparison(scenario_a, scenario_b)
    assert result["status"] == "success"
    assert "scenario_a" in result and "scenario_b" in result
    assert "comparison_delta" in result

    d = result["comparison_delta"]
    vol_a = result["scenario_a"]["predicted_volume"]
    vol_b = result["scenario_b"]["predicted_volume"]

    # Rush hour should be much higher than night
    assert vol_a > vol_b
    assert d["volume_delta_veh_hr"] < 0  # From A to B is a reduction
    assert d["direction"] == "decrease"
    assert "ai_explanation" in result


def test_ai_traffic_report_generation():
    """Verify executive intelligence report compiles cleanly from telemetry."""
    report = generate_ai_traffic_report(limit=100)
    assert report["status"] in ("success", "empty")
    assert "report_title" in report
    assert "generated_at" in report
    if report["status"] == "success":
        assert "report_markdown" in report
        assert "Executive Summary" in report["report_markdown"]
        assert "Transportation Management Recommendations" in report["report_markdown"]


def test_fastapi_scenario_endpoint():
    """Verify POST /ai/scenario executes simulation via HTTP API."""
    payload = {
        "scenario_a": {
            "name": "Scenario A",
            "date_time": "2026-10-01T08:00:00",
            "temp": 20.0,
            "weather_main": "Clear",
            "rain_1h": 0.0,
            "snow_1h": 0.0,
            "clouds_all": 20.0,
            "holiday": "None",
            "model_type": "xgboost",
        },
        "scenario_b": {
            "name": "Scenario B",
            "date_time": "2026-10-01T08:00:00",
            "temp": 12.0,
            "weather_main": "Rain",
            "rain_1h": 15.0,
            "snow_1h": 0.0,
            "clouds_all": 80.0,
            "holiday": "None",
            "model_type": "xgboost",
        }
    }
    response = client.post("/ai/scenario", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "success"
    assert "comparison_delta" in data
    assert "ai_explanation" in data


def test_fastapi_report_endpoint():
    """Verify GET /ai/report returns executive briefing."""
    response = client.get("/ai/report?limit=100")
    assert response.status_code == 200
    data = response.json()
    assert "report_title" in data
    assert "status" in data

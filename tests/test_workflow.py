"""
Tests for GeoMind AI LangGraph Workflow Module (Phase 4).

Validates:
1. StateGraph compilation and structure.
2. Conditional routing from IntentRouterNode.
3. Chained execution: PredictNode -> ExplanationNode (SHAP) -> ResponseNode.
4. Comparison and Analytics pipeline routing.
5. End-to-end execution through run_traffic_workflow().
"""

import sys
from pathlib import Path
import pytest

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from ai.workflows.graph import traffic_graph, run_traffic_workflow
from ai.assistant.intent_classifier import TrafficIntent


def test_workflow_compilation_and_nodes():
    """Verify LangGraph StateGraph is compiled with all required nodes."""
    assert traffic_graph is not None
    # LangGraph compiled graph exposes nodes
    assert hasattr(traffic_graph, "nodes")
    node_names = list(traffic_graph.nodes.keys())
    for expected_node in ["router", "predict", "explain", "compare", "analytics", "respond"]:
        assert expected_node in node_names, f"Node {expected_node} missing from LangGraph"


@pytest.mark.asyncio
async def test_prediction_chained_to_shap_workflow():
    """Verify prediction queries execute Prediction -> SHAP Explanation -> Response."""
    res = await run_traffic_workflow("Predict traffic volume tomorrow at 8 AM with clear skies")
    assert res["status"] == "success"
    assert res["intent"] == TrafficIntent.PREDICTION
    assert res["tool_executed"] == "execute_traffic_prediction"
    assert res["prediction_data"] is not None
    assert res["prediction_data"]["predicted_volume"] > 0
    # Chained SHAP execution
    assert res["shap_data"] is not None
    assert len(res["shap_data"]["feature_contributions"]) > 0
    # Response includes both forecast and SHAP attributions
    assert "GeoMind Traffic Forecast" in res["response"]
    assert "Top Driving Factors" in res["response"]


@pytest.mark.asyncio
async def test_comparison_workflow():
    """Verify model comparison queries route directly to ComparisonNode."""
    res = await run_traffic_workflow("Compare all models for traffic tomorrow at 5 PM")
    assert res["status"] == "success"
    assert res["intent"] == TrafficIntent.COMPARISON
    assert res["comparison_data"] is not None
    assert len(res["comparison_data"]["results"]) == 3
    assert "Multi-Model Traffic Comparison" in res["response"]


@pytest.mark.asyncio
async def test_analytics_workflow():
    """Verify telemetry queries route directly to AnalyticsNode."""
    res = await run_traffic_workflow("Show me recent traffic prediction analytics and history")
    assert res["status"] == "success"
    assert res["intent"] == TrafficIntent.ANALYTICS
    assert res["analytics_data"] is not None
    assert "Cloud Telemetry & Prediction Analytics" in res["response"]


@pytest.mark.asyncio
async def test_general_qa_workflow():
    """Verify domain inquiries route directly to ResponseNode for LLM synthesis."""
    res = await run_traffic_workflow("Why is traffic volume high during morning rush hours?")
    assert res["status"] == "success"
    assert res["intent"] == TrafficIntent.GENERAL_QA
    assert len(res["response"]) > 0

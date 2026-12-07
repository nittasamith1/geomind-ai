"""
GeoMind AI — LangGraph Workflow Graph Definition.

Assembles and compiles the stateful conditional workflow:
Intent Router -> (Prediction -> SHAP Analysis) | Comparison | Analytics -> Response Node -> END.
"""

import time
from datetime import datetime, timezone
from typing import Dict, Any, Optional, List

from langgraph.graph import StateGraph, END

from src.logger import logger
from ai.workflows.state import TrafficWorkflowState
from ai.workflows.nodes import (
    intent_router_node,
    prediction_node,
    explanation_node,
    comparison_node,
    analytics_node,
    response_node,
)
from ai.assistant.intent_classifier import TrafficIntent
from ai.llm.llm_provider import is_llm_configured, DEFAULT_MODEL


def route_intent(state: TrafficWorkflowState) -> str:
    """
    Conditional routing function evaluated after IntentRouterNode.
    """
    intent = state.get("intent", TrafficIntent.GENERAL_QA)
    if intent == TrafficIntent.PREDICTION:
        return "predict"
    elif intent == TrafficIntent.EXPLANATION:
        return "explain"
    elif intent == TrafficIntent.COMPARISON:
        return "compare"
    elif intent == TrafficIntent.ANALYTICS:
        return "analytics"
    else:
        return "respond"


def build_traffic_workflow() -> Any:
    """
    Build and compile the LangGraph StateGraph workflow for GeoMind AI.
    """
    builder = StateGraph(TrafficWorkflowState)

    # 1. Register workflow nodes
    builder.add_node("router", intent_router_node)
    builder.add_node("predict", prediction_node)
    builder.add_node("explain", explanation_node)
    builder.add_node("compare", comparison_node)
    builder.add_node("analytics", analytics_node)
    builder.add_node("respond", response_node)

    # 2. Entry point
    builder.set_entry_point("router")

    # 3. Conditional routing edges from router
    builder.add_conditional_edges(
        "router",
        route_intent,
        {
            "predict": "predict",
            "explain": "explain",
            "compare": "compare",
            "analytics": "analytics",
            "respond": "respond",
        },
    )

    # 4. Pipeline sequence edges
    # Prediction pipeline automatically runs SHAP attribution before synthesis
    builder.add_edge("predict", "explain")
    builder.add_edge("explain", "respond")
    builder.add_edge("compare", "respond")
    builder.add_edge("analytics", "respond")
    builder.add_edge("respond", END)

    compiled = builder.compile()
    logger.info("LangGraph Traffic Workflow compiled successfully.")
    return compiled


# Compiled singleton instance
traffic_graph = build_traffic_workflow()


async def run_traffic_workflow(
    user_query: str,
    history: Optional[List[Dict[str, str]]] = None,
) -> Dict[str, Any]:
    """
    Execute a user query through the compiled LangGraph workflow.
    Returns structured results, telemetry, and final grounded response.
    """
    t0 = time.perf_counter()
    initial_state: TrafficWorkflowState = {
        "user_query": user_query.strip(),
        "history": history,
        "status": "in_progress",
    }

    try:
        final_state = await traffic_graph.ainvoke(initial_state)
        latency_ms = round((time.perf_counter() - t0) * 1000, 2)
        tool_data = (
            final_state.get("prediction_data")
            or final_state.get("comparison_data")
            or final_state.get("analytics_data")
            or final_state.get("shap_data")
        )

        return {
            "status": final_state.get("status", "success"),
            "response": final_state.get("final_response", ""),
            "intent": final_state.get("intent", TrafficIntent.GENERAL_QA),
            "tool_executed": final_state.get("tool_executed"),
            "tool_data": tool_data,
            "prediction_data": final_state.get("prediction_data"),
            "shap_data": final_state.get("shap_data"),
            "comparison_data": final_state.get("comparison_data"),
            "analytics_data": final_state.get("analytics_data"),
            "model_used": final_state.get("model_used", DEFAULT_MODEL),
            "is_live_gemini": bool(final_state.get("used_live_gemini", is_llm_configured())),
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "latency_ms": latency_ms,
        }
    except Exception as e:
        logger.error(f"LangGraph execution error: {e}")
        latency_ms = round((time.perf_counter() - t0) * 1000, 2)
        return {
            "status": "error",
            "response": f"⚠️ Workflow execution encountered an issue: {e}",
            "intent": TrafficIntent.GENERAL_QA,
            "tool_executed": None,
            "model_used": DEFAULT_MODEL,
            "is_live_gemini": is_llm_configured(),
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "latency_ms": latency_ms,
        }

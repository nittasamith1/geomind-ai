"""
GeoMind AI — LangGraph Workflow Orchestration.

Defines the shared TrafficWorkflowState, workflow nodes, conditional router,
and compiled StateGraph pipeline:
  Intent Router -> (Prediction -> SHAP Explanation) | Comparison | Analytics -> Gemini Response -> END
"""

import time
from datetime import datetime, timezone
from typing import TypedDict, Optional, List, Dict, Any

from langgraph.graph import StateGraph, END

from src.logger import logger
from ai.intent import classify_user_intent, TrafficIntent
from ai.tools import (
    execute_traffic_prediction,
    execute_shap_explanation,
    execute_model_comparison,
    execute_traffic_analytics,
)
from ai.llm import get_llm, is_llm_configured, asynthesize_with_gemini, DEFAULT_MODEL
from ai.prompts import SYSTEM_PROMPT, get_chat_prompt_template, format_conversation_history


class TrafficWorkflowState(TypedDict, total=False):
    """Shared typed state passed across LangGraph nodes."""
    user_query: str
    history: Optional[List[Dict[str, str]]]
    intent: Optional[str]
    params: Optional[Dict[str, Any]]
    prediction_data: Optional[Dict[str, Any]]
    shap_data: Optional[Dict[str, Any]]
    comparison_data: Optional[Dict[str, Any]]
    analytics_data: Optional[Dict[str, Any]]
    tool_executed: Optional[str]
    final_response: Optional[str]
    model_used: Optional[str]
    used_live_gemini: Optional[bool]
    latency_ms: Optional[float]
    status: str


def intent_router_node(state: TrafficWorkflowState) -> Dict[str, Any]:
    query = state.get("user_query", "")
    intent, params = classify_user_intent(query)
    logger.info(f"LangGraph [RouterNode]: intent={intent}")
    return {"intent": intent, "params": params}


def prediction_node(state: TrafficWorkflowState) -> Dict[str, Any]:
    params = state.get("params") or {}
    logger.info("LangGraph [PredictionNode]: Executing ML inference...")
    return {
        "prediction_data": execute_traffic_prediction(**params),
        "tool_executed": "execute_traffic_prediction",
    }


def explanation_node(state: TrafficWorkflowState) -> Dict[str, Any]:
    logger.info("LangGraph [ExplanationNode]: Computing SHAP attributions...")
    pred_data = state.get("prediction_data")
    if pred_data and pred_data.get("status") == "success":
        weather = pred_data.get("weather", {})
        shap_res = execute_shap_explanation(
            date_time=pred_data.get("target_datetime"),
            temp=weather.get("temp_celsius", 15.0),
            weather_main=weather.get("weather_main", "Clear"),
            rain_1h=weather.get("rain_1h", 0.0),
            snow_1h=weather.get("snow_1h", 0.0),
            clouds_all=weather.get("clouds_all", 20.0),
            top_n=5,
            include_llm_summary=False,
        )
    else:
        params = state.get("params") or {}
        shap_res = execute_shap_explanation(**params, include_llm_summary=False)

    return {
        "shap_data": shap_res,
        "tool_executed": state.get("tool_executed") or "execute_shap_explanation",
    }


def comparison_node(state: TrafficWorkflowState) -> Dict[str, Any]:
    params = state.get("params") or {}
    logger.info("LangGraph [ComparisonNode]: Executing model comparison...")
    return {
        "comparison_data": execute_model_comparison(**params),
        "tool_executed": "execute_model_comparison",
    }


def analytics_node(state: TrafficWorkflowState) -> Dict[str, Any]:
    logger.info("LangGraph [AnalyticsNode]: Fetching telemetry analytics...")
    return {
        "analytics_data": execute_traffic_analytics(limit=200),
        "tool_executed": "execute_traffic_analytics",
    }


async def _synthesize_grounded_insight(user_query: str, grounded_facts: str) -> tuple[str | None, str]:
    llm = get_llm()
    prompt = (
        f"User Question: {user_query}\n\n"
        f"Verified Results:\n{grounded_facts}\n\n"
        "Task: In 1–2 short, plain-English sentences, summarize what this means for a driver or planner "
        "using ONLY the verified numbers above. Do not repeat all bullet points or use technical jargon."
    )
    insight = await asynthesize_with_gemini(prompt_text=prompt, system_prompt=SYSTEM_PROMPT, max_tokens=160)
    return insight, llm.model_name


async def response_node(state: TrafficWorkflowState) -> Dict[str, Any]:
    raw_query = state.get("user_query", "")
    pred_data = state.get("prediction_data")
    shap_data = state.get("shap_data")
    comp_data = state.get("comparison_data")
    ana_data = state.get("analytics_data")
    llm = get_llm()

    if pred_data and pred_data.get("status") == "success":
        w = pred_data["weather"]
        m = pred_data["model_used"].upper()
        dt_clean = pred_data["target_datetime"].replace("T", " ")[:16]
        lines = [
            "### 🚦 GeoMind Traffic Forecast\n",
            f"- **When:** `{dt_clean}`",
            f"- **Expected Volume:** **{pred_data['predicted_volume']:,.1f} vehicles/hour** (**{pred_data['traffic_level']}** · {pred_data['congestion_capacity_pct']}% capacity)",
            f"- **Weather:** {w['weather_main']}, {w['temp_celsius']}°C (Rain: {w['rain_1h']} mm/hr)",
            f"- **Summary:** {pred_data['summary']}",
        ]
        if shap_data and shap_data.get("status") == "success":
            lines.append("\n#### Top Driving Factors (SHAP)")
            for feat in shap_data.get("feature_contributions", [])[:3]:
                sign = "▲" if feat["shap_value"] >= 0 else "▼"
                lines.append(f"- {sign} **{feat['feature']}:** `{feat['impact_veh_hr']}`")

        insight, active_model = await _synthesize_grounded_insight(raw_query, "\n".join(lines))
        if insight:
            lines.append(f"\n#### 💡 Quick Takeaway\n{insight}")
        return {"final_response": "\n".join(lines), "status": "success", "model_used": active_model, "used_live_gemini": bool(insight)}

    if shap_data and shap_data.get("status") == "success":
        lines = [
            "### 🔍 Why This Traffic Volume Is Predicted (SHAP)\n",
            f"- **Forecast:** **{shap_data['predicted_volume']:,.1f} vehicles/hour** ({shap_data['traffic_level']})",
            f"- **Baseline Average:** `{shap_data['base_value']:,.1f} vehicles/hour` (Net shift: **{'+' if shap_data['net_delta_veh_hr'] >= 0 else ''}{shap_data['net_delta_veh_hr']:,.1f} veh/hr**)",
            "\n#### Main Contributing Factors",
        ]
        for feat in shap_data.get("feature_contributions", [])[:4]:
            sign = "▲" if feat["shap_value"] >= 0 else "▼"
            lines.append(f"- {sign} **{feat['feature']}:** `{feat['impact_veh_hr']}`")

        insight, active_model = await _synthesize_grounded_insight(raw_query, "\n".join(lines))
        if insight:
            lines.append(f"\n#### 💡 Quick Takeaway\n{insight}")
        return {"final_response": "\n".join(lines), "status": "success", "model_used": active_model, "used_live_gemini": bool(insight)}

    if comp_data and comp_data.get("status") == "success":
        dt_clean = comp_data["target_datetime"].replace("T", " ")[:16]
        lines = [
            "### ⚖️ Multi-Model Traffic Comparison\n",
            f"- **Target:** `{dt_clean}` ({comp_data['weather']}, {comp_data['temp_celsius']}°C)\n",
            "| Model | Volume | Level | Capacity |",
            "|---|---|---|---|",
        ]
        for r in comp_data.get("results", []):
            if "predicted_volume" in r:
                label = r["model"].replace("_", " ").title()
                lines.append(
                    f"| **{label}** | {r['predicted_volume']:,.1f} veh/hr | {r['traffic_level']} | {r['congestion_capacity_pct']}% |"
                )
        lines.append(f"\n- **Model Average:** **{comp_data['consensus_average_volume']:,.1f} veh/hr** (Spread: {comp_data['spread_veh_hr']} veh/hr)")

        insight, active_model = await _synthesize_grounded_insight(raw_query, "\n".join(lines))
        if insight:
            lines.append(f"\n#### 💡 Quick Takeaway\n{insight}")
        return {"final_response": "\n".join(lines), "status": "success", "model_used": active_model, "used_live_gemini": bool(insight)}

    if ana_data and ana_data.get("status") == "success":
        busiest = ana_data.get("busiest_hour_of_day")
        busiest_str = f"{busiest:02d}:00" if busiest is not None else "N/A"
        levels_str = ", ".join(f"{k}: {v}" for k, v in ana_data.get("congestion_level_breakdown", {}).items())
        lines = [
            "### 📊 Cloud Telemetry & Prediction Analytics\n",
            f"- **Predictions Analyzed:** **{ana_data['total_predictions_analyzed']}**",
            f"- **Average Traffic Volume:** **{ana_data['average_volume_veh_hr']:,.1f} veh/hr**",
            f"- **Busiest Hour:** **{busiest_str}**",
            f"- **Congestion Breakdown:** {levels_str}",
        ]
        insight, active_model = await _synthesize_grounded_insight(raw_query, "\n".join(lines))
        if insight:
            lines.append(f"\n#### 💡 Quick Takeaway\n{insight}")
        return {"final_response": "\n".join(lines), "status": "success", "model_used": active_model, "used_live_gemini": bool(insight)}

    history = state.get("history")
    chain = get_chat_prompt_template() | llm
    try:
        res = await chain.ainvoke({
            "input": raw_query,
            "history": format_conversation_history(history),
        })
        text = res.content if hasattr(res, "content") else str(res)
        used_live = bool(llm.last_call_live)
    except Exception as e:
        logger.error(f"ResponseNode QA error: {e}")
        text = llm._generate_offline_fallback(raw_query)
        used_live = False

    return {"final_response": text, "status": "success", "model_used": llm.model_name, "used_live_gemini": used_live}


def route_intent(state: TrafficWorkflowState) -> str:
    intent = state.get("intent", TrafficIntent.GENERAL_QA)
    return {
        TrafficIntent.PREDICTION: "predict",
        TrafficIntent.EXPLANATION: "explain",
        TrafficIntent.COMPARISON: "compare",
        TrafficIntent.ANALYTICS: "analytics",
    }.get(intent, "respond")


def build_traffic_workflow() -> Any:
    """Build and compile the LangGraph StateGraph workflow for GeoMind AI."""
    builder = StateGraph(TrafficWorkflowState)
    builder.add_node("router", intent_router_node)
    builder.add_node("predict", prediction_node)
    builder.add_node("explain", explanation_node)
    builder.add_node("compare", comparison_node)
    builder.add_node("analytics", analytics_node)
    builder.add_node("respond", response_node)

    builder.set_entry_point("router")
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
    builder.add_edge("predict", "explain")
    builder.add_edge("explain", "respond")
    builder.add_edge("compare", "respond")
    builder.add_edge("analytics", "respond")
    builder.add_edge("respond", END)

    compiled = builder.compile()
    logger.info("LangGraph Traffic Workflow compiled successfully.")
    return compiled


traffic_graph = build_traffic_workflow()


async def run_traffic_workflow(
    user_query: str,
    history: Optional[List[Dict[str, str]]] = None,
) -> Dict[str, Any]:
    """Execute a natural-language query through the compiled LangGraph workflow."""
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
        return {
            "status": "error",
            "response": f"⚠️ Workflow execution encountered an issue: {e}",
            "intent": TrafficIntent.GENERAL_QA,
            "tool_executed": None,
            "model_used": DEFAULT_MODEL,
            "is_live_gemini": is_llm_configured(),
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "latency_ms": round((time.perf_counter() - t0) * 1000, 2),
        }

"""
GeoMind AI — LangGraph Workflow Nodes.

Encapsulates individual pipeline stages:
1. IntentRouterNode: Classifies user intent and extracts parameters.
2. PredictionNode: Executes classical ML inference on XGBoost.
3. ExplanationNode: Computes SHAP feature attributions on predictions.
4. ComparisonNode: Executes multi-model side-by-side inference.
5. AnalyticsNode: Fetches and aggregates prediction telemetry.
6. ResponseNode: Synthesizes final grounded natural language response via Gemini.
"""

from typing import Dict, Any

from src.logger import logger
from ai.workflows.state import TrafficWorkflowState
from ai.assistant.intent_classifier import classify_user_intent, TrafficIntent
from ai.tools.prediction_tool import execute_traffic_prediction
from ai.tools.explanation_tool import execute_shap_explanation
from ai.tools.comparison_tool import execute_model_comparison
from ai.tools.analytics_tool import execute_traffic_analytics
from ai.llm.llm_provider import get_llm, asynthesize_with_gemini
from ai.llm.prompts import SYSTEM_PROMPT, get_chat_prompt_template, format_conversation_history


def intent_router_node(state: TrafficWorkflowState) -> Dict[str, Any]:
    """
    Step 1: Parse user query into structured intent and parameters.
    """
    query = state.get("user_query", "")
    intent, params = classify_user_intent(query)
    logger.info(f"LangGraph [RouterNode]: intent={intent}")
    return {"intent": intent, "params": params}


def prediction_node(state: TrafficWorkflowState) -> Dict[str, Any]:
    """
    Step 2A: Execute real ML prediction on XGBoost.
    """
    params = state.get("params") or {}
    logger.info("LangGraph [PredictionNode]: Executing ML inference...")
    pred_res = execute_traffic_prediction(**params)
    return {
        "prediction_data": pred_res,
        "tool_executed": "execute_traffic_prediction",
    }


def explanation_node(state: TrafficWorkflowState) -> Dict[str, Any]:
    """
    Step 2B: Compute SHAP feature attributions.
    If called after PredictionNode, analyzes the predicted observation directly.
    """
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

    prev_tool = state.get("tool_executed")
    return {
        "shap_data": shap_res,
        "tool_executed": prev_tool or "execute_shap_explanation",
    }


def comparison_node(state: TrafficWorkflowState) -> Dict[str, Any]:
    """
    Step 2C: Execute side-by-side model comparison.
    """
    params = state.get("params") or {}
    logger.info("LangGraph [ComparisonNode]: Executing model comparison...")
    comp_res = execute_model_comparison(**params)
    return {
        "comparison_data": comp_res,
        "tool_executed": "execute_model_comparison",
    }


def analytics_node(state: TrafficWorkflowState) -> Dict[str, Any]:
    """
    Step 2D: Aggregate prediction telemetry from Firestore.
    """
    logger.info("LangGraph [AnalyticsNode]: Fetching telemetry analytics...")
    ana_res = execute_traffic_analytics(limit=200)
    return {
        "analytics_data": ana_res,
        "tool_executed": "execute_traffic_analytics",
    }


async def _synthesize_grounded_insight(user_query: str, grounded_facts: str) -> tuple[str | None, str]:
    """
    Ask live Gemini to generate concise domain insights strictly grounded in verified ML numbers.
    Returns (insight_text_or_None, active_model_name).
    """
    llm = get_llm()
    prompt = (
        f"User Question: {user_query}\n\n"
        f"Verified GeoMind ML/Telemetry Results:\n{grounded_facts}\n\n"
        "Task: Provide a concise 2-3 sentence expert interpretation and 1 actionable traffic/commute "
        "recommendation based STRICTLY on the verified metrics above. Do NOT invent or alter any numbers."
    )
    insight = await asynthesize_with_gemini(
        prompt_text=prompt,
        system_prompt=SYSTEM_PROMPT,
        max_tokens=260,
    )
    return insight, llm.model_name


async def response_node(state: TrafficWorkflowState) -> Dict[str, Any]:
    """
    Step 3: Synthesize verified data into structured, professional responses using live Gemini.
    """
    raw_query = state.get("user_query", "")
    pred_data = state.get("prediction_data")
    shap_data = state.get("shap_data")
    comp_data = state.get("comparison_data")
    ana_data = state.get("analytics_data")
    llm = get_llm()

    # Case 1: Prediction + SHAP Workflow (Joined response)
    if pred_data and pred_data.get("status") == "success":
        vol = pred_data['predicted_volume']
        lvl = pred_data['traffic_level']
        cap = pred_data['congestion_capacity_pct']
        dt = pred_data['target_datetime']
        w = pred_data['weather']
        m = pred_data['model_used'].upper()
        summary = pred_data['summary']

        lines = [
            "### 🚦 GeoMind Traffic Forecast & Intelligence\n",
            f"**Target Window:** `{dt}`\n",
            f"• **Predicted Traffic Volume:** **{vol:,.1f} vehicles/hour**\n",
            f"• **Congestion Classification:** **{lvl}** ({cap}% of roadway capacity)\n",
            f"• **Inference Model:** `{m}` (Latency: {pred_data['inference_ms']}ms)\n",
            f"• **Meteorological Context:** {w['weather_main']} ({w['temp_celsius']}°C, Rain: {w['rain_1h']} mm/hr)\n\n",
            f"**Traffic Dynamics Analysis:**\n{summary}\n",
        ]

        if shap_data and shap_data.get("status") == "success":
            lines.append("\n**Top Driving Factors (SHAP Attribution):**")
            for idx, feat in enumerate(shap_data.get("feature_contributions", [])[:4], start=1):
                sign = "🔺" if feat["shap_value"] >= 0 else "🔻"
                lines.append(f"{idx}. {sign} **{feat['feature']}**: `{feat['impact_veh_hr']}` — *{feat['description']}*")

        grounded_card = "\n".join(lines)
        insight, active_model = await _synthesize_grounded_insight(raw_query, grounded_card)
        if insight:
            lines.append(f"\n**🤖 Gemini AI Insights & Recommendation:**\n{insight}")

        lines.append(f"\n*(Generated via LangGraph workflow orchestrating XGBoost R²=0.9570 + SHAP TreeExplainer.)*")
        return {
            "final_response": "\n".join(lines),
            "status": "success",
            "model_used": active_model,
            "used_live_gemini": bool(insight),
        }

    # Case 2: Standalone SHAP Explanation
    elif shap_data and shap_data.get("status") == "success":
        lines = [
            "### 🔍 Explainable AI (SHAP) Attribution Analysis\n",
            f"• **XGBoost Prediction:** **{shap_data['predicted_volume']:,.1f} vehicles/hour** ({shap_data['traffic_level']})",
            f"• **Corridor Expected Baseline ($E[X]$):** **{shap_data['base_value']:,.1f} vehicles/hour**",
            f"• **Net SHAP Shift:** **{'+' if shap_data['net_delta_veh_hr'] >= 0 else ''}{shap_data['net_delta_veh_hr']:,.1f} veh/hr** relative to baseline.\n",
            "**Primary Contributing Factors:**\n",
        ]
        for idx, feat in enumerate(shap_data.get("feature_contributions", [])[:5], start=1):
            sign = "🔺" if feat["shap_value"] >= 0 else "🔻"
            lines.append(f"{idx}. {sign} **{feat['feature']}**: `{feat['impact_veh_hr']}`\n   ↳ *{feat['description']}*")

        grounded_card = "\n".join(lines)
        insight, active_model = await _synthesize_grounded_insight(raw_query, grounded_card)
        if insight:
            lines.append(f"\n**🤖 Gemini AI Interpretation:**\n{insight}")

        lines.append("\n*(SHAP values represent exact additive vehicle count shifts relative to historical baseline.)*")
        return {
            "final_response": "\n".join(lines),
            "status": "success",
            "model_used": active_model,
            "used_live_gemini": bool(insight),
        }

    # Case 3: Model Comparison
    elif comp_data and comp_data.get("status") == "success":
        lines = [
            "### ⚖️ Multi-Model Traffic Comparison\n",
            f"**Target Timestamp:** `{comp_data['target_datetime']}` ({comp_data['weather']}, {comp_data['temp_celsius']}°C)\n",
            "| Model | Predicted Volume | Congestion Tier | Roadway Cap % | Latency |",
            "|---|---|---|---|---|",
        ]
        for r in comp_data.get("results", []):
            if "predicted_volume" in r:
                lines.append(
                    f"| **{r['model']}** | {r['predicted_volume']:,.1f} veh/hr | {r['traffic_level']} | {r['congestion_capacity_pct']}% | {r['inference_ms']}ms |"
                )
        lines.append(f"\n• **Consensus Average:** **{comp_data['consensus_average_volume']:,.1f} veh/hr**")
        lines.append(f"• **Model Spread:** {comp_data['spread_veh_hr']} veh/hr difference between estimators.")

        grounded_card = "\n".join(lines)
        insight, active_model = await _synthesize_grounded_insight(raw_query, grounded_card)
        if insight:
            lines.append(f"\n**🤖 Gemini AI Comparative Insight:**\n{insight}")

        return {
            "final_response": "\n".join(lines),
            "status": "success",
            "model_used": active_model,
            "used_live_gemini": bool(insight),
        }

    # Case 4: Telemetry Analytics
    elif ana_data and ana_data.get("status") == "success":
        busiest = ana_data.get('busiest_hour_of_day')
        busiest_str = f"{busiest:02d}:00" if busiest is not None else "N/A"
        levels_str = ", ".join(f"{k}: {v}" for k, v in ana_data.get("congestion_level_breakdown", {}).items())
        models_str = ", ".join(f"{k}: {v}" for k, v in ana_data.get("model_usage_breakdown", {}).items())

        lines = [
            "### 📊 Cloud Telemetry & Prediction Analytics\n",
            f"• **Total Inferences Analyzed:** **{ana_data['total_predictions_analyzed']}**\n",
            f"• **Corridor Average Volume:** **{ana_data['average_volume_veh_hr']:,.1f} veh/hr**\n",
            f"• **Identified Peak Commute Hour:** **{busiest_str}**\n",
            f"• **Congestion Distribution:** {levels_str}\n",
            f"• **Model Utilization:** {models_str}\n",
        ]

        grounded_card = "\n".join(lines)
        insight, active_model = await _synthesize_grounded_insight(raw_query, grounded_card)
        if insight:
            lines.append(f"**🤖 Gemini AI Telemetry Summary:**\n{insight}")

        return {
            "final_response": "\n".join(lines),
            "status": "success",
            "model_used": active_model,
            "used_live_gemini": bool(insight),
        }

    # Case 5: General Domain QA (LangChain Prompt Chain)
    else:
        history = state.get("history")
        prompt = get_chat_prompt_template()
        chain = prompt | llm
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

        return {
            "final_response": text,
            "status": "success",
            "model_used": llm.model_name,
            "used_live_gemini": used_live,
        }

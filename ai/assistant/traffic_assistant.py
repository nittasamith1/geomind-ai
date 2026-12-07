"""
GeoMind AI — Traffic Assistant Service with ML Tool Calling.

Coordinates intent recognition, deterministic tool execution (ML prediction,
model comparison, telemetry analytics), and grounded response generation.
"""

import time
from datetime import datetime, timezone
from typing import List, Dict, Any, Optional

from src.logger import logger
from ai.llm.llm_provider import get_llm, is_llm_configured
from ai.llm.prompts import get_chat_prompt_template, format_conversation_history
from ai.assistant.intent_classifier import classify_user_intent, TrafficIntent
from ai.tools.prediction_tool import execute_traffic_prediction
from ai.tools.comparison_tool import execute_model_comparison
from ai.tools.analytics_tool import execute_traffic_analytics
from ai.tools.explanation_tool import execute_shap_explanation


class TrafficAssistant:
    """
    Dedicated AI Traffic Assistant service managing dialogue state,
    ML tool execution, and grounded traffic intelligence responses.
    """

    def __init__(self, model_name: Optional[str] = None):
        self.llm = get_llm(model_name=model_name)
        self.prompt_template = get_chat_prompt_template()
        self.chain = self.prompt_template | self.llm
        logger.info(f"TrafficAssistant initialized with model={self.llm.model_name}")

    def _format_prediction_response(self, data: Dict[str, Any], user_query: str) -> str:
        """Format ML prediction results into a structured response."""
        if data.get("status") != "success":
            return f"⚠️ Prediction failed: {data.get('error', 'Unknown inference error')}"

        vol = data['predicted_volume']
        lvl = data['traffic_level']
        cap = data['congestion_capacity_pct']
        dt = data['target_datetime']
        w = data['weather']
        m = data['model_used'].upper()
        summary = data['summary']

        return (
            f"### 🚦 GeoMind Traffic Forecast\n\n"
            f"**Target Window:** `{dt}`\n\n"
            f"• **Predicted Traffic Volume:** **{vol:,.1f} vehicles/hour**\n"
            f"• **Congestion Classification:** **{lvl}** ({cap}% of roadway capacity)\n"
            f"• **Inference Model:** `{m}` (Latency: {data['inference_ms']}ms)\n"
            f"• **Environmental Context:** {w['weather_main']} ({w['temp_celsius']}°C, Rain: {w['rain_1h']} mm/hr)\n\n"
            f"**Traffic Dynamics Analysis:**\n{summary}\n\n"
            f"*(Forecast computed by production {m} regressor with 53 engineered temporal & meteorological features.)*"
        )

    def _format_comparison_response(self, data: Dict[str, Any], user_query: str) -> str:
        """Format multi-model comparison results."""
        if data.get("status") != "success":
            return "⚠️ Model comparison could not be completed."

        lines = [
            f"### ⚖️ Multi-Model Traffic Comparison\n",
            f"**Target Timestamp:** `{data['target_datetime']}` ({data['weather']}, {data['temp_celsius']}°C)\n",
            f"| Model | Predicted Volume | Congestion Tier | Roadway Cap % | Inference Time |",
            f"|---|---|---|---|---|",
        ]

        for r in data["results"]:
            if "predicted_volume" in r:
                lines.append(
                    f"| **{r['model']}** | {r['predicted_volume']:,.1f} veh/hr | {r['traffic_level']} | {r['congestion_capacity_pct']}% | {r['inference_ms']}ms |"
                )

        lines.append(f"\n• **Consensus Average:** **{data['consensus_average_volume']:,.1f} veh/hr**")
        lines.append(f"• **Model Spread:** {data['spread_veh_hr']} veh/hr difference between estimators.")
        lines.append(f"\n*Recommendation: XGBoost serves as the primary benchmark ($R^2=0.9570$, MAE=243.22).*")
        return "\n".join(lines)

    def _format_explanation_response(self, data: Dict[str, Any], user_query: str) -> str:
        """Format SHAP local feature attributions into a readable markdown breakdown."""
        if data.get("status") != "success":
            return f"⚠️ SHAP explanation error: {data.get('error')}"

        lines = [
            f"### 🔍 Explainable AI (SHAP) Attribution Analysis\n",
            f"• **XGBoost Prediction:** **{data['predicted_volume']:,.1f} vehicles/hour** ({data['traffic_level']})",
            f"• **Corridor Expected Baseline ($E[X]$):** **{data['base_value']:,.1f} vehicles/hour**",
            f"• **Net SHAP Shift:** **{'+' if data['net_delta_veh_hr'] >= 0 else ''}{data['net_delta_veh_hr']:,.1f} veh/hr** relative to baseline.\n",
            "**Primary Contributing Factors:**\n",
        ]

        for idx, feat in enumerate(data.get("feature_contributions", [])[:5], start=1):
            sign = "🔺" if feat["shap_value"] >= 0 else "🔻"
            lines.append(f"{idx}. {sign} **{feat['feature']}**: `{feat['impact_veh_hr']}`\n   ↳ *{feat['description']}*")

        lines.append(
            "\n*(SHAP values represent the exact additive vehicle count each feature pushes volume above or below the historical mean.)*"
        )
        return "\n".join(lines)

    def _format_analytics_response(self, data: Dict[str, Any]) -> str:
        """Format telemetry analytics results."""
        if data.get("status") == "empty":
            return "📊 **Telemetry Database:** No historical predictions recorded yet. Run a prediction to initialize telemetry."
        if data.get("status") != "success":
            return f"⚠️ Analytics query error: {data.get('error')}"

        busiest = data.get('busiest_hour_of_day')
        busiest_str = f"{busiest:02d}:00" if busiest is not None else "N/A"

        levels_str = ", ".join(f"{k}: {v}" for k, v in data.get("congestion_level_breakdown", {}).items())
        models_str = ", ".join(f"{k}: {v}" for k, v in data.get("model_usage_breakdown", {}).items())

        return (
            f"### 📊 Cloud Telemetry & Prediction Analytics\n\n"
            f"• **Total Inferences Analyzed:** **{data['total_predictions_analyzed']}**\n"
            f"• **Corridor Average Volume:** **{data['average_volume_veh_hr']:,.1f} veh/hr**\n"
            f"• **Historical Volume Range:** {data['min_volume_veh_hr']} – {data['max_volume_veh_hr']} veh/hr\n"
            f"• **Average Backend Latency:** `{data['average_latency_ms']} ms`\n"
            f"• **Identified Peak Hour:** **{busiest_str}**\n\n"
            f"**Distribution Insights:**\n"
            f"• Congestion Levels: {levels_str}\n"
            f"• Model Utilization: {models_str}\n\n"
            f"*(Aggregated live from Google Cloud Firestore & local telemetry mirror.)*"
        )

    async def ask(
        self,
        message: str,
        history: Optional[List[Dict[str, str]]] = None,
    ) -> Dict[str, Any]:
        """
        Process user inquiry through the compiled LangGraph stateful workflow:
        Intent Router -> (Prediction Tool -> SHAP Analysis) | Comparison | Analytics -> Response.
        """
        clean_input = message.strip()
        if not clean_input:
            return {
                "status": "error",
                "response": "Please provide a valid question or traffic inquiry.",
                "model_used": self.llm.model_name,
                "tool_executed": None,
                "is_live_gemini": is_llm_configured(),
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "latency_ms": 0.0,
            }

        from ai.workflows.graph import run_traffic_workflow
        return await run_traffic_workflow(clean_input, history=history)


_assistant_instance: Optional[TrafficAssistant] = None


def get_traffic_assistant() -> TrafficAssistant:
    """Singleton accessor for TrafficAssistant."""
    global _assistant_instance
    if _assistant_instance is None:
        _assistant_instance = TrafficAssistant()
    return _assistant_instance

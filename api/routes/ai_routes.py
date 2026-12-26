"""
GeoMind AI — FastAPI Routes for AI Traffic Assistant, SHAP Explainability, Simulator & Reports.
"""

import asyncio
from typing import Optional

from fastapi import APIRouter, HTTPException, Request, status

from ai.assistant import get_traffic_assistant
from ai.llm import DEFAULT_MODEL, is_llm_configured
from ai.reporter import generate_ai_traffic_report
from ai.simulator import simulate_scenario_comparison
from ai.tools import execute_shap_explanation
from api.core.security import limiter
from api.schemas import (
    AIStatusResponse,
    ChatRequest,
    ChatResponse,
    ExplainRequest,
    ExplainResponse,
    ScenarioComparisonRequest,
)
from src.logger import logger

router = APIRouter(prefix="/ai", tags=["AI Assistant"])


@router.post("/chat", response_model=ChatResponse)
@limiter.limit("30/minute")
async def chat_with_assistant(request: Request, body: ChatRequest):
    """Interact with the GeoMind AI Traffic Assistant using natural language."""
    assistant = get_traffic_assistant()
    history_dicts = [m.model_dump() for m in body.history] if body.history else None

    try:
        result = await assistant.ask(message=body.message, history=history_dicts)
        return ChatResponse(
            status=result["status"],
            response=result["response"],
            model_used=result["model_used"],
            intent=result.get("intent"),
            tool_executed=result.get("tool_executed"),
            tool_data=result.get("tool_data"),
            is_live_gemini=result["is_live_gemini"],
            timestamp=result["timestamp"],
            latency_ms=result["latency_ms"],
        )
    except Exception as e:
        logger.error(f"Error in /ai/chat: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Error processing AI assistant request.",
        ) from e


@router.post("/explain", response_model=ExplainResponse)
@limiter.limit("40/minute")
async def explain_traffic_prediction(request: Request, body: ExplainRequest):
    """Explain an individual traffic volume forecast using SHAP TreeExplainer."""
    try:
        result = await asyncio.to_thread(
            execute_shap_explanation,
            date_time=body.date_time,
            temp=body.temp,
            weather_main=body.weather_main,
            rain_1h=body.rain_1h,
            snow_1h=body.snow_1h,
            clouds_all=body.clouds_all,
            holiday=body.holiday,
            top_n=body.top_n or 6,
        )
        if result.get("status") != "success":
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail="SHAP feature attribution computation failed.",
            )
        return ExplainResponse(**result)
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error in /ai/explain: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Error generating SHAP explanation.",
        ) from e


@router.post("/scenario")
@limiter.limit("30/minute")
async def run_scenario_simulation(request: Request, body: ScenarioComparisonRequest):
    """Simulate and contrast two traffic scenarios (Scenario A vs Scenario B)."""
    try:
        result = await asyncio.to_thread(
            simulate_scenario_comparison,
            scenario_a=body.scenario_a.model_dump(),
            scenario_b=body.scenario_b.model_dump(),
        )
        if result.get("status") != "success":
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail="Scenario simulation could not be completed.",
            )
        return result
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error in /ai/scenario: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Error executing scenario simulation.",
        ) from e


@router.get("/report")
@limiter.limit("20/minute")
async def get_traffic_intelligence_report(request: Request, limit: Optional[int] = 200):
    """Generate an executive traffic intelligence summary report from telemetry logs."""
    safe_limit = max(1, min(limit or 200, 500))
    try:
        return await asyncio.to_thread(generate_ai_traffic_report, limit=safe_limit)
    except Exception as e:
        logger.error(f"Error in /ai/report: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Error generating traffic intelligence report.",
        ) from e


@router.get("/status", response_model=AIStatusResponse)
async def get_ai_status():
    """Report the operational status of the AI Traffic Assistant service."""
    configured = is_llm_configured()
    return AIStatusResponse(
        status="operational" if configured else "running_in_offline_guided_mode",
        gemini_configured=configured,
        active_model=DEFAULT_MODEL,
        supported_capabilities=[
            "conversational_traffic_guidance",
            "langgraph_workflow_orchestration",
            "what_if_scenario_simulation",
            "ai_traffic_intelligence_reports",
            "ml_function_calling_prediction",
            "multi_model_comparison",
            "shap_explainability",
            "telemetry_analytics_reporting",
            "model_benchmark_explanation",
            "meteorological_impact_analysis",
        ],
        phase="Phase 6: Production AI Platform",
    )

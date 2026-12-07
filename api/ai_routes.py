"""
GeoMind AI — FastAPI Routes for AI Traffic Assistant.

Provides conversational endpoints powered by Google Gemini and LangChain.
"""

from typing import List, Optional, Literal
from fastapi import APIRouter, Request, HTTPException, status
from pydantic import BaseModel, Field

from src.logger import logger
from ai.assistant.traffic_assistant import get_traffic_assistant
from ai.llm.llm_provider import is_llm_configured, DEFAULT_MODEL
from ai.tools.explanation_tool import execute_shap_explanation
from ai.simulator.scenario_simulator import simulate_scenario_comparison, ScenarioDefinition
from ai.reports.traffic_reporter import generate_ai_traffic_report

router = APIRouter(prefix="/ai", tags=["AI Assistant"])


class ChatMessage(BaseModel):
    role: Literal["user", "assistant", "system"] = Field(..., description="Role of the sender")
    content: str = Field(..., min_length=1, max_length=2000, description="Message content")


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=1000, description="User question or query", examples=["Why is traffic high during morning rush hours?"])
    history: Optional[List[ChatMessage]] = Field(default=None, description="Previous conversation turns for context")

    model_config = {
        "json_schema_extra": {
            "example": {
                "message": "Why is traffic high during morning rush hours?",
                "history": [
                    {"role": "user", "content": "What models are used in GeoMind?"},
                    {"role": "assistant", "content": "GeoMind uses XGBoost as the primary model with R²=0.9570."}
                ]
            }
        }
    }


class ChatResponse(BaseModel):
    status: str = "success"
    response: str
    model_used: str
    intent: Optional[str] = None
    tool_executed: Optional[str] = None
    tool_data: Optional[dict] = None
    is_live_gemini: bool
    timestamp: str
    latency_ms: float


class AIStatusResponse(BaseModel):
    status: str
    service: str = "GeoMind AI Traffic Assistant"
    gemini_configured: bool
    active_model: str
    supported_capabilities: List[str]
    phase: str = "Phase 6: Production AI Platform"


class FeatureImpactItem(BaseModel):
    feature: str
    shap_value: float
    impact_veh_hr: str
    direction: str
    abs_magnitude: float
    description: str


class ExplainRequest(BaseModel):
    date_time: Optional[str] = Field(default="2026-10-01T08:00:00", description="ISO 8601 timestamp")
    temp: Optional[float] = Field(default=288.15, description="Temperature in Kelvin or Celsius")
    weather_main: Optional[str] = Field(default="Clear", description="Weather condition")
    rain_1h: Optional[float] = Field(default=0.0, description="Rainfall mm/hr")
    snow_1h: Optional[float] = Field(default=0.0, description="Snowfall mm/hr")
    clouds_all: Optional[float] = Field(default=20.0, description="Cloud cover %")
    holiday: Optional[str] = Field(default="None", description="Holiday name or None")
    top_n: Optional[int] = Field(default=6, ge=1, le=20, description="Number of top features to return")


class ExplainResponse(BaseModel):
    status: str = "success"
    model: str = "xgboost"
    predicted_volume: float
    base_value: float
    net_delta_veh_hr: float
    traffic_level: str
    top_positive_features: List[FeatureImpactItem]
    top_negative_features: List[FeatureImpactItem]
    feature_contributions: List[FeatureImpactItem]
    natural_language_explanation: str


@router.post("/chat", response_model=ChatResponse)
async def chat_with_assistant(request: Request, body: ChatRequest):
    """
    Interact with the GeoMind AI Traffic Assistant using natural language.
    Understands traffic patterns, model benchmarks, and meteorology dynamics.
    """
    assistant = get_traffic_assistant()

    # Convert Pydantic history objects to plain dicts
    history_dicts = None
    if body.history:
        history_dicts = [m.model_dump() for m in body.history]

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
            detail="Error processing AI assistant request",
        )


@router.post("/explain", response_model=ExplainResponse)
async def explain_traffic_prediction(request: Request, body: ExplainRequest):
    """
    Explain an individual traffic volume forecast using SHAP TreeExplainer.
    Returns additive positive and negative feature attributions relative to base expected volume.
    """
    try:
        result = execute_shap_explanation(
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
                detail=result.get("error", "SHAP calculation error"),
            )
        return ExplainResponse(**result)
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error in /ai/explain: {e}")
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=str(e))


class ScenarioComparisonRequest(BaseModel):
    scenario_a: ScenarioDefinition = Field(..., description="Baseline scenario")
    scenario_b: ScenarioDefinition = Field(..., description="Counterfactual comparison scenario")


@router.post("/scenario")
async def run_scenario_simulation(request: Request, body: ScenarioComparisonRequest):
    """
    Simulate and contrast two traffic scenarios (Scenario A vs Scenario B).
    Computes volume delta, capacity shift, and generates comparative AI reasoning.
    """
    try:
        result = simulate_scenario_comparison(
            scenario_a=body.scenario_a.model_dump(),
            scenario_b=body.scenario_b.model_dump(),
        )
        if result.get("status") != "success":
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=result.get("error", "Simulation error"),
            )
        return result
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error in /ai/scenario: {e}")
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=str(e))


@router.get("/report")
async def get_traffic_intelligence_report(limit: Optional[int] = 200):
    """
    Generate an executive traffic intelligence summary report from telemetry logs.
    """
    try:
        return generate_ai_traffic_report(limit=limit or 200)
    except Exception as e:
        logger.error(f"Error in /ai/report: {e}")
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=str(e))


@router.get("/status", response_model=AIStatusResponse)
async def get_ai_status():
    """
    Check the operational status of the AI Traffic Assistant service.
    """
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

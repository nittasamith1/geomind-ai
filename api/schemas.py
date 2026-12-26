"""
Pydantic request and response schemas for GeoMind Traffic Forecasting & AI API.
"""

from datetime import datetime
from typing import Any, List, Literal, Optional

from pydantic import BaseModel, Field, field_validator

VALID_WEATHER = {
    "Clear", "Clouds", "Rain", "Snow", "Mist",
    "Fog", "Drizzle", "Thunderstorm", "Haze", "Smoke", "Squall",
}


class TrafficObservation(BaseModel):
    """One hour's contextual observation — no current traffic count needed."""

    date_time: str = Field(..., description="ISO 8601 timestamp", examples=["2026-10-01T08:00:00"])
    temp: float = Field(..., ge=200.0, le=330.0, description="Temperature in Kelvin")
    rain_1h: float = Field(default=0.0, ge=0.0, le=500.0, description="Rainfall mm/hr")
    snow_1h: float = Field(default=0.0, ge=0.0, le=100.0, description="Snowfall mm/hr")
    clouds_all: float = Field(default=0.0, ge=0.0, le=100.0, description="Cloud cover %")
    weather_main: str = Field(default="Clear", description="Primary weather category")
    road_condition: Optional[str] = Field(default="Dry / Normal")
    holiday: str = Field(default="None", description="US federal holiday or 'None'")

    @field_validator("date_time")
    @classmethod
    def validate_datetime(cls, v: str) -> str:
        if "T" in v and len(v) == 16:
            v = v + ":00"
        try:
            datetime.fromisoformat(v)
        except ValueError as err:
            raise ValueError(f"date_time must be ISO 8601 like '2026-10-01T08:00:00', got: {v!r}") from err
        return v

    model_config = {
        "json_schema_extra": {
            "example": {
                "date_time": "2026-10-01T08:00:00",
                "temp": 288.15,
                "rain_1h": 0.0,
                "snow_1h": 0.0,
                "clouds_all": 20.0,
                "weather_main": "Clear",
                "road_condition": "Dry / Normal",
                "holiday": "None",
            }
        }
    }


class PredictRequest(BaseModel):
    observation: TrafficObservation
    model_type: Literal["xgboost", "random_forest", "ridge_regression"] = Field(
        default="xgboost",
        description="ML model to use for prediction.",
    )


class PredictResponse(BaseModel):
    status: str = "success"
    model_used: str
    input_datetime: str
    predicted_traffic_volume: float
    traffic_level: str
    congestion_pct: int
    summary: str
    unit: str = "vehicles/hr"
    inference_ms: float


class CompareItem(BaseModel):
    model: str
    predicted_traffic_volume: float
    traffic_level: str
    congestion_pct: int


class CompareResponse(BaseModel):
    status: str = "success"
    input_datetime: str
    weather: str
    results: List[CompareItem]


class HealthResponse(BaseModel):
    status: str
    service: str = "GeoMind"
    environment: str
    models_loaded: dict
    api_version: str
    uptime_seconds: float
    memory_mb: Optional[float] = None
    dependencies: Optional[dict] = None


class ErrorResponse(BaseModel):
    status: str = "error"
    message: str
    detail: Optional[Any] = None


class ChatMessage(BaseModel):
    role: Literal["user", "assistant", "system"] = Field(..., description="Role of the sender")
    content: str = Field(..., min_length=1, max_length=2000, description="Message content")


class ChatRequest(BaseModel):
    message: str = Field(
        ...,
        min_length=1,
        max_length=1000,
        description="User question or query",
        examples=["Why is traffic high during morning rush hours?"],
    )
    history: Optional[List[ChatMessage]] = Field(default=None, description="Previous conversation turns for context")

    model_config = {
        "json_schema_extra": {
            "example": {
                "message": "Why is traffic high during morning rush hours?",
                "history": [
                    {"role": "user", "content": "What models are used in GeoMind?"},
                    {"role": "assistant", "content": "GeoMind uses XGBoost as the primary model with R²=0.9570."},
                ],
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
    temp: Optional[float] = Field(default=288.15, ge=-60.0, le=340.0, description="Temperature in Kelvin or Celsius")
    weather_main: Optional[str] = Field(default="Clear", description="Weather condition")
    rain_1h: Optional[float] = Field(default=0.0, ge=0.0, le=500.0, description="Rainfall mm/hr")
    snow_1h: Optional[float] = Field(default=0.0, ge=0.0, le=100.0, description="Snowfall mm/hr")
    clouds_all: Optional[float] = Field(default=20.0, ge=0.0, le=100.0, description="Cloud cover %")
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


class ScenarioItemRequest(BaseModel):
    name: str = Field(default="Scenario", max_length=120, description="Scenario label")
    date_time: str = Field(default="2026-10-01T08:00:00", description="Target timestamp in ISO 8601")
    temp: float = Field(default=288.15, ge=-60.0, le=340.0, description="Temperature in Kelvin or Celsius")
    weather_main: str = Field(default="Clear", description="Weather condition")
    rain_1h: float = Field(default=0.0, ge=0.0, le=500.0, description="Rainfall in mm/hr")
    snow_1h: float = Field(default=0.0, ge=0.0, le=100.0, description="Snowfall in mm/hr")
    clouds_all: float = Field(default=20.0, ge=0.0, le=100.0, description="Cloud cover percentage")
    holiday: str = Field(default="None", max_length=80, description="Holiday name or None")
    model_type: Literal["xgboost", "random_forest", "ridge_regression"] = Field(
        default="xgboost",
        description="Model estimator",
    )


class ScenarioComparisonRequest(BaseModel):
    scenario_a: ScenarioItemRequest = Field(..., description="Baseline scenario")
    scenario_b: ScenarioItemRequest = Field(..., description="Counterfactual comparison scenario")

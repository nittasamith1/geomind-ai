"""
GeoMind AI — LangGraph Workflow State Definition.

Defines the shared typed state across all nodes in the traffic intelligence pipeline:
Intent Router -> (Prediction Tool -> SHAP Analysis) | Comparison | Analytics -> Response Node.
"""

from typing import TypedDict, Optional, List, Dict, Any


class TrafficWorkflowState(TypedDict, total=False):
    """
    State container passed through the LangGraph workflow.
    """
    # Inputs
    user_query: str
    history: Optional[List[Dict[str, str]]]

    # Routing
    intent: Optional[str]
    params: Optional[Dict[str, Any]]

    # Tool Execution Results
    prediction_data: Optional[Dict[str, Any]]
    shap_data: Optional[Dict[str, Any]]
    comparison_data: Optional[Dict[str, Any]]
    analytics_data: Optional[Dict[str, Any]]
    tool_executed: Optional[str]

    # Synthesized Output
    final_response: Optional[str]
    model_used: Optional[str]
    used_live_gemini: Optional[bool]
    latency_ms: Optional[float]
    status: str

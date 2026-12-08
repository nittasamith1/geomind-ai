"""
GeoMind AI — Traffic Assistant Service Entrypoint.
"""

from datetime import datetime, timezone
from typing import List, Dict, Any, Optional

from src.logger import logger
from ai.llm import get_llm, is_llm_configured
from ai.workflow import run_traffic_workflow


class TrafficAssistant:
    """Service coordinating conversational queries via the compiled LangGraph workflow."""

    def __init__(self, model_name: Optional[str] = None):
        self.llm = get_llm(model_name=model_name)
        logger.info(f"TrafficAssistant initialized with model={self.llm.model_name}")

    async def ask(
        self,
        message: str,
        history: Optional[List[Dict[str, str]]] = None,
    ) -> Dict[str, Any]:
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
        return await run_traffic_workflow(clean_input, history=history)


_assistant_instance: Optional[TrafficAssistant] = None


def get_traffic_assistant() -> TrafficAssistant:
    global _assistant_instance
    if _assistant_instance is None:
        _assistant_instance = TrafficAssistant()
    return _assistant_instance

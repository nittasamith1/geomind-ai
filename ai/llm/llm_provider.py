"""
GeoMind AI — LLM Provider & LangChain Integration.

Manages connection to Google Gemini API using the official google-genai SDK,
wrapped into a LangChain-compatible BaseChatModel for seamless prompt pipelining.
Includes model fallback and deterministic offline fallback for restricted networks.
"""

import asyncio
import os
from pathlib import Path
from typing import List, Optional, Any, Dict
from dotenv import load_dotenv

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import (
    BaseMessage,
    HumanMessage,
    AIMessage,
    SystemMessage,
)
from langchain_core.outputs import ChatResult, ChatGeneration

from src.logger import logger

# Load .env if present
BASE_DIR = Path(__file__).resolve().parent.parent.parent
load_dotenv(BASE_DIR / ".env")

DEFAULT_MODEL = os.getenv("LLM_MODEL", "gemini-3.5-flash-lite")
FALLBACK_MODELS = [
    "gemini-3.5-flash-lite",
    "gemini-3.5-flash",
    "gemini-flash-lite-latest",
    "gemini-flash-latest",
]


def get_api_key() -> Optional[str]:
    """Retrieve Gemini API key from environment variables."""
    return os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")


def is_llm_configured() -> bool:
    """Check if a Gemini API key is configured."""
    key = get_api_key()
    return bool(key and key.strip() and key not in ("YOUR_GEMINI_API_KEY", "your_gemini_api_key_here"))


class GeminiChatModel(BaseChatModel):
    """
    LangChain-compatible ChatModel wrapping Google Gemini via google.genai.
    Provides automatic model fallback and safe offline fallback if unreachable.
    """
    model_name: str = DEFAULT_MODEL
    temperature: float = 0.2
    max_tokens: int = 1024
    last_call_live: bool = False
    _client: Any = None

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self._init_client()

    def _init_client(self):
        api_key = get_api_key()
        if api_key and is_llm_configured():
            try:
                from google import genai
                self._client = genai.Client(api_key=api_key.strip())
                logger.info(f"Gemini client initialized successfully (model={self.model_name}).")
            except Exception as e:
                logger.warning(f"Could not initialize google.genai Client: {e}. Running in fallback mode.")
                self._client = None
        else:
            self._client = None
            logger.info("No active GEMINI_API_KEY detected. AI Assistant running in guided offline mode.")

    @property
    def _llm_type(self) -> str:
        return "google_gemini"

    def _generate_offline_fallback(self, query: str) -> str:
        """
        Provides intelligent domain responses for standard queries when running offline
        or when Gemini API cannot be reached.
        """
        q = query.lower()
        status_note = (
            "*(Note: Live Gemini endpoint could not be reached from this network; serving deterministic domain intelligence.)*"
            if is_llm_configured()
            else "*(Note: Running in local offline mode. Add `GEMINI_API_KEY` to `.env` to enable live Gemini generative responses.)*"
        )

        if "morning" in q or "rush" in q or "8 am" in q:
            return (
                "**Urban Traffic Intelligence — Morning Rush Dynamics**\n\n"
                "• **Peak Window:** 07:00 – 09:00 AM on weekdays exhibits severe inward commuter compression.\n"
                "• **Observed Volume:** Averages 4,800 to 5,800 veh/hr on this corridor, compared to < 1,000 veh/hr at 02:00 AM.\n"
                "• **Capacity Stress:** Demand reaches 70%–85% of physical highway design capacity.\n"
                "• **Meteorological Amplifiers:** Rain or snow during morning hours increases braking headway, reducing roadway capacity by 15%–20%.\n\n"
                f"{status_note}"
            )
        elif "best model" in q or "xgboost" in q or "random forest" in q or "accuracy" in q or "performance" in q:
            return (
                "**GeoMind Model Performance Benchmark**\n\n"
                "• **Top Performer: XGBoost Regressor**\n"
                "  - **R² Score:** 0.9570 (explains 95.7% of traffic variance purely from temporal & weather signals)\n"
                "  - **MAE:** 243.22 vehicles/hour\n"
                "  - **Inference Latency:** ~1.5 milliseconds\n"
                "• **Random Forest:** Strong non-linear capture (Test R²=0.9557, MAE=251.86 veh/hr), higher memory footprint.\n"
                "• **Ridge Regression:** Fast linear baseline (Test R²=0.7450, MAE=791.73 veh/hr), proving temporal-weather dynamics are non-linear."
            )
        elif "rain" in q or "weather" in q or "snow" in q:
            return (
                "**Meteorological Impact Analysis**\n\n"
                "• **Precipitation Effect:** Active rain reduces free-flow speeds and increases vehicle spacing.\n"
                "• **Volume vs Speed:** Traffic volume demand remains high during commute hours, but bottleneck throughput drops, resulting in longer congestion queues.\n"
                "• **Snow Hazards:** Road conditions shifting from 'Dry / Normal' to 'Snow / Ice Covered' trigger safe speed reductions and elevated congestion indices."
            )
        else:
            return (
                "**GeoMind AI Traffic Assistant**\n\n"
                f"I received your query: *\"{query}\"*\n\n"
                "GeoMind forecasts urban traffic using our trained **XGBoost engine** ($R^2=0.9570$, MAE=243.22 veh/hr) "
                "from temporal signals (hour, day, holiday) and weather data (temperature, rain, clouds).\n\n"
                "You can ask me:\n"
                "1. *Why is traffic high during morning rush hours?*\n"
                "2. *Which ML model performs best in GeoMind?*\n"
                "3. *How does rainfall impact highway capacity?*\n\n"
                f"{status_note}"
            )

    def _call_gemini_raw(
        self,
        contents_text: str,
        system_instruction_text: Optional[str] = None,
        max_tokens: Optional[int] = None,
    ) -> Optional[str]:
        """Execute a live Gemini generation request with automatic fallback across supported models."""
        if self._client is None:
            self._init_client()
        if self._client is None:
            return None

        from google.genai import types

        afc_config = (
            types.AutomaticFunctionCallingConfig(disable=True)
            if hasattr(types, "AutomaticFunctionCallingConfig")
            else None
        )
        config_kwargs: Dict[str, Any] = {
            "system_instruction": system_instruction_text if system_instruction_text else None,
            "temperature": self.temperature,
            "max_output_tokens": max_tokens or self.max_tokens,
        }
        if afc_config is not None:
            config_kwargs["automatic_function_calling"] = afc_config

        config = types.GenerateContentConfig(**config_kwargs)

        candidates = [self.model_name] + [m for m in FALLBACK_MODELS if m != self.model_name]
        for candidate_model in candidates:
            try:
                response = self._client.models.generate_content(
                    model=candidate_model,
                    contents=contents_text,
                    config=config,
                )
                text = (response.text or "").strip()
                if text:
                    if candidate_model != self.model_name:
                        logger.info(f"Switched active Gemini model from {self.model_name} to {candidate_model}.")
                        self.model_name = candidate_model
                    self.last_call_live = True
                    return text
            except Exception as e:
                err_str = str(e)
                # Try next model if 404/NOT_FOUND, otherwise log and abort fallback loop on network/auth block
                if "404" in err_str or "NOT_FOUND" in err_str:
                    logger.warning(f"Gemini model '{candidate_model}' unavailable (404). Trying fallback model...")
                    continue
                logger.error(f"Gemini API call failed on {candidate_model}: {e}")
                break

        self.last_call_live = False
        return None

    def _generate(
        self,
        messages: List[BaseMessage],
        stop: Optional[List[str]] = None,
        run_manager: Optional[Any] = None,
        **kwargs: Any,
    ) -> ChatResult:
        """
        Execute generation against Gemini API or fallback safely if offline/unconfigured.
        """
        system_instructions = []
        user_parts = []
        last_user_query = ""

        for m in messages:
            if isinstance(m, SystemMessage):
                system_instructions.append(m.content)
            elif isinstance(m, HumanMessage):
                user_parts.append(m.content)
                last_user_query = m.content
            elif isinstance(m, AIMessage):
                user_parts.append(f"Assistant: {m.content}")

        system_instruction_text = "\n\n".join(system_instructions)
        contents_text = "\n\n".join(user_parts) if user_parts else last_user_query

        live_text = self._call_gemini_raw(
            contents_text=contents_text,
            system_instruction_text=system_instruction_text or None,
        )
        if live_text:
            return ChatResult(generations=[ChatGeneration(message=AIMessage(content=live_text))])

        fallback_text = self._generate_offline_fallback(last_user_query)
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content=fallback_text))])


_llm_instance: Optional[GeminiChatModel] = None


def get_llm(model_name: Optional[str] = None) -> GeminiChatModel:
    """Singleton getter for GeminiChatModel."""
    global _llm_instance
    if _llm_instance is None or (model_name and _llm_instance.model_name != model_name):
        _llm_instance = GeminiChatModel(model_name=model_name or DEFAULT_MODEL)
    elif _llm_instance._client is None and is_llm_configured():
        _llm_instance._init_client()
    return _llm_instance


def synthesize_with_gemini(
    prompt_text: str,
    system_prompt: Optional[str] = None,
    max_tokens: int = 350,
) -> Optional[str]:
    """
    Generate grounded natural-language commentary using live Gemini.
    Returns None if offline or unconfigured so callers can cleanly keep deterministic outputs.
    """
    if not is_llm_configured():
        return None
    llm = get_llm()
    return llm._call_gemini_raw(
        contents_text=prompt_text,
        system_instruction_text=system_prompt,
        max_tokens=max_tokens,
    )


async def asynthesize_with_gemini(
    prompt_text: str,
    system_prompt: Optional[str] = None,
    max_tokens: int = 350,
) -> Optional[str]:
    """Async wrapper for grounded Gemini commentary synthesis."""
    return await asyncio.to_thread(
        synthesize_with_gemini,
        prompt_text,
        system_prompt,
        max_tokens,
    )

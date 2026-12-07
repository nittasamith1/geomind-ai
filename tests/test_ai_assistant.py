"""
Tests for GeoMind AI Traffic Assistant (Phase 1).

Validates:
1. LangChain prompt template generation and conversation history formatting.
2. GeminiChatModel initialization and guided offline/fallback generation.
3. TrafficAssistant service response generation and latency telemetry.
4. FastAPI endpoints: GET /ai/status and POST /ai/chat.
5. Error handling and input bounds validation.
"""

import sys
from pathlib import Path
import pytest
from fastapi.testclient import TestClient

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from api.main import app
from ai.llm.prompts import (
    SYSTEM_PROMPT,
    get_chat_prompt_template,
    format_conversation_history,
)
from ai.llm.llm_provider import GeminiChatModel, get_llm, is_llm_configured
from ai.assistant.traffic_assistant import TrafficAssistant, get_traffic_assistant

client = TestClient(app)


def test_prompt_template_and_history():
    """Verify LangChain prompt template structures and message history formatting."""
    template = get_chat_prompt_template()
    assert template is not None

    raw_history = [
        {"role": "user", "content": "What is the peak rush hour?"},
        {"role": "assistant", "content": "Morning peak is 7-9 AM."},
    ]
    messages = format_conversation_history(raw_history)
    assert len(messages) == 2
    assert messages[0].content == "What is the peak rush hour?"
    assert messages[1].content == "Morning peak is 7-9 AM."

    # Test empty or malformed history
    assert format_conversation_history(None) == []
    assert format_conversation_history([]) == []


def test_llm_provider_initialization():
    """Verify GeminiChatModel can be instantiated and generates structured ChatResult."""
    llm = get_llm()
    assert isinstance(llm, GeminiChatModel)
    assert llm._llm_type == "google_gemini"

    # Test generation with fallback
    result = llm._generate_offline_fallback("Why is morning rush high?")
    assert "Morning Rush" in result or "Peak Window" in result

    # Test LangChain BaseChatModel invoke / ainvoke signature compatibility (including run_manager)
    prompt = get_chat_prompt_template()
    chain = prompt | llm
    sync_out = chain.invoke({"input": "Which model performs best?", "history": []})
    assert hasattr(sync_out, "content") and len(sync_out.content) > 0


@pytest.mark.asyncio
async def test_traffic_assistant_ask():
    """Verify TrafficAssistant processes questions and returns structured dictionary."""
    assistant = get_traffic_assistant()
    res = await assistant.ask(
        message="Which machine learning model performs best?",
        history=[{"role": "user", "content": "Hello"}],
    )
    assert res["status"] == "success"
    assert "response" in res and len(res["response"]) > 0
    assert "latency_ms" in res and res["latency_ms"] >= 0
    assert "model_used" in res

    # Empty prompt check
    empty_res = await assistant.ask(message="   ")
    assert empty_res["status"] == "error"


def test_fastapi_ai_status():
    """Verify GET /ai/status returns proper service metadata."""
    response = client.get("/ai/status")
    assert response.status_code == 200
    data = response.json()
    assert "service" in data
    assert "active_model" in data
    assert "gemini_configured" in data
    assert isinstance(data["supported_capabilities"], list)


def test_fastapi_ai_chat_endpoint():
    """Verify POST /ai/chat handles conversational interaction."""
    payload = {
        "message": "Why is traffic volume high during morning rush hours?",
        "history": [
            {"role": "user", "content": "Hello GeoMind"},
            {"role": "assistant", "content": "Hello! How can I assist you with traffic intelligence today?"}
        ]
    }
    response = client.post("/ai/chat", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "success"
    assert "response" in data and len(data["response"]) > 0
    assert "model_used" in data
    assert "latency_ms" in data


def test_fastapi_ai_chat_validation_error():
    """Verify POST /ai/chat rejects empty or invalid message payloads."""
    # Empty message
    response = client.post("/ai/chat", json={"message": ""})
    assert response.status_code == 422  # Pydantic validation error

    # Missing message
    response = client.post("/ai/chat", json={})
    assert response.status_code == 422

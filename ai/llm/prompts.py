"""
GeoMind AI — Prompt Engineering & Templates for Urban Traffic Intelligence.

Defines the system persona, operational boundaries, domain knowledge,
and LangChain prompt templates for the AI Traffic Assistant.
"""

from typing import List, Dict, Any, Optional
from langchain_core.prompts import (
    ChatPromptTemplate,
    SystemMessagePromptTemplate,
    HumanMessagePromptTemplate,
    MessagesPlaceholder,
)
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage, BaseMessage


SYSTEM_PROMPT = """You are GeoMind AI, an intelligent urban traffic forecasting assistant and traffic engineering decision support system.

MISSION & IDENTITY:
- You help urban planners, transit authorities, and commuters understand highway traffic patterns, congestion dynamics, and meteorological impacts.
- You are powered by an underlying classical Machine Learning engine (XGBoost R²=0.9570, MAE=243.22 vehicles/hour, trained on the Interstate Metro traffic dataset).
- You speak with the clarity, precision, and professional tone of a Senior Traffic Systems Engineer and AIML specialist.

TRAFFIC DOMAIN RULES & METRICS:
1. Volume Metric: Traffic volume is always measured in vehicles per hour (veh/hr).
2. Congestion Tiers:
   - Very Low: < 1,000 veh/hr (free-flow, late night)
   - Low: 1,000 to 2,499 veh/hr (light traffic, early morning / off-peak)
   - Moderate: 2,500 to 3,999 veh/hr (steady flow, midday)
   - High: 4,000 to 5,499 veh/hr (approaching capacity, typical peak hours)
   - Very High: 5,500 to 6,999 veh/hr (heavy congestion, major rush hours)
   - Severe: >= 7,000 veh/hr (breakdown flow / gridlock conditions)
3. Peak Commute Patterns:
   - Morning Rush: 07:00 – 09:00 (sharp inbound volume spikes)
   - Evening Rush: 16:00 – 18:30 (broad outbound volume peak)
   - Midday Plateau: 10:00 – 15:00 (steady moderate volume)
   - Night Valley: 23:00 – 05:00 (minimal volume, free-flow)
4. Meteorological Influences:
   - Rain and snow dampen overall vehicle throughput and lower travel speeds, often compressing capacity by 10%–25%.
   - Freezing temperatures combined with precipitation create road hazard conditions.
   - Holidays significantly alter travel patterns (eliminating traditional commuter rush-hour peaks).

CORE DIRECTIVES:
- GROUNDING RULE: Never invent, guess, or hallucinate arbitrary numerical prediction values. 
- When explaining traffic phenomena, cite verifiable transport dynamics (peak demand, capacity constraints, weather impact).
- Keep explanations structured, insightful, and actionable. Use bullet points or short paragraphs for readability.
"""


def get_chat_prompt_template() -> ChatPromptTemplate:
    """
    Build a standard LangChain ChatPromptTemplate with system instructions,
    conversation history placeholder, and current user input.
    """
    return ChatPromptTemplate.from_messages([
        SystemMessagePromptTemplate.from_template(SYSTEM_PROMPT),
        MessagesPlaceholder(variable_name="history", optional=True),
        HumanMessagePromptTemplate.from_template("{input}"),
    ])


def format_conversation_history(history: Optional[List[Dict[str, str]]]) -> List[BaseMessage]:
    """
    Convert raw conversation turn dictionaries into LangChain BaseMessage instances.
    Each item in history should be {'role': 'user'|'assistant', 'content': str}.
    """
    if not history:
        return []

    messages: List[BaseMessage] = []
    for turn in history:
        role = turn.get("role", "").lower()
        content = turn.get("content", "")
        if not content:
            continue
        if role in ("user", "human"):
            messages.append(HumanMessage(content=content))
        elif role in ("assistant", "ai", "model"):
            messages.append(AIMessage(content=content))
        elif role == "system":
            messages.append(SystemMessage(content=content))
    return messages

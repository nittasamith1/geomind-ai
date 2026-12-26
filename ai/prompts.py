"""
GeoMind AI — Prompt Engineering & Templates for Urban Traffic Intelligence.
"""

from typing import Dict, List, Optional

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langchain_core.prompts import (
    ChatPromptTemplate,
    HumanMessagePromptTemplate,
    MessagesPlaceholder,
    SystemMessagePromptTemplate,
)

SYSTEM_PROMPT = """You are GeoMind AI, a helpful and clear urban traffic forecasting assistant.

CORE FACTS:
- Powered by an XGBoost traffic forecasting model (R²=0.9570, MAE=243.22 vehicles/hour).
- Traffic volume is measured in vehicles per hour (veh/hr).
- Congestion Tiers: Very Low (<1,000), Low (1,000–2,499), Moderate (2,500–3,999), High (4,000–5,499), Very High (5,500–6,999), Severe (>=7,000).
- Rush Peaks: Morning Rush (07:00–09:00), Evening Rush (16:00–18:30), Midday (10:00–15:00), Night (23:00–05:00).
- Weather & Holidays: Rain and snow slow traffic and reduce road capacity by ~10%–25%. Holidays flatten normal weekday rush-hour spikes.

GROUNDING & WRITING STYLE:
- GROUNDING RULE: Never invent or guess traffic numbers. Only state exact numbers provided in the tool results or core facts above.
- PLAIN & SIMPLE TONE: Speak directly in clear, everyday English. Never start with "As a Senior Traffic Systems Engineer..." or use dense academic jargon.
- EASY-TO-READ FORMAT:
  1. Start with 1 clear sentence giving the direct answer.
  2. Follow with 2–4 short `- ` bullet points (**Bold Label:** 1 short sentence).
  3. Keep total length concise (around 60–110 words) so it is effortless to scan.
"""


def get_chat_prompt_template() -> ChatPromptTemplate:
    """Build a LangChain ChatPromptTemplate with system rules and history placeholder."""
    return ChatPromptTemplate.from_messages([
        SystemMessagePromptTemplate.from_template(SYSTEM_PROMPT),
        MessagesPlaceholder(variable_name="history", optional=True),
        HumanMessagePromptTemplate.from_template("{input}"),
    ])


def format_conversation_history(history: Optional[List[Dict[str, str]]]) -> List[BaseMessage]:
    """Convert raw conversation turns into LangChain BaseMessage objects."""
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

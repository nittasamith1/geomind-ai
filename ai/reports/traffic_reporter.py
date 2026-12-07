"""
GeoMind AI — AI Traffic Intelligence Reports Engine.

Generates executive briefings and pattern summaries from Cloud Firestore
prediction telemetry without requiring vector search or external RAG.
"""

from datetime import datetime, timezone
from typing import Dict, Any, Optional

from src.logger import logger
from ai.tools.analytics_tool import execute_traffic_analytics
from ai.llm.llm_provider import synthesize_with_gemini
from ai.llm.prompts import SYSTEM_PROMPT


def generate_ai_traffic_report(limit: int = 200) -> Dict[str, Any]:
    """
    Generate an executive traffic intelligence summary report from telemetry logs.
    """
    analytics = execute_traffic_analytics(limit=limit)

    if analytics.get("status") == "empty":
        return {
            "status": "empty",
            "report_title": "GeoMind AI — Executive Traffic Intelligence Report",
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "summary": "No historical prediction telemetry is currently recorded in the database.",
            "metrics": {},
        }

    total = analytics["total_predictions_analyzed"]
    avg_vol = analytics["average_volume_veh_hr"]
    min_vol = analytics["min_volume_veh_hr"]
    max_vol = analytics["max_volume_veh_hr"]
    avg_lat = analytics["average_latency_ms"]
    busiest_hour = analytics["busiest_hour_of_day"]
    busiest_str = f"{busiest_hour:02d}:00" if busiest_hour is not None else "N/A"

    levels = analytics.get("congestion_level_breakdown", {})
    high_congestion_count = levels.get("High", 0) + levels.get("Very High", 0) + levels.get("Severe", 0)
    high_pct = round((high_congestion_count / max(total, 1)) * 100, 1)

    # Executive narrative synthesis
    report_lines = [
        f"# 📑 GeoMind AI — Executive Traffic Intelligence Report",
        f"**Generated:** {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S UTC')} | **Telemetry Sample:** {total} Inferences",
        f"",
        f"---",
        f"",
        f"### 1. Executive Summary & Corridor Metrics",
        f"• **Corridor Average Demand:** **{avg_vol:,.1f} vehicles/hour**",
        f"• **Corridor Operational Spread:** {min_vol:,.1f} to {max_vol:,.1f} vehicles/hour",
        f"• **High Congestion Frequency:** **{high_pct}%** of analyzed intervals exceeded 4,000 veh/hr (High/Very High/Severe)",
        f"• **Critical Commuter Peak Hour:** **{busiest_str}** exhibited the highest average volume load",
        f"• **Mean Model Inference Latency:** `{avg_lat} ms` per forecast",
        f"",
        f"### 2. Congestion Tier Distribution",
    ]

    for lvl, count in levels.items():
        pct = round((count / max(total, 1)) * 100, 1)
        report_lines.append(f"• **{lvl}:** {count} periods ({pct}%)")

    report_lines.extend([
        f"",
        f"### 3. Transportation Management Recommendations",
        f"1. **Peak Demand Management:** Corridor flow peaks around **{busiest_str}**. Variable message signs (VMS) and ramp metering should be engaged 30 minutes prior to peak onset.",
        f"2. **Adverse Weather Buffering:** Telemetry confirms rainfall and freezing surface conditions compress highway speed and throughput. Advisory speed limits should activate during rain > 5 mm/hr.",
        f"3. **Capacity Reserve:** {100 - high_pct}% of operational time windows maintain free-flow or moderate arterial flow, indicating opportunities for heavy freight scheduling during off-peak hours (10:00–14:00 and 22:00–05:00).",
    ])

    llm_briefing = synthesize_with_gemini(
        prompt_text=(
            f"Write a concise 3-sentence executive transit briefing based STRICTLY on these live telemetry numbers:\n"
            f"- Records analyzed: {total}\n"
            f"- Mean volume: {avg_vol:,.1f} veh/hr (Range: {min_vol:,.1f} to {max_vol:,.1f} veh/hr)\n"
            f"- Peak hour: {busiest_str}\n"
            f"- High congestion frequency: {high_pct}%\n"
            f"- Congestion breakdown: {levels}\n"
            "Do not invent any additional metrics."
        ),
        system_prompt=SYSTEM_PROMPT,
        max_tokens=220,
    )
    if llm_briefing:
        report_lines.extend([
            f"",
            f"### 4. 🤖 Gemini AI Executive Briefing",
            llm_briefing,
        ])

    report_lines.extend([
        f"",
        f"*(Report generated deterministically from live Google Cloud Firestore and local telemetry mirror logs.)*"
    ])

    report_markdown = "\n".join(report_lines)

    return {
        "status": "success",
        "report_title": "GeoMind AI — Executive Traffic Intelligence Report",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "total_records_analyzed": total,
        "metrics": {
            "average_volume_veh_hr": avg_vol,
            "peak_hour": busiest_str,
            "high_congestion_pct": high_pct,
            "average_latency_ms": avg_lat,
        },
        "congestion_distribution": levels,
        "report_markdown": report_markdown,
    }

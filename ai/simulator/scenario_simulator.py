"""
GeoMind AI — What-If Traffic Scenario Simulator.

Simulates and contrasts two traffic scenarios (Scenario A vs. Scenario B),
computing volume variance, capacity shifts, congestion transitions, and
generating grounded comparative intelligence.
"""

from typing import Dict, Any, Optional
from pydantic import BaseModel, Field

from src.logger import logger
from ai.tools.prediction_tool import execute_traffic_prediction
from ai.llm.llm_provider import synthesize_with_gemini
from ai.llm.prompts import SYSTEM_PROMPT


class ScenarioDefinition(BaseModel):
    name: str = Field(default="Scenario", description="Scenario label")
    date_time: str = Field(default="2026-10-01T08:00:00", description="Target timestamp in ISO 8601")
    temp: float = Field(default=288.15, description="Temperature in Kelvin or Celsius")
    weather_main: str = Field(default="Clear", description="Weather condition")
    rain_1h: float = Field(default=0.0, description="Rainfall in mm/hr")
    snow_1h: float = Field(default=0.0, description="Snowfall in mm/hr")
    clouds_all: float = Field(default=20.0, description="Cloud cover percentage")
    holiday: str = Field(default="None", description="Holiday name or None")
    model_type: str = Field(default="xgboost", description="Model estimator")


def _generate_comparative_explanation(
    res_a: Dict[str, Any],
    res_b: Dict[str, Any],
    delta_vol: float,
    pct_change: float,
    name_a: str,
    name_b: str,
) -> str:
    """Generate comparative insights between Scenario A and Scenario B."""
    w_a = res_a.get("weather", {})
    w_b = res_b.get("weather", {})

    diff_insights = []

    # Weather & Rain differences
    if w_a.get("weather_main") != w_b.get("weather_main") or w_a.get("rain_1h") != w_b.get("rain_1h"):
        diff_insights.append(
            f"Precipitation & meteorological conditions shifted from **{w_a.get('weather_main')}** ({w_a.get('rain_1h')} mm/hr) "
            f"to **{w_b.get('weather_main')}** ({w_b.get('rain_1h')} mm/hr)."
        )

    # Temperature difference
    t_diff = round(w_b.get("temp_celsius", 15.0) - w_a.get("temp_celsius", 15.0), 1)
    if abs(t_diff) >= 3.0:
        diff_insights.append(f"Temperature shifted by **{'+' if t_diff > 0 else ''}{t_diff}°C**.")

    # Time difference
    if res_a.get("target_datetime") != res_b.get("target_datetime"):
        diff_insights.append(
            f"Observation time changed from `{res_a.get('target_datetime')}` to `{res_b.get('target_datetime')}`."
        )

    diff_summary = " ".join(diff_insights) if diff_insights else "Conditions are nearly identical."

    direction = "surge" if delta_vol > 0 else "reduction"
    base_summary = (
        f"**Comparative Simulation Analysis:**\n\n"
        f"Transitioning from **{name_a}** to **{name_b}** results in a **{direction} of {abs(delta_vol):,.1f} vehicles/hour** "
        f"({'+' if pct_change > 0 else ''}{pct_change}% shift).\n\n"
        f"• **Key Factor Drivers:** {diff_summary}\n"
        f"• **Corridor Impact:** Capacity index moved from {res_a.get('congestion_capacity_pct')}% ({res_a.get('traffic_level')}) "
        f"to {res_b.get('congestion_capacity_pct')}% ({res_b.get('traffic_level')})."
    )

    llm_insight = synthesize_with_gemini(
        prompt_text=(
            f"Analyze this What-If traffic simulation comparison:\n"
            f"- {name_a}: {res_a.get('predicted_volume')} veh/hr ({res_a.get('traffic_level')}, "
            f"{w_a.get('weather_main')}, {w_a.get('temp_celsius')}°C, rain {w_a.get('rain_1h')} mm/hr)\n"
            f"- {name_b}: {res_b.get('predicted_volume')} veh/hr ({res_b.get('traffic_level')}, "
            f"{w_b.get('weather_main')}, {w_b.get('temp_celsius')}°C, rain {w_b.get('rain_1h')} mm/hr)\n"
            f"- Delta: {'+' if delta_vol > 0 else ''}{delta_vol} veh/hr ({'+' if pct_change > 0 else ''}{pct_change}%)\n\n"
            "Provide 2 concise sentences explaining why this shift occurs and 1 traffic management recommendation. "
            "Use ONLY the exact numbers provided above."
        ),
        system_prompt=SYSTEM_PROMPT,
        max_tokens=200,
    )
    if llm_insight:
        return f"{base_summary}\n\n**🤖 Gemini AI Comparative Recommendation:**\n{llm_insight}"
    return base_summary


def simulate_scenario_comparison(
    scenario_a: Dict[str, Any],
    scenario_b: Dict[str, Any],
) -> Dict[str, Any]:
    """
    Execute real ML inference on both scenarios and compute empirical deltas.
    """
    name_a = scenario_a.get("name", "Scenario A (Baseline)")
    name_b = scenario_b.get("name", "Scenario B (Counterfactual)")

    # Execute ML inference for Scenario A
    res_a = execute_traffic_prediction(
        date_time=scenario_a.get("date_time"),
        temp=scenario_a.get("temp"),
        weather_main=scenario_a.get("weather_main"),
        rain_1h=scenario_a.get("rain_1h"),
        snow_1h=scenario_a.get("snow_1h"),
        clouds_all=scenario_a.get("clouds_all"),
        holiday=scenario_a.get("holiday"),
        model_type=scenario_a.get("model_type", "xgboost"),
    )

    # Execute ML inference for Scenario B
    res_b = execute_traffic_prediction(
        date_time=scenario_b.get("date_time"),
        temp=scenario_b.get("temp"),
        weather_main=scenario_b.get("weather_main"),
        rain_1h=scenario_b.get("rain_1h"),
        snow_1h=scenario_b.get("snow_1h"),
        clouds_all=scenario_b.get("clouds_all"),
        holiday=scenario_b.get("holiday"),
        model_type=scenario_b.get("model_type", "xgboost"),
    )

    if res_a.get("status") != "success" or res_b.get("status") != "success":
        return {
            "status": "error",
            "error": "Failed to compute predictions for both scenarios.",
            "scenario_a": res_a,
            "scenario_b": res_b,
        }

    vol_a = res_a["predicted_volume"]
    vol_b = res_b["predicted_volume"]
    delta_vol = round(vol_b - vol_a, 1)
    pct_change = round((delta_vol / max(vol_a, 1.0)) * 100, 1)
    cap_shift = res_b["congestion_capacity_pct"] - res_a["congestion_capacity_pct"]

    explanation = _generate_comparative_explanation(
        res_a, res_b, delta_vol, pct_change, name_a, name_b
    )

    return {
        "status": "success",
        "scenario_a": {
            "name": name_a,
            "datetime": res_a["target_datetime"],
            "predicted_volume": vol_a,
            "traffic_level": res_a["traffic_level"],
            "congestion_capacity_pct": res_a["congestion_capacity_pct"],
            "weather": res_a["weather"],
        },
        "scenario_b": {
            "name": name_b,
            "datetime": res_b["target_datetime"],
            "predicted_volume": vol_b,
            "traffic_level": res_b["traffic_level"],
            "congestion_capacity_pct": res_b["congestion_capacity_pct"],
            "weather": res_b["weather"],
        },
        "comparison_delta": {
            "volume_delta_veh_hr": delta_vol,
            "percent_change": pct_change,
            "capacity_shift_pct": cap_shift,
            "level_transition": f"{res_a['traffic_level']} -> {res_b['traffic_level']}",
            "direction": "increase" if delta_vol > 0 else "decrease" if delta_vol < 0 else "neutral",
        },
        "ai_explanation": explanation,
    }

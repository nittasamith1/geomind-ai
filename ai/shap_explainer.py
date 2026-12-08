"""
GeoMind AI — Explainable AI (SHAP) Module.

Computes exact local feature attributions using shap.TreeExplainer on the
trained XGBoost model (R²=0.9570, MAE=243.22 veh/hr).
"""

from typing import Dict, Any, List, Optional
import numpy as np
import shap

from src.logger import logger
import api.prediction as pred
from src.data_preprocessing import get_feature_columns
from src.feature_engineering import engineer_features
from ai.llm import synthesize_with_gemini
from ai.prompts import SYSTEM_PROMPT


FEATURE_HUMAN_NAMES = {
    "hour": "Hour of Day",
    "sin_hour": "Time Diurnal Cycle",
    "cos_hour": "Time Diurnal Cycle",
    "is_rush_hour": "Commuter Rush Period",
    "rush_bucket": "Rush Hour Window",
    "day_of_week": "Day of Week",
    "sin_dow": "Weekly Commute Cycle",
    "cos_dow": "Weekly Commute Cycle",
    "is_weekend": "Weekend vs Weekday",
    "temp": "Ambient Temperature",
    "rain_1h": "Rainfall Intensity",
    "snow_1h": "Snowfall Intensity",
    "clouds_all": "Cloud Coverage",
    "is_holiday": "Holiday Status",
    "month": "Month of Year",
    "day_of_year": "Day of Year",
    "week_of_year": "Week of Year",
    "quarter": "Quarter",
}


def _humanize_feature_name(raw_name: str) -> str:
    if raw_name in FEATURE_HUMAN_NAMES:
        return FEATURE_HUMAN_NAMES[raw_name]
    if raw_name.startswith("weather_main_"):
        return f"Weather: {raw_name.replace('weather_main_', '')}"
    if raw_name.startswith("holiday_"):
        return f"Holiday: {raw_name.replace('holiday_', '').replace('_', ' ')}"
    return raw_name.replace("_", " ").title()


def _get_feature_explanation(human_name: str, shap_val: float) -> str:
    sign = "increased" if shap_val > 0 else "reduced"
    val_str = f"{abs(shap_val):,.1f} veh/hr"

    if "Hour" in human_name or "Rush" in human_name:
        return (
            f"Commuter traffic concentration {sign} expected volume by {val_str}."
            if shap_val > 0
            else f"Off-peak / nocturnal hour {sign} highway demand by {val_str}."
        )
    if "Weekend" in human_name or "Week" in human_name:
        return (
            f"Weekend leisurely schedule {sign} commercial commute volume by {val_str}."
            if shap_val < 0
            else f"Weekday arterial demand {sign} corridor throughput by {val_str}."
        )
    if "Temperature" in human_name:
        return f"Ambient thermal conditions {sign} volume by {val_str}."
    if "Rain" in human_name or "Snow" in human_name or "Weather" in human_name:
        return f"Meteorological conditions {sign} highway capacity and speed by {val_str}."
    if "Holiday" in human_name:
        return f"Holiday travel pattern adjustment {sign} traffic by {val_str}."
    return f"Feature factor {sign} projected volume by {val_str}."


class GeoMindShapExplainer:
    """Production SHAP Explainer wrapping XGBoost with TreeExplainer."""

    def __init__(self):
        self.explainer: Optional[shap.TreeExplainer] = None
        self._init_explainer()

    def _init_explainer(self):
        if pred._pipeline is None or "xgboost" not in pred._models:
            pred.load_all_models()

        if "xgboost" in pred._models:
            try:
                self.explainer = shap.TreeExplainer(pred._models["xgboost"])
                logger.info("GeoMind SHAP TreeExplainer initialized on XGBoost model.")
            except Exception as e:
                logger.error(f"Failed to initialize TreeExplainer: {e}")
                self.explainer = None

    def explain_prediction(
        self,
        obs_dict: Dict[str, Any],
        top_n: int = 6,
        include_llm_summary: bool = True,
    ) -> Dict[str, Any]:
        """Compute local Shapley attributions for an individual traffic observation."""
        if self.explainer is None:
            self._init_explainer()
        if self.explainer is None:
            return {"status": "error", "error": "SHAP TreeExplainer not available"}

        df = pred._build_single_row_df(obs_dict)
        df_feat = engineer_features(df, is_training=False)
        num_cols, cat_cols = get_feature_columns(df_feat)
        X = pred._pipeline.transform(df_feat[num_cols + cat_cols])

        shap_values_raw = self.explainer.shap_values(X)
        shap_array = shap_values_raw[0] if len(shap_values_raw.shape) > 1 else shap_values_raw

        base_val = self.explainer.expected_value
        base_val = float(base_val[0]) if isinstance(base_val, (np.ndarray, list)) else float(base_val)

        predicted_volume = max(0.0, round(float(pred._models["xgboost"].predict(X)[0]), 1))
        traffic_level = pred._classify_traffic(predicted_volume)

        feature_names = pred._feature_names
        grouped: Dict[str, float] = {}
        for idx, s_val in enumerate(shap_array):
            raw_name = feature_names[idx] if idx < len(feature_names) else f"feature_{idx}"
            human_name = _humanize_feature_name(raw_name)
            grouped[human_name] = grouped.get(human_name, 0.0) + float(s_val)

        consolidated: List[Dict[str, Any]] = []
        for fn, raw_sum in grouped.items():
            val = round(raw_sum, 1)
            consolidated.append({
                "feature": fn,
                "shap_value": val,
                "impact_veh_hr": f"{'+' if val >= 0 else ''}{val:,.1f} veh/hr",
                "direction": "positive" if val >= 0 else "negative",
                "abs_magnitude": abs(val),
                "description": _get_feature_explanation(fn, val),
            })

        consolidated.sort(key=lambda x: x["abs_magnitude"], reverse=True)
        top_features = consolidated[:top_n]
        positives = [f for f in consolidated if f["shap_value"] > 0][:3]
        negatives = [f for f in consolidated if f["shap_value"] < 0][:3]
        net_delta = round(predicted_volume - base_val, 1)

        explanation_lines = [
            f"**Baseline Average:** `{base_val:,.1f} veh/hr` across all historical periods.",
            f"**Predicted Volume:** `{predicted_volume:,.1f} veh/hr` ({traffic_level} congestion, Net Shift: {'+' if net_delta >= 0 else ''}{net_delta:,.1f} veh/hr).",
            "",
            "**Key Volume Amplifiers (Positive Contributions):**",
        ]
        for p in positives:
            explanation_lines.append(f"• **{p['feature']}:** {p['impact_veh_hr']} — {p['description']}")

        if negatives:
            explanation_lines.append("\n**Key Volume Reducers (Negative Contributions):**")
            for n in negatives:
                explanation_lines.append(f"• **{n['feature']}:** {n['impact_veh_hr']} — {n['description']}")

        summary_text = "\n".join(explanation_lines)

        if include_llm_summary:
            llm_insight = synthesize_with_gemini(
                prompt_text=(
                    f"Explain these SHAP feature attributions for an urban traffic forecast in 2 concise sentences "
                    f"grounded strictly in these exact numbers (do not invent values):\n{summary_text}"
                ),
                system_prompt=SYSTEM_PROMPT,
                max_tokens=180,
            )
            if llm_insight:
                summary_text += f"\n\n**🤖 Gemini AI Interpretation:**\n{llm_insight}"

        return {
            "status": "success",
            "model": "xgboost",
            "predicted_volume": predicted_volume,
            "base_value": round(base_val, 1),
            "net_delta_veh_hr": net_delta,
            "traffic_level": traffic_level,
            "top_positive_features": positives,
            "top_negative_features": negatives,
            "feature_contributions": top_features,
            "natural_language_explanation": summary_text,
        }


_shap_instance: Optional[GeoMindShapExplainer] = None


def get_shap_explainer() -> GeoMindShapExplainer:
    global _shap_instance
    if _shap_instance is None:
        _shap_instance = GeoMindShapExplainer()
    return _shap_instance


def explain_prediction(
    obs_dict: Dict[str, Any],
    top_n: int = 6,
    include_llm_summary: bool = True,
) -> Dict[str, Any]:
    return get_shap_explainer().explain_prediction(
        obs_dict,
        top_n=top_n,
        include_llm_summary=include_llm_summary,
    )

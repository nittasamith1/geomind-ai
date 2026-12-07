"""
GeoMind AI — Traffic Telemetry Analytics Tool.

Retrieves and aggregates live telemetry logs from Google Cloud Firestore
(or the local persistent fallback mirror) to provide empirical data on prediction
distributions, model usage, peak hours, and congestion trends.
"""

from collections import Counter, defaultdict
from datetime import datetime
from typing import Dict, Any, List

from src.logger import logger
from api.firestore_client import fetch_prediction_records


def execute_traffic_analytics(limit: int = 200) -> Dict[str, Any]:
    """
    Fetch and aggregate prediction telemetry for AI analytics reports.
    Returns statistical summaries of volume, peak hours, and model distributions.
    """
    try:
        records = fetch_prediction_records(limit=limit)
        n = len(records)

        if n == 0:
            return {
                "status": "empty",
                "message": "No historical prediction telemetry recorded yet.",
                "total_records": 0,
            }

        volumes = [r.get("volume", 0) for r in records if r.get("volume") is not None]
        latencies = [r.get("inference_ms", 0) for r in records if r.get("inference_ms") is not None]

        avg_vol = round(sum(volumes) / max(len(volumes), 1), 1)
        avg_lat = round(sum(latencies) / max(len(latencies), 1), 2)
        max_vol = round(max(volumes), 1) if volumes else 0.0
        min_vol = round(min(volumes), 1) if volumes else 0.0

        model_counts = dict(Counter(r.get("model_name", "unknown") for r in records))
        level_counts = dict(Counter(r.get("level", "unknown") for r in records))

        # Hourly profile aggregation
        hourly_buckets = defaultdict(list)
        for r in records:
            dt_str = r.get("input_datetime", "")
            if dt_str:
                try:
                    hour = datetime.fromisoformat(dt_str).hour
                    hourly_buckets[hour].append(r.get("volume", 0))
                except Exception:
                    pass

        hourly_averages = {
            h: round(sum(v) / len(v), 1)
            for h, v in sorted(hourly_buckets.items())
        }

        # Identify peak hour
        busiest_hour = None
        if hourly_averages:
            busiest_hour = max(hourly_averages.items(), key=lambda x: x[1])[0]

        # Recent 5 predictions summary
        recent_samples = [
            {
                "datetime": r.get("input_datetime", ""),
                "volume": r.get("volume", 0),
                "level": r.get("level", ""),
                "model": r.get("model_name", ""),
            }
            for r in records[:5]
        ]

        return {
            "status": "success",
            "total_predictions_analyzed": n,
            "average_volume_veh_hr": avg_vol,
            "min_volume_veh_hr": min_vol,
            "max_volume_veh_hr": max_vol,
            "average_latency_ms": avg_lat,
            "busiest_hour_of_day": busiest_hour,
            "congestion_level_breakdown": level_counts,
            "model_usage_breakdown": model_counts,
            "hourly_averages": hourly_averages,
            "recent_predictions": recent_samples,
        }
    except Exception as e:
        logger.error(f"Traffic analytics tool error: {e}")
        return {
            "status": "error",
            "error": str(e),
            "total_records": 0,
        }

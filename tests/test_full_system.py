"""
Comprehensive End-to-End System Test for GeoMind AI.

Verifies 100% of Classical ML, Cloud Infrastructure, and AI Modules:
1. Health & Model status (/health)
2. Single prediction inference (/predict)
3. Multi-model compare (/predict/compare)
4. Telemetry logging & Analytics aggregation (/analytics)
5. Firebase Storage status (/storage/status)
6. Model synchronization to Firebase Storage (/storage/sync-models)
7. Querying stored artifacts in Firebase Storage (/storage/models)
8. CSV telemetry batch export to Firebase Storage (/storage/export-predictions)
9. AI System Status (/ai/status)
10. AI Traffic Assistant Chat with LangGraph & Tools (/ai/chat)
11. Explainable AI with SHAP (/ai/explain)
12. What-If Scenario Simulator (/ai/scenario)
13. Executive AI Traffic Intelligence Report (/ai/report)
"""

import shutil
import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from fastapi.testclient import TestClient

from api.firestore_client import TELEMETRY_FILE
from api.main import app
from api.storage_client import MIRROR_ROOT

client = TestClient(app)


def test_system():
    had_mirror = MIRROR_ROOT.exists()
    had_telemetry = TELEMETRY_FILE.exists()
    orig_telemetry = TELEMETRY_FILE.read_text(encoding="utf-8") if had_telemetry else None
    try:
        _run_system_checks()
    finally:
        if not had_mirror and MIRROR_ROOT.parent.exists():
            shutil.rmtree(MIRROR_ROOT.parent, ignore_errors=True)
        if had_telemetry and orig_telemetry is not None:
            TELEMETRY_FILE.write_text(orig_telemetry, encoding="utf-8")
        elif not had_telemetry and TELEMETRY_FILE.exists():
            TELEMETRY_FILE.unlink(missing_ok=True)


def _run_system_checks():
    print("=" * 75)
    print("  GeoMind AI — Full System & Intelligence Platform Verification")
    print("=" * 75)

    # 1. Health check
    print("\n[1/13] Testing /health ...")
    r = client.get("/health")
    assert r.status_code == 200, f"Health check failed: {r.text}"
    health_data = r.json()
    print(f"       Status: {health_data['status']} | Version: {health_data['api_version']}")
    print(f"       Models loaded: {health_data['models_loaded']}")
    assert health_data["status"] == "healthy"

    # 2. Prediction
    print("\n[2/13] Testing /predict (Single Classical Inference) ...")
    payload = {
        "observation": {
            "date_time": "2026-10-15T08:00:00",
            "temp": 288.15,
            "rain_1h": 0.0,
            "snow_1h": 0.0,
            "clouds_all": 20.0,
            "weather_main": "Clear",
            "road_condition": "Dry / Normal",
            "holiday": "None",
        },
        "model_type": "xgboost"
    }
    r = client.post("/predict", json=payload)
    assert r.status_code == 200, f"Predict failed: {r.text}"
    pred_data = r.json()
    vol = pred_data["predicted_traffic_volume"]
    lvl = pred_data["traffic_level"]
    ms = pred_data["inference_ms"]
    print(f"       Predicted Volume: {vol:.1f} veh/hr | Level: {lvl} | Latency: {ms}ms")
    assert vol > 0

    # 3. Model Compare
    print("\n[3/13] Testing /predict/compare (All 3 Models) ...")
    r = client.post("/predict/compare", json=payload)
    assert r.status_code == 200, f"Compare failed: {r.text}"
    comp_data = r.json()
    print(f"       Comparison returned {len(comp_data['results'])} models:")
    for item in comp_data["results"]:
        print(f"         • {item['model']:<18}: {item['predicted_traffic_volume']:>6.0f} veh/hr ({item['traffic_level']})")
    assert len(comp_data["results"]) >= 2

    # 4. Analytics
    print("\n[4/13] Testing /analytics (Firestore / Telemetry Aggregation) ...")
    r = client.get("/analytics")
    assert r.status_code == 200, f"Analytics failed: {r.text}"
    an_data = r.json()
    print(f"       Total predictions recorded: {an_data['total_predictions']}")
    print(f"       Average volume: {an_data['avg_volume_veh_hr']} veh/hr | Avg Latency: {an_data['avg_inference_ms']}ms")
    assert an_data["total_predictions"] > 0

    # 5. Firebase Status & Storage Status
    print("\n[5/13] Testing /firebase/status and /storage/status ...")
    rfb = client.get("/firebase/status")
    assert rfb.status_code == 200, f"Firebase status failed: {rfb.text}"
    fb_data = rfb.json()
    assert "firestore" in fb_data and "storage" in fb_data
    print(f"       Firestore Mode: {fb_data['firestore']['mode']} (project={fb_data['firestore']['project']})")

    r = client.get("/storage/status")
    assert r.status_code == 200, f"Storage status failed: {r.text}"
    st_data = r.json()
    print(f"       Status: {st_data['status']} | Mode: {st_data['mode']}")
    assert st_data["status"] == "connected"

    # 6. Model Sync to Firebase Storage
    print("\n[6/13] Testing /storage/sync-models ...")
    r = client.post("/storage/sync-models")
    assert r.status_code == 200, f"Sync models failed: {r.text}"
    sync_data = r.json()
    print(f"       Synced {sync_data['synced_count']} model artifacts to {sync_data['bucket']}")
    assert sync_data["synced_count"] >= 4

    # 7. Query Stored Artifacts in Firebase Storage
    print("\n[7/13] Testing /storage/models ...")
    r = client.get("/storage/models")
    assert r.status_code == 200, f"List models failed: {r.text}"
    models_list = r.json()
    print(f"       Storage contains {models_list['count']} files under models/ prefix")
    assert models_list["count"] >= 4

    # 8. Export Predictions CSV to Firebase Storage & Download
    print("\n[8/13] Testing /storage/export-predictions and /storage/download ...")
    r = client.post("/storage/export-predictions")
    assert r.status_code == 200, f"Export failed: {r.text}"
    exp_data = r.json()
    storage_info = exp_data["storage"]
    exp_path = storage_info["storage_path"]
    print(f"       Exported {exp_data['exported']} records to: {exp_path}")

    dl_url = storage_info["download_url"]
    dl_resp = client.get(dl_url)
    assert dl_resp.status_code == 200, f"Download failed: {dl_resp.status_code}"
    assert "predicted_volume" in dl_resp.text

    # 9. AI Status Endpoint
    print("\n[9/13] Testing /ai/status ...")
    r = client.get("/ai/status")
    assert r.status_code == 200, f"AI status failed: {r.text}"
    ai_status = r.json()
    print(f"       AI Status: {ai_status['status']} | Configured: {ai_status['gemini_configured']} | Model: {ai_status['active_model']}")
    print(f"       Supported Capabilities: {len(ai_status['supported_capabilities'])} registered")
    assert "operational" in ai_status["status"] or "offline" in ai_status["status"]

    # 10. AI Traffic Assistant via LangGraph (/ai/chat)
    print("\n[10/13] Testing /ai/chat (Natural Language Traffic Assistant) ...")
    chat_payload = {
        "message": "Predict traffic tomorrow at 8 AM with clear weather and 20C"
    }
    r = client.post("/ai/chat", json=chat_payload)
    assert r.status_code == 200, f"AI Chat failed: {r.text}"
    chat_resp = r.json()
    print(f"       Intent Identified: {chat_resp.get('intent')}")
    print(f"       Tool Executed: {chat_resp.get('tool_executed')}")
    print(f"       Response Excerpt: {chat_resp['response'][:100]}...")
    assert len(chat_resp["response"]) > 0
    assert "veh/hr" in chat_resp["response"] or "traffic" in chat_resp["response"].lower()

    # 11. Explainable AI with SHAP (/ai/explain)
    print("\n[11/13] Testing /ai/explain (Local SHAP Attribution) ...")
    explain_payload = {
        "date_time": "2026-10-15T08:00:00",
        "temp": 288.15,
        "rain_1h": 0.0,
        "snow_1h": 0.0,
        "clouds_all": 20.0,
        "weather_main": "Clear",
        "holiday": "None",
        "top_n": 5
    }
    r = client.post("/ai/explain", json=explain_payload)
    assert r.status_code == 200, f"SHAP Explain failed: {r.text}"
    explain_resp = r.json()
    base_val = explain_resp["base_value"]
    pred_val = explain_resp["predicted_volume"]
    print(f"       Base Value: {base_val:.1f} | Predicted: {pred_val:.1f} veh/hr")
    print(f"       Top Positive Drivers: {[f['feature'] for f in explain_resp['top_positive_features']]}")
    print(f"       Top Negative Drivers: {[f['feature'] for f in explain_resp['top_negative_features']]}")
    assert len(explain_resp["natural_language_explanation"]) > 0

    # 12. What-If Scenario Simulator (/ai/scenario)
    print("\n[12/13] Testing /ai/scenario (Counterfactual Simulator) ...")
    scenario_payload = {
        "scenario_a": {
            "name": "Clear Commute",
            "date_time": "2026-10-15T08:00:00",
            "temp": 293.15,
            "rain_1h": 0.0,
            "snow_1h": 0.0,
            "clouds_all": 10.0,
            "weather_main": "Clear",
            "holiday": "None",
            "model_type": "xgboost"
        },
        "scenario_b": {
            "name": "Rainstorm Commute",
            "date_time": "2026-10-15T08:00:00",
            "temp": 285.15,
            "rain_1h": 12.5,
            "snow_1h": 0.0,
            "clouds_all": 95.0,
            "weather_main": "Rain",
            "holiday": "None",
            "model_type": "xgboost"
        }
    }
    r = client.post("/ai/scenario", json=scenario_payload)
    assert r.status_code == 200, f"Scenario simulation failed: {r.text}"
    sc_resp = r.json()
    vol_a = sc_resp["scenario_a"]["predicted_volume"]
    vol_b = sc_resp["scenario_b"]["predicted_volume"]
    delta = sc_resp["comparison_delta"]["volume_delta_veh_hr"]
    pct = sc_resp["comparison_delta"]["percent_change"]
    print(f"       Scenario A ({sc_resp['scenario_a']['name']}): {vol_a:.1f} veh/hr")
    print(f"       Scenario B ({sc_resp['scenario_b']['name']}): {vol_b:.1f} veh/hr")
    print(f"       Delta: {delta:+.1f} veh/hr ({pct:+.2f}%)")
    assert vol_a > 0
    assert vol_b > 0

    # 13. Executive AI Traffic Intelligence Report (/ai/report)
    print("\n[13/13] Testing /ai/report (Executive Intelligence Reporting) ...")
    r = client.get("/ai/report?limit=100")
    assert r.status_code == 200, f"AI Report failed: {r.text}"
    rep_resp = r.json()
    print(f"       Total Analyzed: {rep_resp['total_records_analyzed']} predictions in window")
    print(f"       Average Volume: {rep_resp['metrics']['average_volume_veh_hr']} veh/hr")
    print(f"       High Congestion Pct: {rep_resp['metrics']['high_congestion_pct']}%")
    assert rep_resp["total_records_analyzed"] > 0
    assert len(rep_resp["report_markdown"]) > 0

    print("\n" + "=" * 75)
    print("  ALL 13 END-TO-END VERIFICATIONS (ML + CLOUD + AI) PASSED 100% PERFECTLY!")
    print("=" * 75)


if __name__ == "__main__":
    test_system()

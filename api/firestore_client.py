"""
Firestore & Telemetry Client for GeoMind Traffic Forecasting API.

Manages prediction telemetry logs:
- Loads environment settings from .env automatically.
- Initializes Firebase Admin SDK cleanly via Service Account JSON or ADC.
- Writes predictions to Google Cloud Firestore when cloud credentials are present.
- Maintains persistent local telemetry mirror (data/telemetry_predictions.json) for offline reliability.
- Provides unified `fetch_prediction_records()` for Analytics and Firebase Storage CSV exports.
"""

import asyncio
import json
import os
import threading
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from api.core.config import BASE_DIR, get_settings
from src.logger import logger

TELEMETRY_FILE = BASE_DIR / "data" / "telemetry_predictions.json"
_telemetry_lock = threading.Lock()

_settings = get_settings()
_firestore_client = None
_firebase_init_attempted = False
_firebase_init_ok = False
_firebase_init_notice: Optional[str] = None
_firestore_collection = _settings.firestore_collection
_gcp_project = _settings.gcp_project_id
_storage_bucket = _settings.firebase_storage_bucket


def _find_service_account_file() -> Optional[str]:
    """Locate a Firebase/GCP service account JSON key from env or workspace root."""
    candidates: List[str] = []
    for env_key in ("GOOGLE_APPLICATION_CREDENTIALS", "FIREBASE_SERVICE_ACCOUNT_KEY"):
        val = os.getenv(env_key, "").strip()
        if val:
            candidates.append(val)

    candidates.extend([
        str(BASE_DIR / "serviceAccountKey.json"),
        str(BASE_DIR / "firebase-key.json"),
    ])
    for match in sorted(BASE_DIR.glob("*firebase-adminsdk*.json")):
        candidates.append(str(match))

    for candidate in candidates:
        if candidate and Path(candidate).is_file():
            return candidate
    return None


def init_firebase_app() -> Tuple[bool, Optional[str]]:
    """
    Initialize the shared Firebase Admin app if valid credentials (service account or ADC) exist.
    Caches negative lookup to avoid re-probing ADC on every request.
    Returns (is_initialized, notice_if_unavailable).
    """
    global _firebase_init_attempted, _firebase_init_ok, _firebase_init_notice
    if _firebase_init_attempted:
        return _firebase_init_ok, _firebase_init_notice

    _firebase_init_attempted = True
    try:
        import firebase_admin
        from firebase_admin import credentials

        if firebase_admin._apps:
            _firebase_init_ok = True
            _firebase_init_notice = None
            return True, None

        opts = {
            "projectId": _gcp_project,
            "storageBucket": _storage_bucket,
        }

        cert_path = _find_service_account_file()
        if cert_path:
            cred = credentials.Certificate(cert_path)
            firebase_admin.initialize_app(cred, opts)
            _firebase_init_ok = True
            _firebase_init_notice = None
            logger.info(f"Firebase Admin initialized via service account ({Path(cert_path).name}).")
            return True, None

        # Verify Application Default Credentials exist before initializing default app
        import google.auth
        adc_creds, adc_project = google.auth.default()
        if adc_creds:
            if adc_project and not os.getenv("GCP_PROJECT_ID"):
                opts["projectId"] = adc_project
            cred = credentials.ApplicationDefault()
            firebase_admin.initialize_app(cred, opts)
            _firebase_init_ok = True
            _firebase_init_notice = None
            logger.info(f"Firebase Admin initialized via Application Default Credentials (project={opts['projectId']}).")
            return True, None

    except Exception as e:
        _firebase_init_ok = False
        _firebase_init_notice = str(e)
        logger.info(f"Firestore client notice: {e}; using local telemetry mirror.")
        return False, _firebase_init_notice

    _firebase_init_ok = False
    _firebase_init_notice = "No Firebase service account or ADC credentials found."
    return False, _firebase_init_notice


def _get_firestore_client():
    global _firestore_client, _firebase_init_notice
    if _firestore_client is not None:
        return _firestore_client

    ok, notice = init_firebase_app()
    if not ok:
        _firebase_init_notice = notice
        return None

    try:
        from firebase_admin import firestore
        _firestore_client = firestore.client()
        logger.info(f"Firestore client initialised (project={_gcp_project})")
        return _firestore_client
    except Exception as e:
        _firebase_init_notice = str(e)
        logger.info(f"Firestore client notice: {e}; using local telemetry mirror.")
        return None


def get_firestore_status() -> Dict[str, Any]:
    """Return live connectivity status for Cloud Firestore."""
    db = _get_firestore_client()
    mode = "cloud" if db is not None else "mirror"
    return {
        "status": "connected",
        "mode": mode,
        "is_cloud_live": db is not None,
        "project": _gcp_project,
        "collection": _firestore_collection,
        "credentials_source": (
            "service_account" if _find_service_account_file()
            else ("adc" if db is not None else "none")
        ),
        "notice": None if db is not None else _firebase_init_notice,
    }


def _load_local_telemetry() -> List[Dict[str, Any]]:
    with _telemetry_lock:
        if TELEMETRY_FILE.exists():
            try:
                with open(TELEMETRY_FILE, "r", encoding="utf-8") as f:
                    data = json.load(f)
                    return data if isinstance(data, list) else []
            except Exception as e:
                logger.warning(f"Failed to read local telemetry: {e}")
    return []


def _save_local_telemetry(records: List[Dict[str, Any]]) -> None:
    TELEMETRY_FILE.parent.mkdir(parents=True, exist_ok=True)
    trimmed = records[-500:]
    tmp_file = TELEMETRY_FILE.with_suffix(".tmp")
    with _telemetry_lock:
        try:
            with open(tmp_file, "w", encoding="utf-8") as f:
                json.dump(trimmed, f, indent=2, default=str)
            os.replace(tmp_file, TELEMETRY_FILE)
        except Exception as e:
            logger.warning(f"Failed to save local telemetry: {e}")
            if tmp_file.exists():
                tmp_file.unlink(missing_ok=True)


def _append_local_telemetry(record: Dict[str, Any]) -> None:
    """Thread-safe atomic read-modify-append to local telemetry JSON."""
    TELEMETRY_FILE.parent.mkdir(parents=True, exist_ok=True)
    with _telemetry_lock:
        existing: List[Dict[str, Any]] = []
        if TELEMETRY_FILE.exists():
            try:
                with open(TELEMETRY_FILE, "r", encoding="utf-8") as f:
                    loaded = json.load(f)
                    if isinstance(loaded, list):
                        existing = loaded
            except Exception:
                existing = []
        existing.append(record)
        trimmed = existing[-500:]
        tmp_file = TELEMETRY_FILE.with_suffix(".tmp")
        try:
            with open(tmp_file, "w", encoding="utf-8") as f:
                json.dump(trimmed, f, indent=2, default=str)
            os.replace(tmp_file, TELEMETRY_FILE)
        except Exception as e:
            logger.warning(f"Failed to append local telemetry: {e}")
            if tmp_file.exists():
                tmp_file.unlink(missing_ok=True)


def _generate_seed_records() -> List[Dict[str, Any]]:
    """Seed initial records for analytics if database is completely new."""
    models = ["xgboost", "random_forest", "ridge_regression"]
    now = datetime.now(timezone.utc)
    seeds = []
    import random
    for i in range(24):
        dt = now - timedelta(hours=23 - i)
        hr = dt.hour
        is_rush = hr in (7, 8, 9, 16, 17, 18)
        base_vol = 4500 if is_rush else (900 if hr in (1, 2, 3, 4) else 2600)
        vol = max(350, int(base_vol + random.randint(-400, 500)))
        lvl = "Very High" if vol > 5000 else ("High" if vol > 3800 else ("Moderate" if vol > 2000 else "Low"))
        m = models[i % len(models)]
        seeds.append({
            "model_name": m,
            "input_datetime": dt.strftime("%Y-%m-%dT%H:00:00"),
            "volume": vol,
            "level": lvl,
            "congestion_pct": min(100, int((vol / 7000) * 100)),
            "inference_ms": round(random.uniform(0.6, 2.8), 2),
            "timestamp": dt.isoformat(),
            "obs": {"temp": 288.15, "weather_main": "Clear", "rain_1h": 0.0, "clouds_all": 20},
        })
    return seeds


async def log_prediction_to_firestore(
    model_name: str,
    input_datetime: str,
    volume: float,
    level: str,
    congestion_pct: int,
    inference_ms: float,
    obs: Dict[str, Any],
) -> None:
    """
    Write a prediction record to Firestore and local telemetry store.
    """
    record = {
        "model_name": model_name,
        "input_datetime": input_datetime,
        "volume": volume,
        "level": level,
        "congestion_pct": congestion_pct,
        "inference_ms": inference_ms,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "obs": {
            "temp": obs.get("temp"),
            "weather_main": obs.get("weather_main"),
            "rain_1h": obs.get("rain_1h"),
            "snow_1h": obs.get("snow_1h"),
            "clouds_all": obs.get("clouds_all"),
            "holiday": obs.get("holiday"),
        },
    }

    _append_local_telemetry(record)

    db = _get_firestore_client()
    if db:
        def _write():
            try:
                db.collection(_firestore_collection).add({
                    **record,
                    "timestamp": datetime.now(timezone.utc),
                })
                logger.debug(f"Firestore: logged prediction ({model_name}, {volume} veh/hr)")
            except Exception as e:
                logger.warning(f"Firestore remote write warning: {e}")

        await asyncio.to_thread(_write)


def fetch_prediction_records(limit: int = 200) -> List[Dict[str, Any]]:
    """
    Fetch telemetry records from Firestore or local telemetry buffer.
    """
    records = []
    db = _get_firestore_client()
    if db:
        try:
            docs = (
                db.collection(_firestore_collection)
                .order_by("timestamp", direction="DESCENDING")
                .limit(limit)
                .stream()
            )
            for d in docs:
                data = d.to_dict()
                if "timestamp" in data and hasattr(data["timestamp"], "isoformat"):
                    data["timestamp"] = data["timestamp"].isoformat()
                records.append(data)
        except Exception as e:
            logger.warning(f"Firestore query fallback: {e}")

    if not records:
        records = _load_local_telemetry()
        records.reverse()

    if not records:
        seeds = _generate_seed_records()
        _save_local_telemetry(seeds)
        seeds.reverse()
        records = seeds

    return records[:limit]

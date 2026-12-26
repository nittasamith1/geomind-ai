# Database & Storage Design

GeoMind AI uses a dual-persistence telemetry model: **Google Cloud Firestore** + **Firebase Cloud Storage** in live cloud deployments, backed automatically by an atomic local JSON mirror (`data/telemetry_predictions.json`) and local filesystem bucket mirror (`data/firebase_storage/`) during offline tests or CI runs.

---

## 1. Data & Storage Topology

```mermaid
flowchart LR
    API["FastAPI Prediction & AI Routes"] --> FS_Client["api/firestore_client.py"]
    API --> ST_Client["api/storage_client.py"]

    FS_Client -->|Cloud Credentials Present| Firestore[("Cloud Firestore\nCollection: predictions")]
    FS_Client -->|Atomic Locked Mirror| LocalJSON[("data/telemetry_predictions.json\nBounded: Latest 500 Records")]

    ST_Client -->|Cloud Bucket Reachable| GCS[("Firebase Cloud Storage\nBucket: geomind---ai.firebasestorage.app")]
    ST_Client -->|Validated Path Mirror| LocalMirror[("data/firebase_storage/")]
```

---

## 2. Cloud Firestore Collection (`predictions`)

Each prediction logged via `log_prediction_to_firestore()` stores:

| Field | Type | Description |
|---|---|---|
| `model_name` | `string` | Estimator used (`xgboost`, `random_forest`, `ridge_regression`) |
| `input_datetime` | `string` | ISO 8601 forecasted timestamp (`YYYY-MM-DDTHH:00:00`) |
| `volume` | `float` | Predicted highway volume in vehicles/hour |
| `level` | `string` | Congestion classification (`Very Low` to `Severe`) |
| `congestion_pct` | `integer` | Capacity percentage relative to 7,000 veh/hr ceiling |
| `inference_ms` | `float` | End-to-end prediction execution latency in ms |
| `timestamp` | `timestamp` | UTC write timestamp used for `ORDER BY timestamp DESC` queries |
| `obs` | `map` | Contextual snapshot (`temp`, `weather_main`, `rain_1h`, `snow_1h`, `clouds_all`, `holiday`) |

---

## 3. Concurrency, Atomicity & Bounded Retention

- **Thread-Safe Appends (`api/firestore_client.py`):** `_telemetry_lock` guards reads and writes to `data/telemetry_predictions.json`, writing to a `.tmp` sibling file before calling `os.replace()`.
- **Bounded Rolling Buffer:** Local telemetry retains the most recent `500` records to guarantee bounded disk usage on ephemeral container filesystems (e.g. Render Free Tier / Cloud Run).
- **Seed Bootstrap:** If both Firestore and local telemetry are empty on fresh startup, `_generate_seed_records()` generates a 24-hour realistic diurnal baseline so Analytics and AI Reports remain informative immediately.

---

## 4. Firebase Cloud Storage Object Hierarchy

Managed by `api/storage_client.py` and protected by `storage.rules` + `validate_safe_subpath()`:

```text
gs://geomind---ai.firebasestorage.app/
├── models/
│   ├── xgboost.joblib
│   ├── random_forest.joblib
│   ├── ridge_regression.joblib
│   ├── preprocessor.joblib
│   └── val_results.csv
└── exports/
    └── predictions_YYYYMMDD_HHMMSS.csv
```

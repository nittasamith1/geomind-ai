# REST API Documentation

All endpoints are served by the FastAPI application (`api/main.py`) with OpenAPI / Swagger UI available at `/docs`.

---

## 1. Error Envelope & Rate Limits

All HTTP errors (`400`, `401`, `403`, `404`, `422`, `429`, `500`, `503`) use a consistent JSON format (`api/core/exceptions.py`):

```json
{
  "status": "error",
  "message": "Human-readable sanitized summary",
  "detail": "Validation details or safe error description"
}
```

Per-IP rate limits enforced via `slowapi`:
- `POST /predict`: `60/minute`
- `POST /predict/compare`: `20/minute`
- `POST /ai/chat`: `30/minute`
- `POST /ai/explain`: `40/minute`
- `POST /ai/scenario`: `30/minute`
- `GET /ai/report`: `20/minute`
- `POST /storage/sync-models`: `10/minute` (requires `X-API-Key` if `ADMIN_API_KEY` is set)
- `POST /storage/export-predictions`: `15/minute` (requires `X-API-Key` if `ADMIN_API_KEY` is set)
- `GET /storage/models` & `GET /storage/download/{path}`: `30/minute`

---

## 2. Prediction Endpoints (`api/routes/ml_routes.py`)

### `POST /predict`
Runs inference for a single hour using temporal + meteorological signals only.
- **Request (`PredictRequest`):** `observation` (`date_time`, `temp` in Kelvin `[200, 330]`, `rain_1h`, `snow_1h`, `clouds_all`, `weather_main`, `road_condition`, `holiday`) and `model_type` (`xgboost`, `random_forest`, `ridge_regression`).
- **Response (`200 OK`):** `predicted_traffic_volume`, `traffic_level`, `congestion_pct`, `summary`, `inference_ms`, `model_used`.

### `POST /predict/compare`
Evaluates `xgboost`, `random_forest`, and `ridge_regression` side-by-side on the same observation.

---

## 3. AI Assistant, SHAP, Simulator & Reports (`api/routes/ai_routes.py`)

| Method | Path | Request / Query | Purpose |
|---|---|---|---|
| `GET` | `/ai/status` | — | Returns LLM configuration state, active Gemini model ID, and supported capabilities |
| `POST` | `/ai/chat` | `{ "message": str, "history": [...] }` | Invokes LangGraph `StateGraph` (`router` -> tools -> Gemini synthesis) |
| `POST` | `/ai/explain` | `ExplainRequest` (`date_time`, `temp`, weather, `top_n`) | Computes additive SHAP `TreeExplainer` attributions + Gemini insight |
| `POST` | `/ai/scenario` | `{ "scenario_a": ..., "scenario_b": ... }` | Compares two scenarios (`volume_delta_veh_hr`, `% change`, `level_transition`) |
| `GET` | `/ai/report` | `?limit=200` (bounded `1..500`) | Generates Markdown executive traffic intelligence report from Firestore telemetry |

---

## 4. Monitoring, Analytics & Storage (`monitoring_routes.py` & `storage_routes.py`)

| Method | Path | Purpose |
|---|---|---|
| `GET` | `/health` | Readiness check, model load flags, RSS memory (`memory_mb`), Firestore/Gemini circuit-breaker states |
| `GET` | `/metrics` | Session inference counts, per-model breakdown, average inference latency, uptime |
| `GET` | `/models` | Available estimators and dataset provenance |
| `GET` | `/analytics` | Aggregated Firestore/local mirror counts, congestion distribution, hourly averages |
| `GET` | `/firebase/status` | Live Firestore & Cloud Storage connectivity details |
| `GET` | `/storage/status` | Storage bucket and engine mode (`cloud` or `mirror`) |
| `GET` | `/storage/models` | Lists stored artifacts under `models/` |
| `POST` | `/storage/sync-models` | Syncs local models/preprocessor to Cloud Storage (`ADMIN_API_KEY` guarded if configured) |
| `POST` | `/storage/export-predictions` | Exports up to 200 predictions as CSV (`ADMIN_API_KEY` guarded if configured) |
| `GET` | `/storage/download/{file_path}` | Safely downloads stored artifacts (path-traversal guarded) |

# System Architecture

This document explains the structural design, module boundaries, concurrency model, and request-response lifecycles of **GeoMind AI**.

---

## 1. High-Level Layered Design

GeoMind AI separates responsibilities across four clean layers:

| Layer | Directory / Files | Responsibility |
|---|---|---|
| **Presentation (SPA)** | `frontend/` (`index.html`, `css/styles.css`, `js/*.js`) | Responsive glassmorphic UI, form validation, Chart.js visualizations, XSS-safe Markdown rendering |
| **API Gateway & Core** | `api/main.py`, `api/core/`, `api/routes/`, `api/schemas.py` | FastAPI lifespan, security headers, `slowapi` rate limiting, exception envelopes, HTTP routing |
| **ML & AI Engine** | `api/prediction.py`, `src/`, `ai/` | 53-feature engineering, `XGBoost` / `Random Forest` / `Ridge`, SHAP `TreeExplainer`, LangGraph `StateGraph`, Gemini wrapper, counterfactual simulator |
| **Cloud & Persistence** | `api/firestore_client.py`, `api/storage_client.py` | Cloud Firestore telemetry logging, Firebase Storage artifact sync/export, atomic local mirror |

---

## 2. Backend Module Layout

```text
api/
├── core/
│   ├── config.py        # Typed Settings dataclass from .env / environment variables
│   ├── exceptions.py    # Global FastAPI ErrorResponse handlers (no secret/trace leaks)
│   ├── security.py      # SecurityHeadersMiddleware, Limiter, X-API-Key guard, path traversal check
│   └── telemetry.py     # Thread-safe in-memory inference counters & process RSS memory reader
├── routes/
│   ├── ai_routes.py         # POST /ai/chat, /ai/explain, /ai/scenario; GET /ai/report, /ai/status
│   ├── ml_routes.py         # POST /predict, POST /predict/compare
│   ├── monitoring_routes.py # GET /health, /metrics, /models, /analytics
│   └── storage_routes.py    # GET/POST /firebase/status, /storage/*
├── firestore_client.py  # Firebase Admin init + Firestore + atomic JSON telemetry mirror
├── storage_client.py    # Google Cloud Storage / local artifact mirror
├── prediction.py        # Preprocessor & model loader, congestion classifier
├── schemas.py           # Canonical Pydantic v2 request/response contracts
└── main.py              # FastAPI app assembly, CORS, static asset mounts (/css, /js, /static)
```

---

## 3. Request-Response Lifecycle (Prediction & Explainability)

```mermaid
sequenceDiagram
    autonumber
    actor User
    participant UI as Frontend (frontend/js)
    participant GW as FastAPI Gateway + Middleware
    participant Route as Route Handler
    participant Engine as ML / SHAP Thread Pool
    participant Store as Firestore / Telemetry Mirror

    User->>UI: Click Predict / Explain with SHAP
    UI->>GW: POST /predict or /ai/explain (JSON)
    GW->>GW: Rate limit check + Pydantic v2 validation
    GW->>Route: Dispatch validated body
    Route->>Engine: asyncio.to_thread(predict / explain_prediction)
    Engine-->>Route: Volume, Traffic Level, Shapley Contributions
    Route->>Store: Async log telemetry (Firestore + atomic JSON write)
    Route-->>GW: Structured Pydantic response
    GW-->>UI: HTTP 200 + Security Headers
    UI->>UI: Sanitize & render via formatMarkdownToHtml()
```

---

## 4. Non-Blocking Event Loop & Concurrency

Because `XGBoost`, `shap.TreeExplainer`, `google-genai` HTTP calls, and disk reads are synchronous:
- FastAPI `async def` handlers offload blocking ML inference, SHAP computation, report synthesis, and Firebase client calls via `asyncio.to_thread(...)`.
- In-memory request counters (`SessionMetricsTracker`) and local telemetry file appends (`data/telemetry_predictions.json`) are serialized with `threading.Lock()` and atomic `os.replace()` temp-file writes to prevent race conditions under concurrent load.

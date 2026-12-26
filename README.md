# 🚦 GeoMind AI — Intelligent Urban Traffic Forecasting & Decision Support Platform

[![CI Build](https://github.com/nittasamith1/geomind-ai/actions/workflows/ci.yml/badge.svg)](https://github.com/nittasamith1/geomind-ai/actions/workflows/ci.yml)
[![Live Demo](https://img.shields.io/badge/Live%20Demo-Firebase%20Hosting-FFCA28?style=flat-square&logo=firebase&logoColor=black)](https://geomind---ai.web.app)
[![Live API](https://img.shields.io/badge/Live%20API-Render%20Docker-46E3B7?style=flat-square&logo=render&logoColor=black)](https://geomind-ai-rh57.onrender.com/docs)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10+-3776AB?style=flat-square&logo=python&logoColor=white)](https://python.org)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.111+-009688?style=flat-square&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com)
[![LangChain](https://img.shields.io/badge/LangChain-1.5+-1C3C3C?style=flat-square&logo=chainlink&logoColor=white)](https://python.langchain.com)
[![LangGraph](https://img.shields.io/badge/LangGraph-1.2+-FF4F00?style=flat-square&logo=diagram-next&logoColor=white)](https://langchain-ai.github.io/langgraph/)
[![Gemini](https://img.shields.io/badge/Google%20Gemini-3.5%20Flash%20Lite-4285F4?style=flat-square&logo=google&logoColor=white)](https://ai.google.dev/)
[![SHAP](https://img.shields.io/badge/SHAP-Explainable%20AI-00C49F?style=flat-square&logo=databricks&logoColor=white)](https://shap.readthedocs.io)
[![XGBoost](https://img.shields.io/badge/XGBoost-2.0+-EB5424?style=flat-square&logo=xgboost&logoColor=white)](https://xgboost.ai)
[![Cloud Run](https://img.shields.io/badge/Cloud%20Run-Serverless-4285F4?style=flat-square&logo=googlecloud&logoColor=white)](https://cloud.google.com/run)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg?style=flat-square)](LICENSE)

> **GeoMind AI** is a production-engineered urban traffic intelligence platform combining **Classical Machine Learning ($R^2 = 0.9570$)**, **Large Language Models (Google Gemini)**, **Explainable AI (SHAP TreeExplainer)**, and **Agentic Workflow Orchestration (LangGraph)**.
>
> It predicts interstate traffic volume strictly from meteorological and temporal signals (requiring **zero prior sensor traffic volume**), explains predictions via mathematically grounded game-theoretic attributions, simulates counterfactual weather scenarios, and provides interactive natural-language decision support.
>
> 🚀 **Live Production Demo (Zero Setup):**
> - **Web Dashboard (Firebase Hosting):** [https://geomind---ai.web.app](https://geomind---ai.web.app)
> - **Live REST API (Render Docker):** [https://geomind-ai-rh57.onrender.com](https://geomind-ai-rh57.onrender.com) · [Swagger Docs](https://geomind-ai-rh57.onrender.com/docs) · [Health Telemetry](https://geomind-ai-rh57.onrender.com/health)
>
> *(Note: Backend runs on Render Free Tier and may take ~20–40s to wake up on the first request after idle sleep.)*

![GeoMind AI Results & Evaluation Overview](docs/images/results_dashboard_card.png)

---

## 📋 Table of Contents

- [Problem Statement & Why It Matters](#-problem-statement--why-this-project-matters)
- [The Five Core AI & ML Capabilities](#-the-five-core-ai--ml-capabilities)
- [End-to-End System Architecture](#%EF%B8%8F-end-to-end-system-architecture)
- [Model Leaderboard & Evaluation Benchmarks](#-model-leaderboard--mathematical-formulation)
- [Database & Telemetry Design](#%EF%B8%8F-database--telemetry-design)
- [Security Architecture](#-security-architecture)
- [REST API Reference](#-rest-api-reference)
- [Quick Start Guide](#-quick-start-guide)
- [Testing & Verification](#-comprehensive-testing-suite)
- [Docker, Render & Cloud Run Deployment](#-docker-render--cloud-run-deployment)
- [Repository Directory Structure](#-repository-directory-structure)
- [Known Limitations & Future Improvements](#-known-limitations--future-improvements)
- [Technical Documentation Index](#-technical-documentation-index)

---

## 🎯 Problem Statement & Why This Project Matters

Conventional traffic forecasting research models often rely on lag variables (`traffic_volume(t-1)`), making them unusable for days-ahead planning or in intersections without live loop detectors. In addition, opaque tree ensembles leave traffic operators without clear causal explanations when congestion spikes occur.

**GeoMind AI solves both problems** by:
1. Forecasting highway throughput (`vehicles/hour`) purely from weather forecasts and cyclical calendar features (**zero traffic-volume leakage**).
2. Decomposing every forecast into additive Shapley attributions (`SHAP TreeExplainer`) and orchestrating natural-language analysis via `LangGraph` + Google Gemini strictly grounded in deterministic tool outputs.

---

## 🌟 The Five Core AI & ML Capabilities

| Capability | Core Technology | Architectural Purpose & Innovation |
|---|---|---|
| **1. Traffic Volume Forecasting** | XGBoost, Random Forest, Ridge | High-accuracy ($R^2 = 0.9570$, $\text{MAE} = 243.22$ veh/hr), ultra-low latency ($< 2$ ms) forecasting without assuming real-time sensor presence. |
| **2. AI Traffic Assistant** | Google Gemini + LangChain | Natural language dialogue interface with deterministic ML tool-calling and strict anti-hallucination grounding. |
| **3. Explainable AI (XAI)** | SHAP (`TreeExplainer`) | Local and global feature attribution ($f(x) = \phi_0 + \sum_{i=1}^M \phi_i$) decomposing 53 features into transparent positive/negative drivers. |
| **4. Agentic Workflow Engine** | LangGraph (`StateGraph`) | Cyclic conditional workflow: intent classification $\to$ tool routing $\to$ joint SHAP attribution $\to$ structured response synthesis. |
| **5. What-If Scenario Simulator** | Counterfactual Analytics + Gemini | Side-by-side perturbation analysis ($\Delta$ volume, % change, level transitions) and automated executive transit reports. |

---

## 🏗️ End-to-End System Architecture

```mermaid
flowchart TD
    User(["User / Urban Traffic Operator"])

    subgraph Presentation["Frontend & Delivery Layer"]
        UI["Glassmorphic Web App (Firebase Hosting: geomind---ai.web.app)"]
        Swagger["OpenAPI / Swagger Docs (/docs)"]
    end

    subgraph API_GW["FastAPI Gateway (Render Docker / Cloud Run)"]
        Main["FastAPI Router & SlowAPI Limiter (api/main.py)"]
        AIRoutes["AI Router (api/routes/ai_routes.py)"]
        MLRoutes["ML & Cloud Routes (/predict, /compare, /analytics, /health)"]
    end

    subgraph Agentic_Layer["Agentic Orchestration Layer (LangGraph StateGraph)"]
        StateGraph["LangGraph StateGraph Engine"]
        IntentRouter{"intent_router_node"}
        PredNode["prediction_node"]
        CompNode["comparison_node"]
        AnalyticsNode["analytics_node"]
        ShapNode["explanation_node"]
        ResponseNode["response_node (Gemini LLM Synthesizer)"]
    end

    subgraph ML_Engine["Machine Learning & Explainability Engine"]
        FE["Feature Engineering (53 Temporal & Weather Features)"]
        Preprocessor["Sklearn Preprocessor (StandardScaler + OneHotEncoder)"]
        XGBoost["XGBoost Regressor (R2=0.9570, MAE=243.22 veh/hr)"]
        RF["Random Forest Regressor"]
        Ridge["Ridge Regression Baseline"]
        SHAP["SHAP TreeExplainer (Additive Game-Theoretic Attribution)"]
        Simulator["What-If Scenario Simulator Engine"]
    end

    subgraph Data_Storage["Cloud Persistence & Telemetry Layer"]
        Firestore["Cloud Firestore (geomind---ai)"]
        Storage["Firebase Cloud Storage (Exports & Model Registry)"]
        TelemetryCache["Local Telemetry Mirror (data/telemetry_predictions.json)"]
    end

    User -->|HTTPS| UI
    User -->|REST API| Main
    UI -->|API Requests| Main

    Main --> AIRoutes
    Main --> MLRoutes

    AIRoutes -->|/ai/chat| StateGraph
    AIRoutes -->|/ai/explain| SHAP
    AIRoutes -->|/ai/scenario| Simulator
    AIRoutes -->|/ai/report| AnalyticsNode

    StateGraph --> IntentRouter
    IntentRouter -->|PREDICTION| PredNode
    IntentRouter -->|COMPARISON| CompNode
    IntentRouter -->|ANALYTICS| AnalyticsNode
    IntentRouter -->|EXPLANATION| ShapNode
    IntentRouter -->|GENERAL_QA| ResponseNode

    PredNode --> FE
    CompNode --> FE
    ShapNode --> SHAP
    FE --> Preprocessor
    Preprocessor --> XGBoost
    Preprocessor --> RF
    Preprocessor --> Ridge

    XGBoost -->|Prediction Score| PredNode
    XGBoost -->|Tree Ensembles| SHAP
    SHAP -->|Additive Shapley Values| ShapNode
    PredNode -->|Chained Attribution| ShapNode
    ShapNode --> ResponseNode
    CompNode --> ResponseNode
    AnalyticsNode --> ResponseNode
    ResponseNode -->|Grounded Answer + Insights| AIRoutes

    MLRoutes --> Firestore
    AnalyticsNode --> Firestore
    Firestore -.-> TelemetryCache
    MLRoutes --> Storage
```

---

## 📊 Model Leaderboard & Mathematical Formulation

All models evaluated on chronological train ($70\%$), validation ($15\%$), and test ($15\%$) partitions of the Metro Interstate Traffic dataset (~48,000 hourly observations):

| Rank | Model Architecture | Paradigm | Val MAE | Val $R^2$ | Test MAE | Test $R^2$ | Inference | Production Role |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| 🥇 | **XGBoost Regressor** | Gradient Boosted Decision Trees | **273.21** | **0.9553** | **243.22** | **0.9570** | **~1.5 ms** | **Primary Champion** |
| 🥈 | **Random Forest** | Bagged Decision Ensembles | 281.27 | 0.9522 | 251.86 | 0.9557 | ~2.2 ms | Candidate Verification |
| 🥉 | **Ridge Regression** | Regularized Linear ($L_2$) | 796.56 | 0.7319 | 791.73 | 0.7450 | < 1 ms | Linear Baseline |
| — | **Unconditional Mean** | Statistical Baseline | 1,723.00 | -0.0044 | 1,735.79 | -0.0033 | 0.0 ms | Benchmark Lower Bound |

*Units: MAE in vehicles/hour. Observed traffic spans 0 to 7,280 veh/hr.*

---

## 🤖 LangGraph & LLM Evaluation Benchmark

Evaluated across **30 diverse natural-language test queries** spanning all 5 workflow intents (`tests/benchmark_ai_eval.py`, deterministic offline mode):

| Workflow Intent | Queries | Intent Accuracy | Grounding Pass Rate | Mean Latency | p95 Latency |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `PREDICTION` (ML + SHAP Chained) | 6 | **100.0%** | **100.0%** | 283.98 ms | 324.03 ms |
| `COMPARISON` (3-Model Consensus) | 6 | **100.0%** | **100.0%** | 254.99 ms | 306.50 ms |
| `EXPLANATION` (SHAP Attribution) | 6 | **100.0%** | **100.0%** | 175.46 ms | 373.71 ms |
| `ANALYTICS` (Telemetry Aggregation) | 6 | **100.0%** | **100.0%** | 151.82 ms | 839.20 ms |
| `GENERAL_QA` (Domain Reasoning) | 6 | **100.0%** | **100.0%** | 14.01 ms | 21.21 ms |
| **Overall Suite** | **30** | **100.0%** | **100.0%** | **176.05 ms** | **373.71 ms** |

*Grounding Pass Rate verifies **0% fabricated numbers** across all tool-backed workflow outputs.*

---

## ⚡ API Throughput & Latency Benchmarks

Measured via `tests/benchmark_api_load.py` firing **100 concurrent async HTTP requests** (`httpx.AsyncClient` + `ASGITransport`) end-to-end through Pydantic validation, feature engineering, model/SHAP scoring, and telemetry persistence (with per-IP rate limiting temporarily disabled during throughput stress testing; production enforces `60 req/min` on `/predict` and `20 req/min` on `/predict/compare`):

| Endpoint | Concurrency | Error Rate | Throughput | p50 Latency | p95 Latency | p99 Latency |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `POST /predict` (XGBoost + Telemetry) | 100 | **0.0%** | **6.1 req/s** | 157.11 ms | 213.92 ms | 299.00 ms |
| `POST /ai/explain` (XGBoost + SHAP) | 100 | **0.0%** | **8.0 req/s** | 133.90 ms | 170.69 ms | 252.50 ms |

Additionally, `GET /health` exposes real-time observability including loaded model status, process RSS memory (`memory_mb`), and dependency circuit-breaker status (`firestore_mode`, `gemini_configured`, `gemini_circuit_breaker`).

### Mathematical Formulations

#### 1. Machine Learning Objective (Gradient Boosted Trees)
Given feature vector $\mathbf{x} \in \mathbb{R}^{53}$ derived purely from time and meteorology:
$$\hat{y} = \sum_{k=1}^K f_k(\mathbf{x}), \quad f_k \in \mathcal{F}$$
$$\mathcal{L}^{(t)} = \sum_{i=1}^n \left[ l\left(y_i, \hat{y}_i^{(t-1)} + f_t(\mathbf{x}_i)\right) \right] + \Omega(f_t)$$
where $\Omega(f) = \gamma T + \frac{1}{2} \lambda \sum_{j=1}^T w_j^2$ enforces tree regularization, achieving $R^2 = 0.9570$.

#### 2. Exact Additive Feature Attribution (SHAP TreeExplainer)
Under Shapley value game theory, the model prediction $f(\mathbf{x})$ is decomposed into an expected base value $\phi_0$ plus feature contributions $\phi_i(\mathbf{x})$:
$$f(\mathbf{x}) = \phi_0 + \sum_{i=1}^M \phi_i(\mathbf{x})$$
$$\phi_i(\mathbf{x}) = \sum_{S \subseteq F \setminus \{i\}} \frac{|S|!(|F| - |S| - 1)!}{|F|!} \left[ f_x(S \cup \{i\}) - f_x(S) \right]$$
In GeoMind AI, this guarantees **exact mathematical additivity**:
$$\text{Base Value } (\approx 3,265.0\text{ veh/hr}) + \sum_{i=1}^{53} \phi_i = \text{Predicted Volume } (5,581.4\text{ veh/hr})$$

---

## 🤖 Deep Dive: The 5 AI Modules

### Module 1: AI Traffic Assistant (Gemini + LangChain)
- **Zero-Hallucination Grounding:** System prompt strictly forbids the LLM from generating or estimating numbers. All numbers originate from deterministic ML inference or Firestore telemetry.
- **Intent Classifier:** Classifies natural-language input into `PREDICTION`, `COMPARISON`, `EXPLANATION`, `ANALYTICS`, or `GENERAL_QA`. Extracts date, time, temperature (°C/K), weather, and rain parameters automatically.
- **Dual Mode Intelligence:** Connects to modern `google.genai` SDK (`gemini-3.5-flash-lite` with automatic model fallback), with an automated offline fallback engine for zero-crash resilience in sandboxed/restricted networks.

### Module 2: Explainable AI with SHAP
- **Local & Global Explanations:** Computes tree-level feature contributions for any individual observation vector.
- **Feature Aggregation:** Groups 53 sparse one-hot encoded columns into human-readable semantic dimensions: *Hour of Day*, *Day of Week*, *Commuter Rush Regime*, *Temperature & Thermal Comfort*, *Rain & Precipitation*, *Weather Condition*, and *Holiday Status*.
- **Interactive Waterfall:** Returns structured positive features (traffic boosters) and negative features (traffic suppressors) with percentage contributions.

### Module 3: What-If Scenario Simulator
- **Counterfactual Testing:** Evaluates Scenario A vs Scenario B (e.g., Clear 25°C vs Heavy Rain 15°C at 8:00 AM).
- **Differential Metrics:** Computes $\Delta$ Volume, % change, roadway capacity utilization shift, and congestion level transitions.
- **Synthesized Briefing:** Translates mathematical differences into actionable urban transit recommendations.

### Module 4: LangGraph AI Workflow
- **StateGraph Architecture:** Implements a state-machine workflow with typed state `TrafficWorkflowState`.
- **Cyclic Conditional Routing:**
  - `intent_router` dynamically dispatches query to `prediction_node`, `comparison_node`, `analytics_node`, or `explanation_node`.
  - For prediction queries, execution automatically chains `prediction_node` $\to$ `explanation_node` $\to$ `response_node`, providing a forecast joined with SHAP attributions in one unified turn.

### Module 5: Automated Executive Traffic Intelligence Reports
- **Corridor Analytics:** Aggregates real-time Firestore inference telemetry.
- **Strategic Transit Directives:** Generates peak rush-hour windows, high-risk meteorological friction periods, and tactical lane-management directives for urban transit departments.

---

## 🗄️ Database & Telemetry Design

GeoMind AI pairs **Google Cloud Firestore** (`predictions` collection) and **Firebase Cloud Storage** with a thread-safe, lock-protected local telemetry mirror (`data/telemetry_predictions.json`, bounded to the latest 500 records via atomic temp-file replacement) for seamless offline/CI parity. Full schema and ER diagrams live in [docs/database-design.md](docs/database-design.md).

---

## 🔒 Security Architecture

- **HTTP Hardening & CORS:** Explicit origin allowlist (`CORS_ORIGINS`), `SecurityHeadersMiddleware` (`X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, `Referrer-Policy`, `Permissions-Policy`), and matching Firebase Hosting security headers.
- **Rate Limiting & Endpoint Guards:** `slowapi` per-IP limits on ML, AI, and storage endpoints, plus constant-time `X-API-Key` enforcement on mutating `/storage/*` routes when `ADMIN_API_KEY` is configured.
- **Path Traversal & XSS Prevention:** `validate_safe_subpath()` enforces root containment on artifact downloads, centralized `escapeHtml()` sanitizes dynamic UI rendering across modular `frontend/js/` modules, and `storage.rules` restricts writes to authenticated Firebase users (`request.auth != null`).
- **Sanitized Error Envelopes:** Global FastAPI exception handlers suppress stack traces and internal exceptions in HTTP responses (`status: "error"`). See [docs/security.md](docs/security.md).

---

## 📡 REST API Reference

The FastAPI service exposes both classical ML and advanced AI endpoints:

| Method | Endpoint | Description | Key Request / Query Parameters |
|:---:|:---|:---|:---|
| `GET` | `/health` | System health & loaded ML models status | None |
| `POST` | `/predict` | Classical ML traffic volume inference | `observation` JSON, `model_type` (`xgboost`, etc.) |
| `POST` | `/predict/compare` | Run side-by-side inference across all 3 models | `observation` JSON |
| `GET` | `/analytics` | Telemetry aggregation from Cloud Firestore | None |
| `GET` | `/ai/status` | AI engine status, provider, active capabilities | None |
| `POST` | `/ai/chat` | AI Traffic Assistant via LangGraph workflow | `message`: string, `conversation_id`: string |
| `POST` | `/ai/explain` | Explainable AI local SHAP feature attributions | `observation`: JSON, `model_type`, `top_k` |
| `POST` | `/ai/scenario` | What-If counterfactual scenario comparison | `scenario_a`, `scenario_b`, `model_type` |
| `GET` | `/ai/report` | Generate executive traffic intelligence report | `limit` (query integer, default: 200) |
| `GET` | `/storage/status` | Firebase Cloud Storage connectivity check | None |
| `POST` | `/storage/sync-models` | Push local joblib model artifacts to Cloud Storage | None |
| `POST` | `/storage/export-predictions` | Export prediction telemetry to CSV in Cloud Storage | None |

### Sample Payloads

<details>
<summary><b>1. POST /ai/chat (Natural Language Assistant)</b></summary>

```json
// Request
{
  "message": "Predict traffic tomorrow at 8 AM with clear weather and 20C",
  "history": [
    {"role": "user", "content": "Hello GeoMind"},
    {"role": "assistant", "content": "Hello! How can I assist you with traffic intelligence today?"}
  ]
}

// Response (200 OK)
{
  "status": "success",
  "response": "### 🚦 GeoMind Traffic Forecast & Intelligence\n\n**Target Window:** `2026-12-08T08:00:00`\n\n• **Predicted Traffic Volume:** **5,581.4 vehicles/hour**\n• **Congestion Classification:** **Very High** (80% of roadway capacity)\n...",
  "model_used": "gemini-3.5-flash-lite",
  "intent": "prediction",
  "tool_executed": "execute_traffic_prediction",
  "tool_data": {
    "predicted_volume": 5581.4,
    "traffic_level": "Very High",
    "model_used": "xgboost"
  },
  "is_live_gemini": true,
  "timestamp": "2026-12-08T08:00:00+00:00",
  "latency_ms": 612.4
}
```
</details>

<details>
<summary><b>2. POST /ai/explain (Explainable AI with SHAP)</b></summary>

```json
// Request
{
  "date_time": "2026-10-15T08:00:00",
  "temp": 288.15,
  "rain_1h": 0.0,
  "snow_1h": 0.0,
  "clouds_all": 20.0,
  "weather_main": "Clear",
  "holiday": "None",
  "top_n": 5
}

// Response (200 OK)
{
  "status": "success",
  "model": "xgboost",
  "predicted_volume": 5581.4,
  "base_value": 3265.0,
  "net_delta_veh_hr": 2316.4,
  "traffic_level": "Very High",
  "top_positive_features": [
    {
      "feature": "Time Diurnal Cycle",
      "shap_value": 1412.6,
      "impact_veh_hr": "+1,412.6 veh/hr",
      "direction": "positive",
      "abs_magnitude": 1412.6,
      "description": "Feature factor increased projected volume by 1,412.6 veh/hr."
    }
  ],
  "top_negative_features": [
    {
      "feature": "Year",
      "shap_value": -42.1,
      "impact_veh_hr": "-42.1 veh/hr",
      "direction": "negative",
      "abs_magnitude": 42.1,
      "description": "Feature factor reduced projected volume by 42.1 veh/hr."
    }
  ],
  "feature_contributions": [],
  "natural_language_explanation": "**Baseline Average:** `3,265.0 veh/hr` across all historical periods..."
}
```
</details>

<details>
<summary><b>3. POST /ai/scenario (What-If Scenario Simulator)</b></summary>

```json
// Request
{
  "scenario_a": {
    "name": "Clear Morning",
    "date_time": "2026-10-15T08:00:00",
    "temp": 293.15,
    "rain_1h": 0.0,
    "weather_main": "Clear",
    "model_type": "xgboost"
  },
  "scenario_b": {
    "name": "Torrential Rain Morning",
    "date_time": "2026-10-15T08:00:00",
    "temp": 283.15,
    "rain_1h": 15.0,
    "weather_main": "Rain",
    "model_type": "xgboost"
  }
}

// Response (200 OK)
{
  "status": "success",
  "scenario_a": {
    "name": "Clear Morning",
    "predicted_volume": 5581.4,
    "traffic_level": "Very High",
    "congestion_capacity_pct": 80
  },
  "scenario_b": {
    "name": "Torrential Rain Morning",
    "predicted_volume": 5446.8,
    "traffic_level": "High",
    "congestion_capacity_pct": 78
  },
  "comparison_delta": {
    "volume_delta_veh_hr": -134.6,
    "percent_change": -2.4,
    "capacity_shift_pct": -2,
    "level_transition": "Very High -> High",
    "direction": "decrease"
  },
  "ai_explanation": "**Comparative Simulation Analysis:** ..."
}
```
</details>

---

## 🚀 Quick Start Guide

### 1. Prerequisites & Environment Setup
- Python 3.10, 3.11, or 3.12 (Python 3.13 supported)
- Git

```bash
# Clone the repository
git clone https://github.com/nittasamith1/geomind-ai.git
cd geomind-ai

# Create and activate virtual environment
python -m venv .venv
source .venv/bin/activate       # Linux / macOS
# .venv\Scripts\activate       # Windows PowerShell

# Install all production dependencies
pip install -r requirements.txt
```

### 2. Configure Environment Variables
Copy the template and supply your Gemini API key (optional for offline testing):
```bash
cp .env.example .env
```
Edit `.env`:
```ini
ENVIRONMENT=development
PORT=8080
LOG_LEVEL=INFO

# Generative AI Configuration
GEMINI_API_KEY=your-gemini-api-key-here
LLM_MODEL=gemini-3.5-flash-lite
```

### 3. Launch Local Server
```bash
python main.py
```
- 🌐 **Web Dashboard:** [http://localhost:8000](http://localhost:8000)
- 📖 **Interactive Swagger Documentation:** [http://localhost:8000/docs](http://localhost:8000/docs)
- 🤖 **AI Assistant Interface:** Open the Web Dashboard and click **🤖 AI Assistant** or **⚡ What-If Sim** tabs.

---

## 🧪 Comprehensive Testing Suite

GeoMind AI includes automated test coverage across classical ML, AI tools, SHAP explainers, LangGraph workflows, scenarios, and cloud endpoints:

```bash
# Run the complete test suite (57 unit and integration tests)
python -m pytest tests/

# Run the quantitative 30-prompt LangGraph & grounding benchmark
python tests/benchmark_ai_eval.py

# Run the 100-concurrent-request async API load benchmark
python tests/benchmark_api_load.py

# Run the standalone end-to-end verification script (13/13 checks)
python tests/test_full_system.py
```

---

## 🐳 Docker, Render & Cloud Run Deployment

GeoMind AI is containerized (`Dockerfile`) and supports both zero-cost **Render Blueprint (`render.yaml`)** and **Google Cloud Run** deployments:

### 1. Live Production Endpoints
- **Frontend SPA (Firebase Hosting):** `https://geomind---ai.web.app`
- **Backend REST API (Render Docker):** `https://geomind-ai-rh57.onrender.com`
- **Swagger / OpenAPI Docs:** `https://geomind-ai-rh57.onrender.com/docs`

### 2. Deploy via Render Blueprint (`render.yaml`, Free Tier)
1. Push to `main` (includes `Dockerfile` and `render.yaml`).
2. In Render Dashboard → **New +** → **Blueprint** → select `nittasamith1/geomind-ai`.
3. Supply `GEMINI_API_KEY` when prompted (`sync: false`) and click **Apply**.

### 3. Build and Run Container Locally
```bash
docker build -t geomind-ai:latest .
docker run -p 8080:8080 -e PORT=8080 -e GEMINI_API_KEY="your-api-key" geomind-ai:latest
```

### 4. Deploy to Google Cloud Run + Firebase Hosting
```bash
gcloud auth login
gcloud config set project geomind---ai
gcloud builds submit --tag gcr.io/geomind---ai/geomind-api:latest
gcloud run deploy geomind-api \
  --image gcr.io/geomind---ai/geomind-api:latest \
  --platform managed \
  --region us-central1 \
  --allow-unauthenticated \
  --set-env-vars ENVIRONMENT=production,PORT=8080,LLM_MODEL=gemini-3.5-flash-lite

firebase deploy --only hosting --project geomind---ai
```

---

## 💼 AI / ML Engineer Resume Highlights

Key accomplishments and technologies demonstrated in GeoMind AI:

> - **Architected & Deployed an End-to-End AI Traffic Intelligence Platform (GeoMind AI)** combining Gradient Boosted Trees ($R^2 = 0.9570$, $\text{MAE} = 243.22$ veh/hr), Explainable AI, and Google Gemini LLMs over 48,000 observations.
> - **Engineered 53 Contextual Features** (cyclical trigonometric temporal encodings, rush-hour regimes, meteorological friction indices) enabling accurate highway traffic forecasts without assuming real-time sensor volume inputs.
> - **Implemented Transparent Explainable AI (XAI) using SHAP TreeExplainer**, decomposing individual tree ensemble predictions into mathematically exact additive Shapley attributions ($\sum \phi_i$) and positive/negative traffic drivers.
> - **Orchestrated Agentic Workflows with LangGraph (`StateGraph`) and LangChain**, designing conditional cyclic state machines that dynamically route user queries across prediction, comparison, SHAP explainability, and analytics tools.
> - **Built a Counterfactual What-If Scenario Simulator**, evaluating differential capacity utilization and microclimate impacts between multi-variable commuter scenarios.
> - **Deployed Production Microservices on Render (Docker) & Firebase Hosting**, configuring `Dockerfile`/`render.yaml`, GitHub Actions CI, `slowapi` rate limiting, `/health` circuit-breaker telemetry, and zero-crash offline resilience.

---

## 📁 Repository Directory Structure

```text
GeoMind/
├── .github/workflows/ci.yml        # GitHub Actions CI: Ruff lint + Pytest + AI eval
├── ai/                             # Generative AI, LangGraph, SHAP & Simulator Package
│   ├── assistant.py                # TrafficAssistant service entrypoint
│   ├── intent.py                   # Intent classifier & temporal/weather parser
│   ├── llm.py                      # GeminiChatModel with fallback & offline mode
│   ├── prompts.py                  # Grounding system prompt & LangChain templates
│   ├── reporter.py                 # Executive AI telemetry reporting engine
│   ├── shap_explainer.py           # SHAP TreeExplainer & semantic feature grouping
│   ├── simulator.py                # Counterfactual What-If scenario simulator
│   ├── tools.py                    # Deterministic ML, SHAP & Firestore tools
│   └── workflow.py                 # LangGraph StateGraph nodes & routing
├── api/                            # Modular FastAPI Backend
│   ├── core/
│   │   ├── config.py               # Centralized environment Settings
│   │   ├── exceptions.py           # Global sanitized ErrorResponse handlers
│   │   ├── security.py             # Security headers, Limiter, X-API-Key, path guards
│   │   └── telemetry.py            # Thread-safe session metrics & RSS memory
│   ├── routes/
│   │   ├── ai_routes.py            # /ai/* routes (chat, explain, scenario, report, status)
│   │   ├── ml_routes.py            # /predict, /predict/compare
│   │   ├── monitoring_routes.py    # /health, /metrics, /models, /analytics
│   │   └── storage_routes.py       # /firebase/status, /storage/*
│   ├── firestore_client.py         # Cloud Firestore & atomic JSON telemetry mirror
│   ├── main.py                     # FastAPI app factory, CORS & static asset mounts
│   ├── prediction.py               # Preprocessor/model loading & inference engine
│   ├── schemas.py                  # Canonical Pydantic v2 request/response contracts
│   └── storage_client.py           # Firebase Storage sync, CSV export & safe downloads
├── data/                           # Dataset & bounded local telemetry cache
├── docs/                           # Engineering & ML Documentation Suite
│   ├── architecture.md             # System layering, concurrency & request sequence diagram
│   ├── api-documentation.md        # REST endpoint contracts, rate limits & errors
│   ├── database-design.md          # Firestore schema, mirror atomicity & storage hierarchy
│   ├── security.md                 # Security controls, XSS, traversal & storage rules
│   ├── deployment.md               # Render, Docker Compose, Cloud Run & Firebase guides
│   ├── testing.md                  # Test suite coverage & benchmark commands
│   ├── development-guide.md        # Local setup, retraining & frontend module workflow
│   ├── FIREBASE_DEPLOYMENT.md      # Firebase setup reference
│   └── 01..07_*.md                 # Problem, dataset, EDA, features & ML/AI experiments
├── frontend/                       # Modular Static SPA (Firebase Hosting)
│   ├── css/styles.css              # Design tokens, glassmorphic styles & responsive layout
│   ├── js/                         # Modular ES modules (api, markdown, predict, shap, etc.)
│   └── index.html                  # Semantic multi-tab shell (zero inline handlers)
├── models/                         # Serialized Model Artifacts & Preprocessor
├── notebooks/                      # Exploratory & training Jupyter notebooks
├── src/                            # Classical ML ingestion, feature & training pipeline
├── tests/                          # Automated Unit, Security, Integration & Load Suites
├── .editorconfig                   # Cross-editor formatting defaults
├── .env.example                    # Environment variable template (no secrets)
├── .gitattributes                  # Linguist language normalization for Python
├── CONTRIBUTING.md                 # Contribution & code quality guidelines
├── docker-compose.yml              # Containerized local stack with healthcheck
├── Dockerfile                      # Production container definition
├── firebase.json                   # Firebase Hosting & security headers config
├── LICENSE                         # MIT License
├── main.py                         # Local launcher with automatic port fallback
├── pyproject.toml                  # Ruff, Pytest & MyPy configuration
├── render.yaml                     # Render Blueprint for free-tier Docker deployment
├── requirements.txt                # Production dependencies
├── requirements-dev.txt            # Development, lint & test dependencies
├── run_pipeline.py                 # End-to-end ML training pipeline runner
├── storage.rules                   # Least-privilege Firebase Storage security rules
└── README.md                       # Project overview & quick start guide
```

---

## ⚠️ Known Limitations & Future Improvements

### Known Limitations
- **Single-Corridor Generalization:** Models are trained on UCI Metro Interstate I-94 westbound telemetry; transferring to other cities requires retraining (`run_pipeline.py`) on local sensor corridors.
- **Public Demo Storage Actions:** When `ADMIN_API_KEY` is unset, mutating `/storage/*` routes stay accessible under `slowapi` rate limits so recruiters can test live UI features; set `ADMIN_API_KEY` in production for strict key-based authorization.
- **Free-Tier Cold Start:** Render's free container sleeps after inactivity (~20–40s wake-up on the first request).

### Future Improvements
- Multi-corridor spatial graph support across multiple highway sensors.
- Streaming SSE token responses in `/ai/chat` for sub-second first-token feedback.
- Automated model drift detection on Firestore telemetry distributions.

---

## 🤝 Contributing

Contributions are welcome! Please review [CONTRIBUTING.md](CONTRIBUTING.md) before submitting a pull request.

---

## 📚 Technical Documentation Index

### Software Architecture & Operations
- [System Architecture & Concurrency](docs/architecture.md)
- [API Contracts & Rate Limits](docs/api-documentation.md)
- [Database & Cloud Storage Design](docs/database-design.md)
- [Security Architecture & Controls](docs/security.md)
- [Testing & Benchmarks Guide](docs/testing.md)
- [Deployment Guide (Render / Cloud Run / Firebase)](docs/deployment.md)
- [Developer Guide](docs/development-guide.md)

### ML & Experimentation Reports
- [01 — Problem Formulation](docs/01_problem.md)
- [02 — Dataset & Schema](docs/02_dataset.md)
- [03 — Exploratory Data Analysis](docs/03_eda.md)
- [04 — Feature Engineering](docs/04_feature_engineering.md)
- [05 — Baseline Experiments](docs/05_baseline_experiments.md)
- [06 — Classical ML Leaderboard](docs/06_ml_experiments.md)
- [07 — AI Architecture (LangGraph, Gemini, SHAP & Simulator)](docs/07_ai_architecture.md)
- [Firebase & Cloud Run Deployment Reference](docs/FIREBASE_DEPLOYMENT.md)

---

## 📄 License

This project is licensed under the MIT License. See [LICENSE](LICENSE) for details.

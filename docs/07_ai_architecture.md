# 07 — AI Architecture, LangGraph Orchestration & Explainable AI (SHAP)

This document details the Generative AI, Agentic Workflow, Explainable AI (XAI), and Counterfactual Simulation architecture powering **GeoMind AI**.

> **Design Principle — Zero-Hallucination Grounding:** Every numerical traffic forecast, model comparison, telemetry aggregate, and SHAP attribution is computed deterministically by the underlying ML pipeline (`XGBoost`, `RandomForest`, `Ridge`, `shap.TreeExplainer`, and Cloud Firestore telemetry). Google Gemini acts strictly as a natural-language reasoning and synthesis layer over verified outputs.

---

## 1. Intelligence Stack & Explicit Scope Boundaries

| Layer | Technology | Implementation File | Role |
|---|---|---|---|
| **LLM Provider** | Google Gemini (`google-genai` SDK + `gemini-3.5-flash-lite`) | `ai/llm.py` | LangChain `BaseChatModel` wrapper, automatic model fallback, grounded synthesis helpers, and offline fallback |
| **Prompt Engineering** | LangChain `ChatPromptTemplate` | `ai/prompts.py` | System directives, traffic congestion tier rules, anti-hallucination constraints, history formatting |
| **Intent & Parameter Parser** | Deterministic NLP & Regex | `ai/intent.py` | Classifies queries into 5 intents and extracts timestamps (`AM/PM`, `HH:MM`), weather, temperature (`°C`/`K`), and models |
| **ML Function Calling** | Callable Tool Functions | `ai/tools.py` | Wraps `api.prediction.predict()`, multi-model comparison, SHAP attributions, and Firestore telemetry aggregation |
| **Agentic Orchestration** | LangGraph `StateGraph` | `ai/workflow.py` | Conditional routing and chained execution (`predict -> explain -> respond`) |
| **Explainable AI (XAI)** | SHAP `TreeExplainer` | `ai/shap_explainer.py` | Exact additive Shapley attributions over 53 engineered features grouped into human-readable concepts |
| **Counterfactual Simulator** | Differential ML Evaluation | `ai/simulator.py` | Side-by-side Scenario A vs. Scenario B forecasting, delta computation, and Gemini comparative recommendation |
| **Executive Reporting** | Telemetry Analytics + Gemini | `ai/reporter.py` | Summarizes live prediction telemetry into executive corridor briefings and transit directives |

**Explicit Architectural Exclusions:** To keep latency low ($< 2$ ms ML inference) and infrastructure lean without redundant retrieval complexity, GeoMind AI intentionally excludes RAG pipelines, ChromaDB/FAISS vector databases, embeddings, multi-agent swarms, and LLM fine-tuning.

---

## 2. LangGraph `StateGraph` Workflow

All natural-language chat queries (`POST /ai/chat`) flow through the compiled LangGraph workflow in `ai/workflow.py`:

```mermaid
flowchart LR
    Start([User Query]) --> Router[IntentRouterNode]
    Router -->|PREDICTION| Predict[PredictionNode]
    Predict --> Explain[ExplanationNode]
    Explain --> Respond[ResponseNode + Gemini]

    Router -->|EXPLANATION| Explain
    Router -->|COMPARISON| Compare[ComparisonNode] --> Respond
    Router -->|ANALYTICS| Analytics[AnalyticsNode] --> Respond
    Router -->|GENERAL_QA| Respond

    Respond --> End([Grounded Response + Tool Telemetry])
```

### Shared State (`TrafficWorkflowState`)
Defined in `ai/workflow.py` (`TypedDict`):
- **Inputs:** `user_query`, `history`
- **Routing:** `intent`, `params`
- **Tool Outputs:** `prediction_data`, `shap_data`, `comparison_data`, `analytics_data`, `tool_executed`
- **Synthesis Metadata:** `final_response`, `model_used`, `used_live_gemini`, `latency_ms`, `status`

### Automatic Forecast + SHAP Chaining
When the user asks for a forecast (e.g., *"Predict traffic tomorrow at 8 AM with rain"*):
1. `intent_router_node` classifies `intent="prediction"` and extracts normalized parameters (`date_time`, `temp`, `weather_main`, `rain_1h`, `snow_1h`, `clouds_all`, `model_type`).
2. `prediction_node` runs `execute_traffic_prediction(...)` on the production XGBoost pipeline.
3. The graph unconditionally chains `predict -> explain` so `explanation_node` immediately computes SHAP drivers on that exact forecasted observation.
4. `response_node` builds a verified markdown metrics card and invokes `asynthesize_with_gemini(...)` to append grounded **Gemini AI Insights & Recommendation** without risking double LLM calls.

---

## 3. Google Gemini Provider & Dual-Mode Resilience

Implemented in `ai/llm.py` via `GeminiChatModel(BaseChatModel)`:

- **Environment Discovery:** Reads `GEMINI_API_KEY` (or `GOOGLE_API_KEY`) and optional `LLM_MODEL` (default `gemini-3.5-flash-lite`) via `python-dotenv`.
- **Automatic Model Fallback:** If a configured model returns `404 / NOT_FOUND`, `_call_gemini_raw` automatically steps through `FALLBACK_MODELS` (`gemini-3.5-flash-lite`, `gemini-3.5-flash`, `gemini-flash-lite-latest`, `gemini-flash-latest`).
- **LangChain Async Contract Compatibility:** Implements `_generate(self, messages, stop=None, run_manager=None, **kwargs)` so both `chain.invoke()` and `await chain.ainvoke()` execute cleanly.
- **Zero-Crash Offline Fallback:** If no API key is configured or outbound network access is restricted (such as isolated CI/sandbox containers), the system never crashes—it logs the condition and serves deterministic domain intelligence while preserving all ML, SHAP, Simulator, and Telemetry computations.

---

## 4. Explainable AI (`shap.TreeExplainer`)

Implemented in `ai/shap_explainer.py`:

1. **Exact Preprocessing Alignment:** Passes raw observations through `engineer_features(..., is_training=False)` and `pred._pipeline.transform(df_feat[num_cols + cat_cols])`, yielding the exact 53-dimensional vector scored by `models/ml/xgboost.joblib`.
2. **Additive Shapley Decomposition:**
   $$\hat{y} = \phi_0 + \sum_{i=1}^{53} \phi_i(\mathbf{x})$$
   where $\phi_0 \approx 3,265.0\text{ veh/hr}$ is the expected training corridor baseline.
3. **Semantic Feature Grouping:** Sparse and cyclical features (e.g., `sin_hour` + `cos_hour` $\to$ *Time Diurnal Cycle*; `sin_dow` + `cos_dow` $\to$ *Weekly Commute Cycle*; `weather_main_*` $\to$ *Weather: Category*) are aggregated cleanly before ranking top positive (volume amplifiers) and negative (volume reducers) drivers.
4. **Grounded Interpretation:** When invoked standalone (`POST /ai/explain`), Gemini synthesizes a concise 2-sentence interpretation strictly constrained to the exact SHAP numbers.

---

## 5. What-If Scenario Simulator & Executive Reporting

- **What-If Scenario Simulator (`ai/simulator.py`, `POST /ai/scenario`):**
  - Accepts `ScenarioDefinition` for `scenario_a` and `scenario_b`.
  - Runs independent ML inference for both scenarios, computes `volume_delta_veh_hr`, `percent_change`, `capacity_shift_pct`, and `level_transition` (e.g., `Very High -> High`), and appends a Gemini comparative transit recommendation.
- **Executive Intelligence Reports (`ai/reporter.py`, `GET /ai/report`):**
  - Aggregates recent records from Cloud Firestore (`api/firestore_client.py`) or `data/telemetry_predictions.json` via `execute_traffic_analytics(limit=200)`.
  - Produces structured corridor metrics, congestion tier breakdowns, operational directives, and a Gemini executive briefing.

---

## 6. Automated Verification Coverage

All AI modules are covered by dedicated test suites under `tests/`:

| Test Suite | Coverage |
|---|---|
| `tests/test_ai_assistant.py` | Prompt templates, conversation history formatting, `GeminiChatModel` LangChain `invoke` compatibility, `/ai/status` and `/ai/chat` endpoints |
| `tests/test_ai_tools.py` | ML prediction normalization, 3-model comparison tool, Firestore telemetry analytics, intent classification & temperature/time regex extraction |
| `tests/test_shap.py` | `TreeExplainer` initialization, strict additivity check, local positive/negative drivers, `/ai/explain` endpoint |
| `tests/test_workflow.py` | LangGraph `StateGraph` compilation, `predict -> explain -> respond` chaining, comparison/analytics/QA routes |
| `tests/test_scenario_and_reports.py` | Counterfactual scenario simulation deltas, executive report compilation, `/ai/scenario` and `/ai/report` endpoints |
| `tests/test_full_system.py` | Full 13-stage end-to-end integration test across Classical ML, Cloud Storage, Firestore analytics, and all 5 AI capabilities |
| `tests/benchmark_ai_eval.py` | 30-prompt LangGraph intent accuracy (`100.0%`) and anti-hallucination grounding (`100.0%`) evaluation suite |
| `tests/benchmark_api_load.py` | 100-concurrent-request async load and p50/p95/p99 latency benchmark (`POST /predict` & `POST /ai/explain`) |

---

## 7. Live Production Deployment

- **Frontend (Firebase Hosting):** `https://geomind---ai.web.app`
- **Backend API (Render Docker Free Tier):** `https://geomind-ai-rh57.onrender.com` ([Swagger Docs](https://geomind-ai-rh57.onrender.com/docs))
- **Runtime Alignment:** Production dependencies pin `xgboost>=3.1.0`, `scikit-learn>=1.8.0`, and `shap>=0.50.0` so XGBoost 3.x serialized `base_score` vectors and SHAP `TreeExplainer` base expectations unpickle identically in Docker and CI environments (`5,581.4 veh/hr` = `3,265.0` baseline + `2,316.4` SHAP shift).

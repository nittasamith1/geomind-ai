# Testing & Verification Guide

GeoMind AI maintains automated verification across classical ML pipelines, LangGraph routing, SHAP mathematical additivity, API contracts, security hardening, and concurrent throughput.

---

## 1. Test Suites Inventory (`tests/`)

| Test File | Scope |
|---|---|
| `tests/test_features.py` | Temporal cyclical encodings, binary indicators, inference without `traffic_volume` |
| `tests/test_preprocessing.py` | `ColumnTransformer` fit/transform shapes, NaN absence, target isolation |
| `tests/test_prediction.py` | `/health`, `/models`, `/predict` (`xgboost`, `random_forest`, `ridge_regression`), input bounds (`422`), OpenAPI schema |
| `tests/test_ai_assistant.py` | Prompt templates, conversation history, `GeminiChatModel` LangChain contract, `/ai/chat`, `/ai/status` |
| `tests/test_ai_tools.py` | Parameter normalization, prediction/comparison/analytics tools, intent classification |
| `tests/test_shap.py` | SHAP `TreeExplainer` initialization, additive decomposition (`base + net_delta ≈ predicted`), `/ai/explain` |
| `tests/test_workflow.py` | LangGraph `StateGraph` compilation, `predict -> explain -> respond` chaining, conditional routing |
| `tests/test_scenario_and_reports.py` | What-If scenario comparisons, executive traffic reports, `/ai/scenario`, `/ai/report` |
| `tests/test_security_and_contracts.py` | Security headers, path traversal rejection, `X-API-Key` enforcement, sanitized 500 envelopes, modular static assets (`/css`, `/js`), thread-safe atomic telemetry |
| `tests/test_full_system.py` | 13-stage end-to-end integration verification (ML + Cloud Storage + Firestore + AI) with clean state restoration |
| `tests/benchmark_ai_eval.py` | 30-prompt LangGraph intent accuracy & anti-hallucination grounding benchmark |
| `tests/benchmark_api_load.py` | 100-concurrent-request async ASGI load benchmark (`POST /predict` & `POST /ai/explain`) |

---

## 2. Running Checks Locally

```bash
# 1. Code linting (Ruff)
ruff check api ai src tests main.py run_pipeline.py

# 2. Full unit, integration, and security test suite
python -m pytest tests/ -v

# 3. Quantitative LangGraph intent & anti-hallucination benchmark
python tests/benchmark_ai_eval.py

# 4. Async API concurrency & p50/p95/p99 load benchmark
python tests/benchmark_api_load.py
```

### Offline CI Execution Mode
GitHub Actions runs the entire test suite and 30-prompt AI benchmark with `GEMINI_API_KEY=""` and `ENVIRONMENT=test`. All tests are engineered to verify exact ML/SHAP/LangGraph behavior deterministically without requiring live network secrets.

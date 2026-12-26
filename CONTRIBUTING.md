# Contributing to GeoMind AI

Thank you for contributing to **GeoMind AI**. To keep the repository clean, deterministic, and production-ready, please follow these engineering guidelines.

---

## Development Workflow

1. **Fork & Branch:** Create a focused branch from `main` (e.g., `feat/add-weather-alert` or `fix/shap-timeout`).
2. **Environment Setup:**
   ```bash
   python -m venv .venv
   source .venv/bin/activate   # or .venv\Scripts\activate on Windows
   pip install -r requirements-dev.txt
   cp .env.example .env
   ```
3. **Code Quality Checks (Required Before Commit):**
   ```bash
   ruff check api ai src tests main.py run_pipeline.py
   python -m pytest tests/ -v
   python tests/benchmark_ai_eval.py
   ```
4. **Pull Requests:** Describe *what* changed and *why*, note any API schema or environment variable changes, and verify CI passes.

---

## Engineering Standards

- **Zero Secrets in Git:** Never commit `.env`, Firebase service accounts (`*firebase-adminsdk*.json`), or API keys.
- **Deterministic ML Grounding:** All numerical forecasts must come from `api/prediction.py` / `ai/tools.py` — never allow the LLM to invent traffic figures.
- **Security Hygiene:**
  - Escape untrusted strings with `escapeHtml()` in [frontend/js/markdown.js](frontend/js/markdown.js) before setting `innerHTML`.
  - Use `validate_safe_subpath()` from [api/core/security.py](api/core/security.py) for any filesystem path resolution.
  - Keep blocking ML/SHAP/network work off the FastAPI event loop via `asyncio.to_thread`.
- **Modularity:** Place settings/security/exceptions in `api/core/`, HTTP routes in `api/routes/`, schemas in `api/schemas.py`, and frontend UI logic inside dedicated `frontend/js/*.js` modules.

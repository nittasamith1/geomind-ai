# Developer Guide

## 1. Local Setup

```bash
git clone https://github.com/nittasamith1/geomind-ai.git
cd geomind-ai
python -m venv .venv
source .venv/bin/activate       # Windows: .venv\Scripts\Activate.ps1
pip install -r requirements-dev.txt
cp .env.example .env
```

Start the API + modular dashboard locally:
```bash
python main.py
```
`main.py` checks whether the configured `PORT` (default `8000`) is bindable and falls back automatically if a Windows socket reservation blocks the port.

---

## 2. Retraining Classical ML Models

To regenerate `data/processed/*.csv`, `models/preprocessor.joblib`, and all three model binaries (`xgboost.joblib`, `random_forest.joblib`, `ridge_regression.joblib`):
```bash
python run_pipeline.py
```

---

## 3. Frontend Modular Structure (`frontend/`)

- `frontend/index.html`: Semantic tab panels (`Predict`, `Compare`, `Analytics`, `What-If Sim`, `AI Assistant`) — no inline JS handlers.
- `frontend/css/styles.css`: CSS custom properties, glassmorphic cards, responsive breakpoints.
- `frontend/js/app.js`: Entrypoint that attaches DOM event listeners cleanly.
- `frontend/js/markdown.js`: Shared `escapeHtml()` and `formatMarkdownToHtml()` utility.
- `frontend/js/api.js`: Automatic Render/localhost API resolution and `/health` heartbeat monitor.

Because `api/main.py` mounts `/css` and `/js`, changes in `frontend/` take effect immediately on local page reload with zero frontend build step.

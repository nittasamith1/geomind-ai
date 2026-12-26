# Deployment & Operations Guide

GeoMind AI runs as two decoupled tiers:
1. **Static Frontend SPA (`frontend/`)** served globally on **Firebase Hosting**.
2. **Dockerized FastAPI Backend (`Dockerfile`)** deployed on **Render Free Tier** (`render.yaml`) or **Google Cloud Run**.

---

## 1. Local Docker & Docker Compose

```bash
# Copy environment template and optionally add GEMINI_API_KEY
cp .env.example .env

# Build and start containerized API on http://localhost:8080
docker compose up --build
```

The container exposes `/health` for readiness probing and runs Uvicorn bound to `0.0.0.0:${PORT}`.

---

## 2. Production Render Blueprint (`render.yaml`)

`render.yaml` declares the production Docker web service:
- **Runtime:** Docker (`./Dockerfile`)
- **Health Check Path:** `/health`
- **Secrets (`sync: false`):** `GEMINI_API_KEY`, optional `ADMIN_API_KEY`
- **CORS Allowlist:** `https://geomind---ai.web.app,https://geomind---ai.firebaseapp.com,http://localhost:8080,http://127.0.0.1:8080,http://localhost:8000,http://127.0.0.1:8000`

---

## 3. Google Cloud Run Deployment

```bash
gcloud config set project geomind---ai
gcloud builds submit --tag gcr.io/geomind---ai/geomind-api:latest
gcloud run deploy geomind-api \
  --image gcr.io/geomind---ai/geomind-api:latest \
  --platform managed \
  --region us-central1 \
  --allow-unauthenticated \
  --set-env-vars ENVIRONMENT=production,PORT=8080,LLM_MODEL=gemini-3.5-flash-lite
```

---

## 4. Firebase Hosting & Storage Rules

```bash
# Deploy static modular SPA (frontend/index.html, css/, js/)
firebase deploy --only hosting --project geomind---ai

# Deploy updated least-privilege storage rules (when explicitly updating Firebase rules)
firebase deploy --only storage --project geomind---ai
```

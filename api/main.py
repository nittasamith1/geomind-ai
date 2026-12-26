"""
GeoMind AI — FastAPI Application Entrypoint & Middleware Assembly.
"""

import sys
from contextlib import asynccontextmanager
from pathlib import Path

import uvicorn
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from api.core.config import get_settings
from api.core.exceptions import register_exception_handlers
from api.core.security import SecurityHeadersMiddleware, limiter
from api.prediction import load_all_models
from api.routes import ai_router, ml_router, monitoring_router, storage_router
from src.logger import logger

settings = get_settings()
APP_VERSION = settings.app_version
ENVIRONMENT = settings.environment
HOST = settings.host
PORT = settings.port


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info(f"GeoMind API v{settings.app_version} starting (env={settings.environment})...")
    status_map = load_all_models()
    for name, ok in status_map.items():
        logger.info(f"  {'OK' if ok else 'FAIL'}: {name}")
    logger.info("GeoMind API ready.")
    yield
    logger.info("GeoMind API shutting down.")


app = FastAPI(
    title="GeoMind — Traffic Forecasting API",
    description=(
        "Classical ML traffic volume prediction, SHAP Explainable AI, and "
        "LangGraph + Gemini urban traffic intelligence API."
    ),
    version=settings.app_version,
    lifespan=lifespan,
)

# Rate limiting & global exception handling
app.state.limiter = limiter
register_exception_handlers(app)

# Security & CORS middleware
app.add_middleware(SecurityHeadersMiddleware)
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Content-Type", "Accept", "X-API-Key"],
)

# Modular route registration
app.include_router(monitoring_router)
app.include_router(ml_router)
app.include_router(storage_router)
app.include_router(ai_router)

# Serve modular frontend static assets and SPA root
frontend_dir = BASE_DIR / "frontend"
if (frontend_dir / "css").exists():
    app.mount("/css", StaticFiles(directory=str(frontend_dir / "css")), name="css")
if (frontend_dir / "js").exists():
    app.mount("/js", StaticFiles(directory=str(frontend_dir / "js")), name="js")
if frontend_dir.exists():
    app.mount("/static", StaticFiles(directory=str(frontend_dir)), name="static")


@app.get("/", tags=["Root"])
async def root():
    index = frontend_dir / "index.html"
    if index.exists():
        return FileResponse(str(index))
    return {"project": "GeoMind", "version": settings.app_version, "docs": "/docs"}


if __name__ == "__main__":
    uvicorn.run("api.main:app", host=settings.host, port=settings.port, reload=False)

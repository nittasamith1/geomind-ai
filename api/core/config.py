"""
Centralized application configuration for GeoMind AI.
"""

import os
from dataclasses import dataclass
from pathlib import Path
from typing import List

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent.parent
load_dotenv(BASE_DIR / ".env")

APP_VERSION = "5.0.0"


def _parse_cors_origins(raw: str) -> List[str]:
    origins = [o.strip() for o in raw.split(",") if o.strip()]
    return origins if origins else ["*"]


@dataclass(frozen=True)
class Settings:
    """Typed runtime configuration resolved from environment variables."""

    app_version: str
    environment: str
    host: str
    port: int
    log_level: str
    cors_origins: List[str]
    gcp_project_id: str
    firebase_project_id: str
    firebase_storage_bucket: str
    firestore_collection: str
    llm_model: str
    admin_api_key: str

    @property
    def is_production(self) -> bool:
        return self.environment.lower() == "production"


def get_settings() -> Settings:
    """Build current Settings snapshot from environment variables."""
    default_env = "development" if os.name == "nt" else "production"
    gcp_proj = os.getenv("GCP_PROJECT_ID") or os.getenv("FIREBASE_PROJECT_ID") or "geomind---ai"
    fb_proj = os.getenv("FIREBASE_PROJECT_ID") or gcp_proj
    bucket = (
        os.getenv("FIREBASE_STORAGE_BUCKET")
        or os.getenv("GCP_STORAGE_BUCKET")
        or "geomind---ai.firebasestorage.app"
    )
    return Settings(
        app_version=APP_VERSION,
        environment=os.getenv("ENVIRONMENT", default_env),
        host=os.getenv("HOST", "127.0.0.1"),
        port=int(os.getenv("PORT", "8000")),
        log_level=os.getenv("LOG_LEVEL", "INFO").upper(),
        cors_origins=_parse_cors_origins(os.getenv("CORS_ORIGINS", "")),
        gcp_project_id=gcp_proj,
        firebase_project_id=fb_proj,
        firebase_storage_bucket=bucket,
        firestore_collection=os.getenv("FIRESTORE_COLLECTION", "predictions"),
        llm_model=os.getenv("LLM_MODEL", "gemini-3.5-flash-lite"),
        admin_api_key=os.getenv("ADMIN_API_KEY", "").strip(),
    )

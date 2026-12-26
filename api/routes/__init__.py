"""
Modular FastAPI routers for GeoMind AI.
"""

from api.routes.ai_routes import router as ai_router
from api.routes.ml_routes import router as ml_router
from api.routes.monitoring_routes import router as monitoring_router
from api.routes.storage_routes import router as storage_router

__all__ = ["ai_router", "ml_router", "monitoring_router", "storage_router"]

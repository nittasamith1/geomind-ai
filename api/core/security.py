"""
Security utilities, HTTP response hardening middleware, rate limiting, and path guards.
"""

import hmac
import os
from pathlib import Path
from typing import Optional

from fastapi import Header, HTTPException, Request, Response, status
from slowapi import Limiter
from slowapi.util import get_remote_address
from starlette.middleware.base import BaseHTTPMiddleware

limiter = Limiter(key_func=get_remote_address)


class SecurityHeadersMiddleware(BaseHTTPMiddleware):
    """Attach standard browser and transport security headers to every HTTP response."""

    async def dispatch(self, request: Request, call_next) -> Response:
        response = await call_next(request)
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("X-Frame-Options", "DENY")
        response.headers.setdefault("Referrer-Policy", "strict-origin-when-cross-origin")
        response.headers.setdefault("Permissions-Policy", "camera=(), microphone=(), geolocation=()")
        return response


def require_admin_api_key(
    x_api_key: Optional[str] = Header(default=None, alias="X-API-Key"),
) -> None:
    """
    Protect administrative storage mutation endpoints when ADMIN_API_KEY is configured.
    If ADMIN_API_KEY is not set, falls back to rate-limited public demo access.
    """
    configured_key = os.getenv("ADMIN_API_KEY", "").strip()
    if not configured_key:
        return

    if not x_api_key:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing X-API-Key header for administrative storage action.",
        )

    if not hmac.compare_digest(x_api_key.strip(), configured_key):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Invalid X-API-Key credential.",
        )


def validate_safe_subpath(root: Path, raw_path: str) -> Path:
    """
    Resolve raw_path safely inside root, rejecting null bytes and traversal segments.
    Raises ValueError if the resolved path escapes root.
    """
    if not raw_path or "\x00" in raw_path:
        raise ValueError("Invalid storage artifact path.")

    cleaned = raw_path.replace("\\", "/").lstrip("/")
    if not cleaned:
        raise ValueError("Empty storage artifact path.")

    parts = [part for part in cleaned.split("/") if part]
    if any(part in (".", "..") for part in parts):
        raise ValueError("Path traversal segments are not permitted.")

    root_resolved = root.resolve()
    candidate = (root_resolved / Path(*parts)).resolve()
    if not candidate.is_relative_to(root_resolved):
        raise ValueError("Resolved path escapes the allowed storage root.")

    return candidate

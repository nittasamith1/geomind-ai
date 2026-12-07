"""
GeoMind Application Entrypoint.

Allows running the API using any of:
    python main.py
    uvicorn api.main:app --host 127.0.0.1 --port 8000 --reload
"""

import os
import socket
import sys
from pathlib import Path
from dotenv import load_dotenv

# Ensure root directory is in sys.path
ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

load_dotenv(ROOT_DIR / ".env")

from api.main import app


def _is_port_available(host: str, port: int) -> bool:
    """Verify whether the given host:port can be bound without permission or conflict errors."""
    probe_host = "127.0.0.1" if host in ("0.0.0.0", "::") else host
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        try:
            s.bind((probe_host, port))
            return True
        except OSError:
            return False


def _select_port(host: str, preferred_port: int) -> int:
    """Return preferred_port if bindable, else select the first free fallback port."""
    candidates = [preferred_port] + [p for p in (8000, 8085, 8500, 8888) if p != preferred_port]
    for candidate in candidates:
        if _is_port_available(host, candidate):
            if candidate != preferred_port:
                print(
                    f"[Notice] Port {preferred_port} is unavailable or reserved by another service; "
                    f"automatically switching to port {candidate}."
                )
            return candidate
    return preferred_port


if __name__ == "__main__":
    import uvicorn

    requested_port = int(os.getenv("PORT", "8000"))
    host = os.getenv("HOST", "127.0.0.1")
    active_port = _select_port(host, requested_port)
    display_host = "localhost" if host in ("0.0.0.0", "127.0.0.1") else host
    print(f"Starting GeoMind AI on http://{display_host}:{active_port}")
    uvicorn.run("api.main:app", host=host, port=active_port, reload=True)

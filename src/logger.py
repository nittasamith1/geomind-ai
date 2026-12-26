import logging
import os
import sys
from datetime import datetime
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
LOG_DIR = BASE_DIR / "logs"

log_level_str = os.getenv("LOG_LEVEL", "INFO").upper()
log_level = getattr(logging, log_level_str, logging.INFO)

logger = logging.getLogger("GeoMind")
logger.setLevel(log_level)

if not logger.handlers:
    formatter = logging.Formatter("[%(asctime)s] %(levelname)s - %(name)s - %(message)s")

    # Console / container stdout handler (12-factor logging)
    stream_handler = logging.StreamHandler(sys.stdout)
    stream_handler.setFormatter(formatter)
    stream_handler.setLevel(log_level)
    logger.addHandler(stream_handler)

    # Optional persistent file logging (disabled during pytest and containers unless opted in)
    enable_file_log = os.getenv("ENABLE_FILE_LOGGING", "false").lower() in ("1", "true", "yes")
    if enable_file_log and "PYTEST_CURRENT_TEST" not in os.environ:
        LOG_DIR.mkdir(parents=True, exist_ok=True)
        log_file = LOG_DIR / f"{datetime.now().strftime('%Y_%m_%d')}.log"
        file_handler = logging.FileHandler(log_file, encoding="utf-8")
        file_handler.setFormatter(formatter)
        file_handler.setLevel(log_level)
        logger.addHandler(file_handler)

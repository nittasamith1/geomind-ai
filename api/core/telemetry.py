"""
Thread-safe in-memory runtime metrics and process memory telemetry.
"""

import os
import threading
import time
from collections import defaultdict
from datetime import datetime, timezone
from typing import Any, Dict, Optional


class SessionMetricsTracker:
    """Thread-safe tracker for served inference counts and latency."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._start_time = time.time()
        self._total_predictions = 0
        self._per_model: Dict[str, int] = defaultdict(int)
        self._inference_ms_total = 0.0
        self._last_predicted_at: Optional[str] = None

    def record_prediction(self, model_name: str, inference_ms: float) -> None:
        with self._lock:
            self._total_predictions += 1
            self._per_model[model_name] += 1
            self._inference_ms_total += inference_ms
            self._last_predicted_at = datetime.now(timezone.utc).isoformat()

    @property
    def uptime_seconds(self) -> float:
        return round(time.time() - self._start_time, 1)

    @property
    def total_predictions(self) -> int:
        with self._lock:
            return self._total_predictions

    def snapshot(self) -> Dict[str, Any]:
        with self._lock:
            n = self._total_predictions
            return {
                "uptime_seconds": round(time.time() - self._start_time, 1),
                "total_predictions_served": n,
                "predictions_per_model": dict(self._per_model),
                "avg_inference_ms": round(self._inference_ms_total / n, 2) if n else 0.0,
                "last_prediction_at": self._last_predicted_at,
            }


metrics_tracker = SessionMetricsTracker()


def get_process_memory_mb() -> Optional[float]:
    """Return current process RSS memory in MB without external dependencies."""
    try:
        if os.name == "nt":
            import ctypes
            from ctypes import wintypes

            class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
                _fields_ = [
                    ("cb", wintypes.DWORD),
                    ("PageFaultCount", wintypes.DWORD),
                    ("PeakWorkingSetSize", ctypes.c_size_t),
                    ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t),
                    ("PeakPagefileUsage", ctypes.c_size_t),
                ]

            kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
            psapi = ctypes.WinDLL("psapi", use_last_error=True)
            kernel32.GetCurrentProcess.restype = wintypes.HANDLE
            psapi.GetProcessMemoryInfo.argtypes = [
                wintypes.HANDLE,
                ctypes.POINTER(PROCESS_MEMORY_COUNTERS),
                wintypes.DWORD,
            ]
            psapi.GetProcessMemoryInfo.restype = wintypes.BOOL

            pmc = PROCESS_MEMORY_COUNTERS()
            pmc.cb = ctypes.sizeof(PROCESS_MEMORY_COUNTERS)
            handle = kernel32.GetCurrentProcess()
            if psapi.GetProcessMemoryInfo(handle, ctypes.byref(pmc), pmc.cb):
                return round(pmc.WorkingSetSize / (1024 * 1024), 1)
        else:
            import resource
            rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            return round(rss / 1024.0, 1)
    except Exception:
        return None

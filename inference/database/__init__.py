"""
inference/database/__init__.py
-------------------------------
Convenience re-exports for the database layer.
"""

from .models import DetectionHistory, init_db, log_detection
from .analytics import (
    get_detection_trends,
    get_method_distribution,
    get_confidence_distribution,
    get_top_generators,
    get_recent_detections,
    get_summary_metrics,
)

__all__ = [
    "DetectionHistory",
    "init_db",
    "log_detection",
    "get_detection_trends",
    "get_method_distribution",
    "get_confidence_distribution",
    "get_top_generators",
    "get_recent_detections",
    "get_summary_metrics",
]

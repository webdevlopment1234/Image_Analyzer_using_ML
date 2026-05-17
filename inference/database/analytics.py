"""
inference/database/analytics.py
---------------------------------
Read-side analytics queries for the SPAI detection history database.

All functions return plain Python objects (dicts, lists, DataFrames) so they
can be handed directly to Gradio components.
"""

from __future__ import annotations

import logging
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Tuple

logger = logging.getLogger(__name__)

try:
    import pandas as pd
    _PANDAS_OK = True
except ImportError:
    _PANDAS_OK = False
    logger.warning("[Analytics] pandas not installed. DataFrame functions will return empty frames.")

from .models import DetectionHistory, _get_session_factory, init_db


# ---------------------------------------------------------------------------
# Internal helper
# ---------------------------------------------------------------------------

def _session():
    """Return a new DB session. Initialises tables if needed."""
    init_db()
    return _get_session_factory()()


# ---------------------------------------------------------------------------
# Public query functions
# ---------------------------------------------------------------------------

def get_summary_metrics() -> Dict[str, Any]:
    """
    Return four headline KPIs for the Analytics Dashboard metric row.

    Returns
    -------
    dict with keys:
        total_detections   : int
        ai_detection_rate  : float  (0-100 %)
        avg_confidence     : float  (0-100 %)
        most_common_method : str
    """
    try:
        with _session() as session:
            rows = session.query(DetectionHistory).all()
            if not rows:
                return {
                    "total_detections": 0,
                    "ai_detection_rate": 0.0,
                    "avg_confidence": 0.0,
                    "most_common_method": "N/A",
                }

            total = len(rows)
            synthetic_count = sum(1 for r in rows if r.verdict == "Synthetic")
            valid_conf = [r.confidence for r in rows if r.confidence is not None]
            avg_conf = (sum(valid_conf) / len(valid_conf) * 100) if valid_conf else 0.0

            # Most common method
            from collections import Counter
            method_counts = Counter(r.method_used for r in rows if r.method_used)
            most_common = method_counts.most_common(1)[0][0] if method_counts else "N/A"

            return {
                "total_detections": total,
                "ai_detection_rate": round(synthetic_count / total * 100, 1),
                "avg_confidence": round(avg_conf, 1),
                "most_common_method": most_common.upper(),
            }
    except Exception as exc:
        logger.error(f"[Analytics] get_summary_metrics failed: {exc}", exc_info=True)
        return {
            "total_detections": 0,
            "ai_detection_rate": 0.0,
            "avg_confidence": 0.0,
            "most_common_method": "N/A",
        }


def get_detection_trends(days: int = 30):
    """
    Return daily detection counts split by verdict for the past ``days`` days.

    Returns
    -------
    pandas.DataFrame with columns: date, Authentic, Synthetic, Inconclusive
    (Or an empty DataFrame if pandas is unavailable.)
    """
    if not _PANDAS_OK:
        return []

    try:
        cutoff = datetime.now(timezone.utc).replace(tzinfo=None) - timedelta(days=days)
        with _session() as session:
            rows = session.query(DetectionHistory).filter(
                DetectionHistory.timestamp >= cutoff
            ).all()

        if not rows:
            return pd.DataFrame(columns=["date", "Authentic", "Synthetic", "Inconclusive"])

        records = [
            {
                "date": r.timestamp.replace(hour=0, minute=0, second=0, microsecond=0),
                "verdict": r.verdict,
            }
            for r in rows
        ]
        df = pd.DataFrame(records)
        pivot = (
            df.groupby(["date", "verdict"])
            .size()
            .unstack(fill_value=0)
            .reset_index()
        )
        pivot.columns.name = None
        # Ensure all verdict columns exist
        for col in ["Authentic", "Synthetic", "Inconclusive"]:
            if col not in pivot.columns:
                pivot[col] = 0
        return pivot[["date", "Authentic", "Synthetic", "Inconclusive"]]

    except Exception as exc:
        logger.error(f"[Analytics] get_detection_trends failed: {exc}", exc_info=True)
        return pd.DataFrame(columns=["date", "Authentic", "Synthetic", "Inconclusive"])


def get_method_distribution() -> Dict[str, float]:
    """
    Return percentage share of each detection method.

    Returns
    -------
    dict: {'C2PA': 25.0, 'EXIF': 40.0, 'SPAI_ML': 35.0, ...}
    """
    try:
        with _session() as session:
            rows = session.query(DetectionHistory.method_used).all()

        if not rows:
            return {}

        from collections import Counter
        counts = Counter(r[0].upper() for r in rows if r[0])
        total = sum(counts.values())
        return {k: round(v / total * 100, 1) for k, v in counts.most_common()}

    except Exception as exc:
        logger.error(f"[Analytics] get_method_distribution failed: {exc}", exc_info=True)
        return {}


def get_confidence_distribution() -> Tuple[List[float], List[int]]:
    """
    Return histogram data for confidence scores.

    Returns
    -------
    Tuple (bin_edges: list[float], counts: list[int])
    with 10 equal-width bins across [0, 1].
    """
    try:
        with _session() as session:
            rows = session.query(DetectionHistory.confidence).all()

        scores = [r[0] for r in rows if r[0] is not None]
        if not scores:
            return ([], [])

        import numpy as np
        counts, edges = np.histogram(scores, bins=10, range=(0.0, 1.0))
        return (edges.tolist(), counts.tolist())

    except Exception as exc:
        logger.error(f"[Analytics] get_confidence_distribution failed: {exc}", exc_info=True)
        return ([], [])


def get_top_generators(limit: int = 5) -> List[Dict[str, Any]]:
    """
    Return the most frequently identified AI generator tools from C2PA metadata.

    Returns
    -------
    List of dicts: [{'generator': str, 'count': int}, ...]
    """
    try:
        with _session() as session:
            rows = session.query(DetectionHistory.c2pa_generator).filter(
                DetectionHistory.c2pa_generator.isnot(None)
            ).all()

        if not rows:
            return []

        from collections import Counter
        counts = Counter(r[0] for r in rows if r[0])
        return [
            {"generator": gen, "count": cnt}
            for gen, cnt in counts.most_common(limit)
        ]

    except Exception as exc:
        logger.error(f"[Analytics] get_top_generators failed: {exc}", exc_info=True)
        return []


def get_recent_detections(limit: int = 20):
    """
    Return the ``limit`` most recent detection records as a DataFrame.

    Returns
    -------
    pandas.DataFrame with columns:
        Time, Filename, Verdict, Confidence (%), Method
    """
    if not _PANDAS_OK:
        return []

    try:
        with _session() as session:
            rows = (
                session.query(DetectionHistory)
                .order_by(DetectionHistory.timestamp.desc())
                .limit(limit)
                .all()
            )

        if not rows:
            return pd.DataFrame(
                columns=["Time", "Filename", "Verdict", "Confidence (%)", "Method"]
            )

        records = [
            {
                "Time": r.timestamp.strftime("%Y-%m-%d %H:%M"),
                "Filename": r.filename or "—",
                "Verdict": r.verdict,
                "Confidence (%)": round(r.confidence * 100, 1),
                "Method": r.method_used.upper() if r.method_used else "—",
            }
            for r in rows
        ]
        return pd.DataFrame(records)

    except Exception as exc:
        logger.error(f"[Analytics] get_recent_detections failed: {exc}", exc_info=True)
        return pd.DataFrame(
            columns=["Time", "Filename", "Verdict", "Confidence (%)", "Method"]
        )

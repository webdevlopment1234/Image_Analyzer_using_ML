"""
inference/database/models.py
-----------------------------
SQLAlchemy 2.0-style ORM schema and write-side helpers for SPAI detection history.

The SQLite database is stored at:
    <inference_dir>/database/spai_history.db

All public write operations are safe to call from background threads.
"""

from __future__ import annotations

import hashlib
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from sqlalchemy import (
    Column,
    DateTime,
    Float,
    Integer,
    String,
    create_engine,
    func,
)
from sqlalchemy.orm import DeclarativeBase, sessionmaker

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Database path – relative to this file's parent directory
# ---------------------------------------------------------------------------
_DB_DIR = Path(__file__).parent
_DB_PATH = _DB_DIR / "spai_history.db"
_DB_URL = f"sqlite:///{_DB_PATH}"


# ---------------------------------------------------------------------------
# SQLAlchemy declarative base (2.0 style)
# ---------------------------------------------------------------------------
class Base(DeclarativeBase):
    pass


class DetectionHistory(Base):
    """
    Persists every image analysis result for trend analysis and audit trails.
    Duplicate images (same SHA-256 hash) are upserted – the timestamp updates
    but a new row is NOT inserted. This keeps the history clean.
    """

    __tablename__ = "detection_history"

    id: int = Column(Integer, primary_key=True, autoincrement=True)
    timestamp: datetime = Column(DateTime, default=func.now(), nullable=False)
    image_hash: str = Column(String(64), nullable=False, unique=True)
    filename: str = Column(String(255), nullable=True)

    # Verdict bucket: 'Authentic' | 'Synthetic' | 'Inconclusive'
    verdict: str = Column(String(20), nullable=False)
    confidence: float = Column(Float, nullable=False)

    # Pipeline method that produced the result
    method_used: str = Column(String(20), nullable=False)

    # Timing
    processing_time_ms: int = Column(Integer, nullable=True)

    # Method-specific optional columns
    c2pa_generator: Optional[str] = Column(String(100), nullable=True)
    exif_camera: Optional[str] = Column(String(100), nullable=True)
    spectral_score: Optional[float] = Column(Float, nullable=True)


# ---------------------------------------------------------------------------
# Engine and session factory (module-level singletons)
# ---------------------------------------------------------------------------
_engine = None
_SessionLocal = None


def _get_engine():
    global _engine
    if _engine is None:
        _DB_DIR.mkdir(parents=True, exist_ok=True)
        _engine = create_engine(
            _DB_URL,
            connect_args={"check_same_thread": False},   # Required for SQLite + threads
            echo=False,
        )
    return _engine


def _get_session_factory():
    global _SessionLocal
    if _SessionLocal is None:
        _SessionLocal = sessionmaker(bind=_get_engine(), expire_on_commit=False)
    return _SessionLocal


# ---------------------------------------------------------------------------
# Table initialisation
# ---------------------------------------------------------------------------
def init_db() -> None:
    """Create all tables if they do not already exist. Safe to call multiple times."""
    try:
        Base.metadata.create_all(_get_engine())
        logger.info(f"[DB] Database initialised at {_DB_PATH}")
    except Exception as exc:
        logger.error(f"[DB] Failed to initialise database: {exc}", exc_info=True)


# ---------------------------------------------------------------------------
# Write helpers
# ---------------------------------------------------------------------------

def _sha256_file(file_path: str) -> str:
    """Return the SHA-256 hex digest of a file's contents."""
    h = hashlib.sha256()
    with open(file_path, "rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _classify_verdict(result_dict: dict) -> str:
    """Map a pipeline result dict to the three canonical verdict buckets."""
    method = result_dict.get("details", {}).get("method", "").lower()
    score = result_dict.get("score", 0.5)
    result_str = result_dict.get("result", "").lower()

    if method == "c2pa":
        return "Synthetic"
    if method == "exif":
        return "Authentic"
    if "error" in method or "skipped" in method:
        return "Inconclusive"
    # Spectral ML
    if score >= 0.5:
        return "Synthetic"
    if score < 0.2:
        return "Authentic"
    return "Inconclusive"


def log_detection(
    result_dict: dict,
    image_path: str,
    processing_time_ms: float = 0.0,
) -> Optional[int]:
    """
    Persist (or upsert) one detection result to the database.

    Parameters
    ----------
    result_dict       : dict returned by ``InferencePipeline.detect()``
    image_path        : absolute or relative path to the analysed image file
    processing_time_ms: wall-clock time for the full pipeline run (milliseconds)

    Returns
    -------
    Database row ID (int) on success, None on failure.
    """
    try:
        image_hash = _sha256_file(image_path)
        filename = Path(image_path).name
        details = result_dict.get("details", {})
        method = details.get("method", "unknown")
        score = float(result_dict.get("score", 0.5))
        verdict = _classify_verdict(result_dict)

        # Optional method-specific fields
        manifest = details.get("manifest", {})
        c2pa_gen: Optional[str] = None
        exif_cam: Optional[str] = None
        spectral_score: Optional[float] = None

        if method == "c2pa":
            # Try to extract the generator tool name from the manifest
            for key in ("generator", "Generator", "software", "Software", "ai_tool"):
                val = manifest.get(key)
                if val and isinstance(val, str):
                    c2pa_gen = val[:100]
                    break

        elif method == "exif":
            cam_parts = []
            for key in ("Image Make", "Image Model", "Make", "Model"):
                val = manifest.get(key)
                if val and isinstance(val, str):
                    cam_parts.append(val.strip())
            if cam_parts:
                exif_cam = " ".join(cam_parts)[:100]

        elif method == "spai_ml":
            spectral_score = score

        SessionLocal = _get_session_factory()
        with SessionLocal() as session:
            existing = session.query(DetectionHistory).filter_by(image_hash=image_hash).first()

            if existing:
                # Upsert – update the re-analysis record
                existing.timestamp = datetime.now(timezone.utc)
                existing.verdict = verdict
                existing.confidence = score
                existing.method_used = method
                existing.processing_time_ms = int(processing_time_ms)
                existing.c2pa_generator = c2pa_gen
                existing.exif_camera = exif_cam
                existing.spectral_score = spectral_score
                session.commit()
                logger.debug(f"[DB] Updated existing record id={existing.id} for hash {image_hash[:8]}…")
                return existing.id
            else:
                record = DetectionHistory(
                    timestamp=datetime.now(timezone.utc),
                    image_hash=image_hash,
                    filename=filename,
                    verdict=verdict,
                    confidence=score,
                    method_used=method,
                    processing_time_ms=int(processing_time_ms),
                    c2pa_generator=c2pa_gen,
                    exif_camera=exif_cam,
                    spectral_score=spectral_score,
                )
                session.add(record)
                session.commit()
                session.refresh(record)
                logger.debug(f"[DB] Inserted new record id={record.id} for '{filename}'")
                return record.id

    except Exception as exc:
        logger.error(f"[DB] log_detection failed: {exc}", exc_info=True)
        return None

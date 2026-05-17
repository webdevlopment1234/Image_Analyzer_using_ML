"""
inference/pipeline.py
----------------------
Cascaded Multi-Stage Inference Pipeline for SPAI.

Detection order (fastest/highest-confidence first):
    1. C2PA cryptographic provenance  → definitive if AI signature found
    2. EXIF hardware signatures        → definitive if authentic camera found
    3. Spectral ML model               → probabilistic fallback

Changes vs. v1
--------------
- Timing wrapper: wall-clock ms recorded per analysis call.
- Async DB logging via ``threading.Thread`` – never blocks the UI.
- XAI integration: ``spectral_explanation`` dict added to the return value
  when method == 'spai_ml'.
"""

from __future__ import annotations

import gc
import logging
import os
import sys
import threading
import time
from typing import Optional
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Project-root path injection (required to import the /spai ML library)
# ---------------------------------------------------------------------------
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.append(PROJECT_ROOT)

from spai.config import get_config
from spai.models import build_cls_model
from spai.utils import find_pretrained_checkpoints, load_pretrained
from spai.data.data_finetune import build_transform

from metadata.c2pa_detector import check_c2pa_provenance
from metadata.exif_detector import check_exif_provenance

# ---------------------------------------------------------------------------
# Optional integrations – import errors are caught so the app still starts
# even if the new dependencies are not yet installed.
# ---------------------------------------------------------------------------
try:
    from xai.spectral_viz import compute_spectral_analysis, generate_explainability_figure
    from xai.forensic_report import build_forensic_report
    _XAI_OK = True
except Exception as _xai_err:
    _XAI_OK = False
    build_forensic_report = None  # type: ignore
    logger.warning(f"[Pipeline] XAI module unavailable: {_xai_err}")

try:
    from database.models import init_db, log_detection
    _DB_OK = True
    # Initialise tables once at import time (no-op if already exist)
    init_db()
except Exception as _db_err:
    _DB_OK = False
    logger.warning(f"[Pipeline] Database module unavailable: {_db_err}")


def serialize_detection_result(result: dict) -> dict:
    """
    Return a JSON-safe copy of a ``detect()`` result.

  PIL figures from spectral XAI are encoded as PNG data-URLs under
    ``spectral_explanation.figure_png_base64``.
    """
    import base64
    import io
    import copy

    out = copy.deepcopy(result)
    spectral = out.get("spectral_explanation") or {}
    figure_path = spectral.pop("figure_path", None)
    figure = spectral.pop("figure", None)
    if figure_path and os.path.isfile(figure_path):
        spectral["figure_path"] = figure_path
    elif figure is not None:
        try:
            buf = io.BytesIO()
            if hasattr(figure, "save"):
                figure.save(buf, format="JPEG", quality=80)
            else:
                Image.fromarray(np.asarray(figure)).save(buf, format="JPEG", quality=80)
            b64 = base64.standard_b64encode(buf.getvalue()).decode("ascii")
            spectral["figure_png_base64"] = f"data:image/jpeg;base64,{b64}"
        except Exception as exc:
            logger.warning(f"[Pipeline] Could not encode XAI figure: {exc}")
    elif figure_path and os.path.isfile(figure_path):
        try:
            with open(figure_path, "rb") as fh:
                b64 = base64.standard_b64encode(fh.read()).decode("ascii")
            spectral["figure_png_base64"] = f"data:image/jpeg;base64,{b64}"
        except Exception as exc:
            logger.warning(f"[Pipeline] Could not encode XAI figure path: {exc}")
    out["spectral_explanation"] = spectral
    return out


# ---------------------------------------------------------------------------
# Pipeline class
# ---------------------------------------------------------------------------

class InferencePipeline:
    """
    Cascaded inference pipeline that combines cryptographic, metadata,
    and spectral ML analysis into a single unified detection result.
    """

    def __init__(
        self,
        cfg_path: str = "../configs/spai.yaml",
        model_path: str = "../weights/spai.pth",
    ):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.cfg_abs = os.path.join(PROJECT_ROOT, cfg_path.lstrip("../"))
        self.model_abs = os.path.join(PROJECT_ROOT, model_path.lstrip("../"))

        self.config = get_config(
            {
                "cfg": self.cfg_abs,
                "batch_size": 1,
                "opts": (),
                "pretrained": self.model_abs,
            }
        )

        self.model = None
        self.transform = build_transform(is_train=False, config=self.config)
        logger.info("InferencePipeline initialised.")

    # ------------------------------------------------------------------
    # Model lifecycle
    # ------------------------------------------------------------------

    def load_model(self, target_device: Optional[str] = None) -> str:
        if target_device:
            self.device = target_device

        if self.model is not None:
            logger.info(f"Model already loaded – moving to {self.device}.")
            self.model.to(self.device)
            return f"Model already loaded, moved to {self.device}."

        logger.info(f"Loading model on {self.device}…")
        self.model = build_cls_model(self.config)

        try:
            ckpt = find_pretrained_checkpoints(self.config)[0]
            load_pretrained(self.config, self.model, logger, checkpoint_path=ckpt, verbose=False)
        except Exception as exc:
            logger.warning(f"Could not load weights: {exc}")

        self.model.to(self.device)
        self.model.eval()
        return f"Model successfully loaded on {self.device}."

    def unload_model(self) -> str:
        if self.model is not None:
            del self.model
            self.model = None
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            gc.collect()
            logger.info("Model unloaded.")
            return "Model successfully unloaded."
        return "Model was not loaded."

    # ------------------------------------------------------------------
    # ML inference
    # ------------------------------------------------------------------

    @torch.no_grad()
    def run_ml_model(self, image_path: str) -> float:
        if self.model is None:
            raise RuntimeError("ML model is not loaded. Please load the model first.")

        image = Image.open(image_path).convert("RGB")
        img_np = np.array(image)

        transformed = self.transform(image=img_np)["image"]
        input_tensors = [transformed.unsqueeze(0).to(self.device)]

        logger.info("Running ML inference…")
        output = self.model(input_tensors, self.config.MODEL.FEATURE_EXTRACTION_BATCH)
        output = torch.sigmoid(output)
        return float(output.item())

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _run_spectral_forensics(self, image_path: str, *, include_figure: bool = True) -> dict:
        """FFT metrics + optional PIL composite figure (cached by image hash)."""
        if not _XAI_OK:
            return {}

        try:
            temp_dir = Path(__file__).parent / "temp"
            temp_dir.mkdir(parents=True, exist_ok=True)
            h = hashlib.sha256()
            with open(image_path, "rb") as fh:
                for chunk in iter(lambda: fh.read(65536), b""):
                    h.update(chunk)
            img_hash = h.hexdigest()

            cache_img = temp_dir / f"spectral_v3_{img_hash}.jpg"
            cache_json = temp_dir / f"spectral_v3_{img_hash}.json"

            if cache_json.exists() and (not include_figure or cache_img.exists()):
                try:
                    with open(cache_json, "r", encoding="utf-8") as jf:
                        stats = json.load(jf)
                    out = {
                        "high_freq_ratio": stats.get("high_freq_ratio"),
                        "spectral_entropy": stats.get("spectral_entropy"),
                        "anomaly_score": stats.get("anomaly_score"),
                        "frequency_stats": stats.get("frequency_stats", {}),
                    }
                    if include_figure and cache_img.exists():
                        out["figure_path"] = str(cache_img)
                    return out
                except Exception:
                    pass

            with Image.open(image_path) as im:
                image = im.convert("RGB")

            spectral_data = compute_spectral_analysis(image, produce_maps=True)
            if not spectral_data:
                return {}

            from xai.spectral_viz import generate_explainability_figure_fast

            figure_path = None
            if include_figure:
                figure = generate_explainability_figure_fast(image, spectral_data)
                if figure is not None:
                    figure.save(cache_img, format="JPEG", quality=80, optimize=True)
                    figure_path = str(cache_img)

            stats = {
                "high_freq_ratio": spectral_data.get("high_freq_ratio"),
                "spectral_entropy": spectral_data.get("spectral_entropy"),
                "anomaly_score": spectral_data.get("anomaly_score"),
                "frequency_stats": spectral_data.get("frequency_stats", {}),
            }
            try:
                with open(cache_json, "w", encoding="utf-8") as jf:
                    json.dump(stats, jf)
            except Exception:
                logger.debug("[Pipeline] Could not write spectral cache.")

            out = {**stats}
            if figure_path:
                out["figure_path"] = figure_path
            return out
        except Exception as exc:
            logger.warning(f"[Pipeline] Spectral forensics failed: {exc}", exc_info=True)
            return {}

    def _finalize(
        self,
        result: dict,
        image_path: str,
        elapsed_ms: float,
        *,
        phase_trace: dict,
    ) -> dict:
        """Attach timing, forensic report, and async DB log."""
        result["processing_time_ms"] = round(elapsed_ms, 1)
        if build_forensic_report is not None:
            try:
                result["forensic_report"] = build_forensic_report(
                    result, image_path, phase_trace=phase_trace
                )
            except Exception as exc:
                logger.warning(f"[Pipeline] Forensic report failed: {exc}")
                result["forensic_report"] = {"markdown": "*Report generation failed.*"}
        self._async_log(result, image_path, elapsed_ms)
        return result

    def load_spectral_visualization(self, image_path: str) -> dict:
        """Build or load cached FFT JPEG for Gradio (call after main detect)."""
        return self._run_spectral_forensics(image_path, include_figure=True)

    def _async_log(self, result: dict, image_path: str, elapsed_ms: float) -> None:
        """Fire-and-forget DB logging in a daemon thread."""
        if not _DB_OK:
            return

        def _do_log():
            row_id = log_detection(result, image_path, elapsed_ms)
            if row_id is not None:
                logger.debug(f"[Pipeline] Logged detection id={row_id}")

        t = threading.Thread(target=_do_log, daemon=True)
        t.start()

    # ------------------------------------------------------------------
    # Main public method
    # ------------------------------------------------------------------

    def detect(self, image_path: str, enable_xai: bool = False) -> dict:
        """
        Run the full cascaded detection pipeline.

        Parameters
        ----------
        image_path : str
            Path to the image to analyze.
        enable_xai : bool, optional
            Whether to generate spectral forensic analysis. Defaults to False
            for faster results. Set to True for detailed frequency-domain explanation.

        Returns
        -------
        {
            "result"               : str,
            "score"                : float,
            "details"              : dict,
            "spectral_explanation" : dict,   # metrics always for spai_ml; figure if enable_xai
            "forensic_report"      : dict,   # theoretical Markdown report (all methods)
            "processing_time_ms"   : float,
        }
        """
        t0 = time.perf_counter()
        phase_trace: dict = {}

        # ---- Phase 1: C2PA -----------------------------------------------
        c2pa_res = check_c2pa_provenance(image_path)
        phase_trace["c2pa"] = c2pa_res
        if c2pa_res.get("is_ai"):
            result = {
                "result": "⚠️ AI Generated (C2PA)",
                "score": 1.0,
                "details": {
                    "method": "c2pa",
                    "info": c2pa_res["info"],
                    "manifest": c2pa_res.get("manifest", {}),
                },
                "spectral_explanation": {},
            }
            return self._finalize(
                result, image_path, (time.perf_counter() - t0) * 1000, phase_trace=phase_trace
            )

        # ---- Phase 2: EXIF -----------------------------------------------
        exif_res = check_exif_provenance(image_path)
        phase_trace["exif"] = exif_res
        if exif_res.get("is_real"):
            result = {
                "result": "✅ Real Camera Image (EXIF)",
                "score": 1.0 - exif_res["confidence"],
                "details": {
                    "method": "exif",
                    "info": exif_res["info"],
                    "manifest": exif_res.get("exif", {}),
                },
                "spectral_explanation": {},
            }
            return self._finalize(
                result, image_path, (time.perf_counter() - t0) * 1000, phase_trace=phase_trace
            )

        # ---- Phase 3: Spectral ML ----------------------------------------
        if self.model is None:
            result = {
                "result": "⚠️ Metadata Inconclusive. ML Model Not Loaded.",
                "score": 0.5,
                "details": {
                    "method": "ml_skipped",
                    "info": "Metadata did not provide strong evidence. The ML model is needed but not loaded.",
                    "manifest": {},
                },
                "spectral_explanation": {},
            }
            return self._finalize(
                result, image_path, (time.perf_counter() - t0) * 1000, phase_trace=phase_trace
            )

        spectral_explanation: dict = {}
        try:
            ml_score = self.run_ml_model(image_path)
            # Lightweight stats for forensic report (~50–150ms, no figure)
            if _XAI_OK:
                try:
                    with Image.open(image_path) as im:
                        quick = compute_spectral_analysis(im.convert("RGB"), produce_maps=False)
                    if quick:
                        spectral_explanation = {
                            k: quick[k]
                            for k in (
                                "high_freq_ratio",
                                "spectral_entropy",
                                "anomaly_score",
                                "frequency_stats",
                            )
                            if k in quick
                        }
                except Exception:
                    pass
        except Exception as exc:
            logger.error(f"ML step failed: {exc}")
            result = {
                "result": "❌ Inference Error",
                "score": 0.5,
                "details": {"method": "error", "info": str(exc), "manifest": {}},
                "spectral_explanation": {},
            }
            return self._finalize(
                result, image_path, (time.perf_counter() - t0) * 1000, phase_trace=phase_trace
            )

        result_label = "⚠️ AI Generated (ML)" if ml_score > 0.5 else "✅ Real Camera Image (ML)"

        result = {
            "result": result_label,
            "score": ml_score,
            "details": {
                "method": "spai_ml",
                "info": "Processed via robust neural network.",
                "manifest": {},
            },
            "spectral_explanation": spectral_explanation,
        }

        return self._finalize(
            result, image_path, (time.perf_counter() - t0) * 1000, phase_trace=phase_trace
        )

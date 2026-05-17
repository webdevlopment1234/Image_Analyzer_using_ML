"""
inference/xai/spectral_viz.py — fast frequency-domain forensics.

Targets sub-second viz on CPU: 128px FFT, stats-only path, PIL JPEG composite.
"""

from __future__ import annotations

import logging
from typing import Optional, Union

import numpy as np
from PIL import Image

logger = logging.getLogger(__name__)

_FFT_MAX_DIM = 128
_HEATMAP_DIM = 64
_PANEL_SIZE = 96
_VIZ_CACHE_LUT: dict[str, np.ndarray] = {}


def _get_cmap_lut(name: str) -> np.ndarray:
    if name not in _VIZ_CACHE_LUT:
        try:
            import matplotlib.cm as cm
            _VIZ_CACHE_LUT[name] = (cm.get_cmap(name)(np.linspace(0, 1, 256))[:, :3] * 255).astype(np.uint8)
        except Exception:
            _VIZ_CACHE_LUT[name] = np.stack([np.linspace(0, 255, 256, dtype=np.uint8)] * 3, axis=1)
    return _VIZ_CACHE_LUT[name]


try:
    _get_cmap_lut("inferno")
    _get_cmap_lut("plasma")
except Exception:
    pass


def _to_grayscale_array(image: Union[Image.Image, np.ndarray], max_dim: int = _FFT_MAX_DIM) -> np.ndarray:
    if isinstance(image, np.ndarray):
        pil_img = Image.fromarray(image.astype(np.uint8))
    else:
        pil_img = image
    w, h = pil_img.size
    if max(w, h) > max_dim:
        scale = max_dim / max(w, h)
        pil_img = pil_img.resize((max(1, int(w * scale)), max(1, int(h * scale))), Image.BILINEAR)
    return np.array(pil_img.convert("L"), dtype=np.float32)


def _radial_profile_fast(psd: np.ndarray) -> np.ndarray:
    h, w = psd.shape
    if max(h, w) > 64:
        scale = 64 / max(h, w)
        nh, nw = max(1, int(h * scale)), max(1, int(w * scale))
        psd = np.array(
            Image.fromarray(psd.astype(np.float32)).resize((nw, nh), Image.BILINEAR),
            dtype=np.float64,
        )
    y, x = np.indices(psd.shape, dtype=np.int16)
    cy, cx = np.array(psd.shape) // 2
    r = np.sqrt((x - cx) ** 2 + (y - cy) ** 2).astype(np.int32)
    r_max = int(r.max())
    profile = np.bincount(r.ravel(), weights=psd.ravel(), minlength=r_max + 1).astype(np.float64)
    counts = np.bincount(r.ravel(), minlength=r_max + 1).astype(np.float64)
    with np.errstate(invalid="ignore"):
        return np.where(counts > 0, profile / counts, 0.0)


def _spectral_entropy(psd: np.ndarray) -> float:
    flat = psd.ravel().astype(np.float64)
    flat = flat[flat > 0]
    if flat.size == 0:
        return 0.0
    flat /= flat.sum()
    return round(float(-np.sum(flat * np.log2(flat + 1e-12))), 4)


def _high_frequency_ratio(radial_profile: np.ndarray, split: float = 0.5) -> float:
    if radial_profile.sum() == 0:
        return 0.0
    split_idx = int(len(radial_profile) * split)
    return round(float(radial_profile[split_idx:].sum() / radial_profile.sum()), 4)


def _downsample_heatmap(arr: np.ndarray, size: int = _HEATMAP_DIM) -> np.ndarray:
    return np.array(
        Image.fromarray(arr.astype(np.float32)).resize((size, size), Image.BILINEAR),
        dtype=np.float32,
    )


def _array_to_heatmap(arr: np.ndarray, lut: np.ndarray, size: int) -> Image.Image:
    small = _downsample_heatmap(arr, _HEATMAP_DIM)
    lo, hi = float(small.min()), float(small.max())
    if hi <= lo:
        u8 = np.zeros(small.shape, dtype=np.uint8)
    else:
        u8 = ((small - lo) / (hi - lo) * 255.0).clip(0, 255).astype(np.uint8)
    rgb = lut[u8]
    return Image.fromarray(rgb, mode="RGB").resize((size, size), Image.NEAREST)


def compute_spectral_analysis(
    image: Union[Image.Image, np.ndarray, "torch.Tensor"],
    *,
    produce_maps: bool = False,
) -> dict:
    try:
        try:
            import torch
        except Exception:
            torch = None

        if torch is not None and hasattr(torch, "is_tensor") and torch.is_tensor(image):
            arr = image.detach().cpu().numpy()
            if arr.ndim == 3 and arr.shape[0] in (1, 3):
                arr = np.transpose(arr, (1, 2, 0))
            if arr.dtype in (np.float32, np.float64):
                arr = np.clip(arr * 255.0, 0, 255).astype(np.uint8)
            image = Image.fromarray(arr)

        gray = _to_grayscale_array(image)
        fft_r = np.fft.rfft2(gray)
        fft_mag = 20.0 * np.log(np.abs(fft_r) + 1e-8)
        psd = np.abs(fft_r) ** 2
        psd_log = np.log(psd + 1e-8)

        radial = _radial_profile_fast(psd)
        hf_ratio = _high_frequency_ratio(radial)
        entropy = _spectral_entropy(psd)
        hf_score = min(hf_ratio / 0.6, 1.0)
        entropy_score = max(0.0, 1.0 - entropy / 20.0)
        anomaly_score = round(float(0.6 * hf_score + 0.4 * entropy_score), 4)

        frequency_stats = {
            "high_freq_ratio": hf_ratio,
            "spectral_entropy": entropy,
            "anomaly_score": anomaly_score,
            "fft_shape": list(fft_mag.shape),
            "psd_peak_value": round(float(psd_log.max()), 3),
            "psd_mean_value": round(float(psd_log.mean()), 3),
        }

        out = {
            "high_freq_ratio": hf_ratio,
            "spectral_entropy": entropy,
            "anomaly_score": anomaly_score,
            "frequency_stats": frequency_stats,
        }

        if produce_maps:
            out["fft_map"] = np.hstack([fft_mag[:, -1:0:-1], fft_mag])
            out["psd_map"] = np.hstack([psd_log[:, -1:0:-1], psd_log])
            out["gray_thumb"] = np.clip(gray, 0, 255).astype(np.uint8)

        return out

    except Exception as exc:
        logger.warning(f"[XAI] compute_spectral_analysis failed: {exc}", exc_info=True)
        return {}


def generate_explainability_figure(
    image: Image.Image,
    fft_map: np.ndarray,
    psd_map: np.ndarray,
    anomaly_overlay: np.ndarray,
    anomaly_score: float,
) -> Optional[Image.Image]:
    """Legacy signature — overlay ignored; uses fast 2×2 JPEG-sized composite."""
    try:
        gray = None
        if isinstance(anomaly_overlay, np.ndarray) and anomaly_overlay.ndim == 2:
            gray = anomaly_overlay
        ps = _PANEL_SIZE
        gap = 4
        header_h = 22
        grid = ps * 2 + gap
        canvas = Image.new("RGB", (grid, grid + header_h), (13, 17, 23))

        thumb = image.copy()
        thumb.thumbnail((ps, ps), Image.BILINEAR)
        panels = [
            thumb.convert("RGB").resize((ps, ps), Image.NEAREST),
            _array_to_heatmap(fft_map, _get_cmap_lut("inferno"), ps),
            _array_to_heatmap(psd_map, _get_cmap_lut("plasma"), ps),
        ]
        if gray is not None:
            panels.append(Image.fromarray(gray, mode="L").convert("RGB").resize((ps, ps), Image.NEAREST))
        else:
            panels.append(panels[0].copy())

        positions = [
            (0, header_h),
            (ps + gap, header_h),
            (0, header_h + ps + gap),
            (ps + gap, header_h + ps + gap),
        ]
        for panel, (x, y) in zip(panels, positions):
            canvas.paste(panel, (x, y))

        try:
            from PIL import ImageDraw
            ImageDraw.Draw(canvas).text(
                (6, 4), f"Spectral Forensics | Anomaly {anomaly_score:.2f}", fill=(226, 232, 240)
            )
        except Exception:
            pass
        return canvas
    except Exception as exc:
        logger.warning(f"[XAI] generate_explainability_figure failed: {exc}", exc_info=True)
        return None


def generate_explainability_figure_fast(
    image: Image.Image,
    spectral_data: dict,
) -> Optional[Image.Image]:
    """Fast figure using precomputed maps (no anomaly overlay build)."""
    if not spectral_data:
        return None
    return generate_explainability_figure(
        image=image,
        fft_map=spectral_data["fft_map"],
        psd_map=spectral_data["psd_map"],
        anomaly_overlay=spectral_data.get("gray_thumb", np.zeros((2, 2), dtype=np.uint8)),
        anomaly_score=spectral_data.get("anomaly_score", 0.0),
    )

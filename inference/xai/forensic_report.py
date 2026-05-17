"""
inference/xai/forensic_report.py
---------------------------------
Theoretical forensic analysis reports for the SPAI cascaded pipeline.

Produces structured findings and a formal Markdown report grounded in:
- C2PA cryptographic provenance (Coalition for Content Provenance and Authenticity)
- EXIF hardware metadata forensics
- Spectral learning for AI-generated image detection (SPAI, CVPR 2025)
- Frequency-domain artifact analysis (FFT / PSD / radial spectra)
"""

from __future__ import annotations

import hashlib
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional

from PIL import Image


def _sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _image_facts(image_path: str) -> Dict[str, Any]:
    p = Path(image_path)
    facts: Dict[str, Any] = {
        "filename": p.name,
        "file_size_bytes": p.stat().st_size if p.is_file() else None,
    }
    try:
        with Image.open(image_path) as im:
            facts["width"] = im.width
            facts["height"] = im.height
            facts["mode"] = im.mode
            facts["format"] = im.format
    except Exception:
        facts["width"] = facts["height"] = None
    return facts


def _verdict_label(method: str, score: float) -> str:
    m = method.lower()
    if m == "c2pa":
        return "SYNTHETIC (Cryptographically Verified)"
    if m == "exif":
        return "AUTHENTIC (Metadata Verified)"
    if m == "spai_ml":
        if score >= 0.8:
            return "PROBABLE SYNTHETIC (Statistical)"
        if score >= 0.5:
            return "INCONCLUSIVE / POSSIBLE SYNTHETIC"
        if score >= 0.2:
            return "PROBABLE AUTHENTIC (Statistical)"
        return "HIGHLY PROBABLE AUTHENTIC (Statistical)"
    if "skipped" in m:
        return "INCONCLUSIVE (ML Unavailable)"
    if "error" in m:
        return "ANALYSIS ERROR"
    return "INCONCLUSIVE"


def _confidence_tier(method: str, score: float) -> str:
    m = method.lower()
    if m == "c2pa":
        return "Definitive — cryptographic binding"
    if m == "exif":
        return "High — hardware metadata correlation"
    if m == "spai_ml":
        margin = abs(score - 0.5)
        if margin >= 0.35:
            return "Moderate–High — spectral ML separation"
        if margin >= 0.15:
            return "Moderate — borderline statistical separation"
        return "Low — scores near decision boundary"
    return "Low — insufficient evidence"


def _spectral_interpretation(hf_ratio: float, entropy: float, anomaly_score: float) -> str:
    lines = []
    # Natural images often exhibit approximate 1/f^β (pink-noise) spectral roll-off in PSD.
    if hf_ratio > 0.55:
        lines.append(
            "Elevated high-frequency energy fraction suggests atypical fine-scale structure "
            "relative to natural sensor noise and optical roll-off; this pattern is "
            "theoretically associated with upsampling kernels and denoising stages in "
            "generative pipelines."
        )
    elif hf_ratio < 0.35:
        lines.append(
            "Suppressed high-frequency content may indicate heavy compression, strong "
            "denoising, or optical low-pass behaviour consistent with many camera captures."
        )
    else:
        lines.append(
            "High-frequency energy distribution falls within ranges commonly observed in "
            "both natural photographs and lightly post-processed digital imagery."
        )

    if entropy < 8.0:
        lines.append(
            "Low spectral entropy implies concentrated energy in fewer frequency bins — "
            "a hallmark of periodic grid artefacts (checkerboard / spectral peaks) "
            "documented in deconvolution-based generators."
        )
    elif entropy > 12.0:
        lines.append(
            "High spectral entropy indicates diffuse, broadband frequency content typical "
            "of complex natural scenes or heavy texture."
        )
    else:
        lines.append(
            "Spectral entropy is intermediate; no single generative failure mode is "
            "dominant in the frequency domain alone."
        )

    if anomaly_score >= 0.65:
        lines.append(
            f"Composite frequency-domain anomaly score ({anomaly_score:.2f}) aligns with "
            "out-of-distribution spectral statistics relative to natural-image priors "
            "learned by masked spectral models."
        )
    elif anomaly_score <= 0.35:
        lines.append(
            f"Composite anomaly score ({anomaly_score:.2f}) is consistent with in-distribution "
            "natural spectral statistics under the SPAI framework."
        )
    return " ".join(lines)


def build_forensic_report(
    result: dict,
    image_path: str,
    *,
    phase_trace: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Build a theoretical forensic report from a pipeline ``detect()`` result.

    Returns
    -------
    dict with keys:
        report_id, generated_at, verdict, confidence_tier,
        sections (dict), markdown (str)
    """
    phase_trace = phase_trace or {}
    details = result.get("details", {})
    method = details.get("method", "unknown")
    score = float(result.get("score", 0.5))
    info = details.get("info", "")
    manifest = details.get("manifest", {})
    spectral = result.get("spectral_explanation") or {}
    proc_ms = result.get("processing_time_ms")

    facts = _image_facts(image_path)
    img_hash = _sha256_file(image_path) if Path(image_path).is_file() else "unknown"
    report_id = f"SPAI-FR-{img_hash[:12].upper()}"
    generated_at = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    verdict = _verdict_label(method, score)
    tier = _confidence_tier(method, score)

    # --- Section: Phase trace ---
    c2pa = phase_trace.get("c2pa") or {}
    exif = phase_trace.get("exif") or {}

    phase1_text = (
        "**Phase 1 — Cryptographic provenance (C2PA)**\n\n"
        "Coalition for Content Provenance and Authenticity (C2PA) manifests bind "
        "assertions about asset creation and editing to cryptographic signatures. "
        "When generative-tool assertions are present, synthetic origin is treated as "
        "forensically definitive without resorting to statistical classifiers.\n\n"
        f"- **Outcome:** {'Synthetic indicator detected' if c2pa.get('is_ai') else 'No definitive AI signature'}\n"
        f"- **Analyst note:** {c2pa.get('info', 'Not evaluated')}\n"
    )

    phase2_text = (
        "**Phase 2 — EXIF hardware metadata**\n\n"
        "Exchangeable Image File Format (EXIF) tags encode device manufacturer, model, "
        "and capture timestamps. Authentic camera pipelines typically emit consistent "
        "Make/Model tuples; generative tools may omit EXIF or inject synthetic tags.\n\n"
        f"- **Outcome:** {'Authentic camera signature' if exif.get('is_real') else 'No strong authentic signature'}\n"
        f"- **Analyst note:** {exif.get('info', 'Not decisive at this phase')}\n"
    )

    phase3_text = (
        "**Phase 3 — Spectral machine learning (SPAI)**\n\n"
        "SPAI (Spectral AI-generated image detection) learns masked frequency representations "
        "of real-world imagery. Synthetic media often departs from natural 1/f^β spectral "
        "roll-off and sensor noise profiles, yielding elevated out-of-distribution scores.\n\n"
    )
    if method.lower() == "spai_ml":
        phase3_text += (
            f"- **Model probability (sigmoid):** {score:.4f} ({score * 100:.1f}% synthetic class)\n"
            f"- **Interpretation:** Statistical match only — not legal proof of synthesis.\n"
        )
    elif method.lower() in ("c2pa", "exif"):
        phase3_text += "- **Status:** Not required — earlier phase produced decisive evidence.\n"
    else:
        phase3_text += f"- **Status:** {info}\n"

    # --- Spectral forensics (empirical) ---
    spectral_section = ""
    hf = spectral.get("high_freq_ratio")
    ent = spectral.get("spectral_entropy")
    anom = spectral.get("anomaly_score")
    freq_stats = spectral.get("frequency_stats") or {}

    if hf is not None and ent is not None and anom is not None:
        interpretation = _spectral_interpretation(float(hf), float(ent), float(anom))
        spectral_section = (
            "**Frequency-domain forensic analysis**\n\n"
            "A 2-D discrete Fourier transform (DFT) decomposes luminance into spatial "
            "frequency components. The power spectral density (PSD) reveals periodic "
            "artefacts, grid effects, and abnormal high-frequency energy consistent with "
            "convolutional generator upsampling.\n\n"
            "| Metric | Value | Theoretical reference |\n"
            "|--------|-------|----------------------|\n"
            f"| High-frequency energy ratio | {hf} | Natural scenes: moderate roll-off |\n"
            f"| Spectral entropy (bits) | {ent} | Peaked spectra → periodic artefacts |\n"
            f"| Anomaly score (heuristic) | {anom} | SPAI OOD proxy in [0, 1] |\n"
        )
        if freq_stats:
            spectral_section += (
                f"| PSD peak (log) | {freq_stats.get('psd_peak_value', '—')} | — |\n"
                f"| PSD mean (log) | {freq_stats.get('psd_mean_value', '—')} | — |\n"
            )
        spectral_section += f"\n**Interpretation:** {interpretation}\n"
    elif method.lower() == "spai_ml":
        spectral_section = (
            "**Frequency-domain forensic analysis**\n\n"
            "Empirical FFT/PSD plots were not computed for this run. Enable "
            "*Detailed Spectral Forensics* to attach radial spectra, anomaly overlays, "
            "and quantitative frequency metrics. Theoretical expectation: generative models "
            "often exhibit measurable departures from natural 1/f^β statistics.\n"
        )

    # --- Limitations ---
    limitations = (
        "**Limitations and scope**\n\n"
        "1. C2PA conclusions require intact, verifiable manifests; stripped metadata forces "
        "fallback to statistical methods.\n"
        "2. EXIF can be forged or stripped; hardware tags alone are not legally conclusive.\n"
        "3. SPAI outputs are probabilistic; adversarial compression and heavy editing "
        "may shift scores without implying synthesis.\n"
        "4. Frequency heuristics complement — not replace — the trained SPAI classifier.\n"
        "5. This report is for research and triage; chain-of-custody and expert review "
        "are required for evidentiary use.\n"
    )

    sections = {
        "executive_summary": {
            "verdict": verdict,
            "confidence_tier": tier,
            "primary_method": method.upper(),
            "processing_time_ms": proc_ms,
        },
        "subject": {
            "report_id": report_id,
            "generated_at": generated_at,
            "image_hash_sha256": img_hash,
            **facts,
        },
        "methodology": {
            "framework": "Cascaded provenance-first pipeline (C2PA → EXIF → Spectral ML)",
            "theoretical_basis": (
                "Cryptographic content credentials; metadata correlation; "
                "masked spectral learning (Any-Resolution AI-Generated Image Detection "
                "by Spectral Learning, CVPR 2025)"
            ),
        },
        "phase_1_c2pa": phase1_text,
        "phase_2_exif": phase2_text,
        "phase_3_ml": phase3_text,
        "spectral_forensics": spectral_section,
        "manifest_excerpt": manifest if manifest else {},
        "limitations": limitations,
    }

    md_parts = [
        f"# Forensic Analysis Report\n",
        f"**Report ID:** `{report_id}`  \n",
        f"**Generated:** {generated_at}  \n",
        f"**Subject:** `{facts.get('filename', 'unknown')}` "
        f"({facts.get('width', '?')}×{facts.get('height', '?')})  \n",
        f"**SHA-256:** `{img_hash}`  \n",
        "---\n",
        "## 1. Executive Summary\n",
        f"| Field | Value |\n|-------|-------|\n",
        f"| **Forensic verdict** | {verdict} |\n",
        f"| **Confidence tier** | {tier} |\n",
        f"| **Decisive method** | {method.upper()} |\n",
        f"| **Score / probability** | {score:.4f} |\n",
        f"| **Processing time** | {proc_ms if proc_ms is not None else '—'} ms |\n",
        "\n",
        f"**Summary:** {result.get('result', '')} — {info}\n",
        "---\n",
        "## 2. Theoretical Framework\n",
        "Digital image forensics traditionally combines **source identification** "
        "(device fingerprints), **integrity verification** (hashes, C2PA), and "
        "**statistical detection** (classifiers on handcrafted or learned features). "
        "This system prioritises inexpensive, high-certainty signals before invoking "
        "GPU-based spectral classifiers, mirroring investigative triage practice.\n",
        "---\n",
        "## 3. Cascaded Methodology & Phase Findings\n",
        phase1_text + "\n",
        phase2_text + "\n",
        phase3_text + "\n",
    ]

    if spectral_section:
        md_parts.extend(["---\n", "## 4. Spectral & Frequency-Domain Forensics\n", spectral_section, "\n"])

    if manifest:
        md_parts.extend([
            "---\n",
            "## 5. Extracted Metadata Excerpt\n",
            "```json\n",
            _truncate_manifest(manifest),
            "```\n",
        ])

    md_parts.extend([
        "---\n",
        f"## {'6' if manifest else '5'}. Limitations\n",
        limitations,
        "---\n",
        "*End of report — SPAI Content Provenance Analyzer*\n",
    ])

    return {
        "report_id": report_id,
        "generated_at": generated_at,
        "verdict": verdict,
        "confidence_tier": tier,
        "sections": sections,
        "markdown": "".join(md_parts),
    }


def _truncate_manifest(manifest: dict, max_len: int = 4000) -> str:
    import json

    text = json.dumps(manifest, indent=2, default=str)
    if len(text) > max_len:
        return text[:max_len] + "\n… (truncated)"
    return text

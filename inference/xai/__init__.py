"""
SPAI XAI (Explainable AI) Package
Provides spectral explainability visualizations for the SPAI inference pipeline.
"""

from .spectral_viz import compute_spectral_analysis, generate_explainability_figure
from .forensic_report import build_forensic_report

__all__ = [
    "compute_spectral_analysis",
    "generate_explainability_figure",
    "build_forensic_report",
]

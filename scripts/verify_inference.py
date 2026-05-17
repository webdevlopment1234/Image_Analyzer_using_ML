#!/usr/bin/env python3
"""Smoke-test the cascaded inference pipeline (metadata + ML + optional XAI)."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path


def main() -> int:
    root = Path(__file__).resolve().parents[1]
    inference_dir = root / "inference"
    os.chdir(inference_dir)
    sys.path.insert(0, str(inference_dir))

    weights = root / "weights" / "spai.pth"
    if not weights.is_file():
        print("ERROR: weights/spai.pth missing. Run: python scripts/setup.py", file=sys.stderr)
        return 1

    test_img = inference_dir / "test_img.jpg"
    if not test_img.is_file():
        print("ERROR: inference/test_img.jpg missing.", file=sys.stderr)
        return 1

    from pipeline import InferencePipeline, serialize_detection_result

    pipeline = InferencePipeline()
    print(pipeline.load_model("cpu"))
    result = pipeline.detect(str(test_img), enable_xai=True)
    payload = serialize_detection_result(result)

    try:
        json.dumps(payload)
    except TypeError as exc:
        print(f"ERROR: result not JSON-serializable: {exc}", file=sys.stderr)
        return 1

    method = payload["details"]["method"]
    print(f"method={method} score={payload['score']:.4f} time_ms={payload.get('processing_time_ms')}")
    report = payload.get("forensic_report", {})
    if report.get("markdown"):
        print(f"forensic report: {report.get('report_id')} ({len(report['markdown'])} chars)")
    if method == "spai_ml" and payload.get("spectral_explanation", {}).get("figure_png_base64"):
        print("XAI figure encoded for API")
    print("OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

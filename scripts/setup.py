#!/usr/bin/env python3
"""One-shot project setup: weights, database, optional c2patool (Windows)."""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path


def _run(script: str) -> int:
    root = Path(__file__).resolve().parents[1]
    path = root / "scripts" / script
    print(f"\n==> {script}")
    return subprocess.call([sys.executable, str(path)], cwd=str(root))


def main() -> int:
    steps = ["download_weights.py"]
    if sys.platform == "win32":
        steps.append("download_c2patool.py")

    for script in steps:
        code = _run(script)
        if code != 0:
            return code

    root = Path(__file__).resolve().parents[1]
    init_db = root / "inference" / "init_db.py"
    print("\n==> init_db.py")
    code = subprocess.call([sys.executable, str(init_db)], cwd=str(root / "inference"))
    if code != 0:
        return code

    sample_dir = root / "inference" / "sample_images"
    sample_dir.mkdir(parents=True, exist_ok=True)
    test_img = root / "inference" / "test_img.jpg"
    sample_dest = sample_dir / "demo_test.jpg"
    if test_img.is_file() and not sample_dest.is_file():
        shutil.copy2(test_img, sample_dest)
        print(f"Copied demo image to {sample_dest}")

    print("\nSetup complete. Run the UI with:")
    print("  cd inference && python app.py")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Download SPAI pretrained weights into weights/spai.pth if missing."""

from __future__ import annotations

import sys
import urllib.request
from pathlib import Path

WEIGHTS_URL = (
    "https://huggingface.co/aminasifar1/TFG-model/resolve/main/spai/weights/spai.pth"
)
MIN_BYTES = 500_000_000  # reject Git LFS pointer / HTML error pages


def main() -> int:
    root = Path(__file__).resolve().parents[1]
    dest = root / "weights" / "spai.pth"
    dest.parent.mkdir(parents=True, exist_ok=True)

    if dest.is_file() and dest.stat().st_size >= MIN_BYTES:
        print(f"OK: weights already present at {dest} ({dest.stat().st_size:,} bytes)")
        return 0

    print(f"Downloading SPAI weights to {dest} …")
    print(f"Source: {WEIGHTS_URL}")

    def _progress(block_num: int, block_size: int, total_size: int) -> None:
        if total_size <= 0:
            return
        done = min(block_num * block_size, total_size)
        pct = done * 100 / total_size
        print(f"\r  {pct:5.1f}% ({done // (1024 * 1024)} / {total_size // (1024 * 1024)} MiB)", end="")

    urllib.request.urlretrieve(WEIGHTS_URL, dest, reporthook=_progress)
    print()

    size = dest.stat().st_size
    if size < MIN_BYTES:
        dest.unlink(missing_ok=True)
        print(
            "ERROR: download looks invalid (too small). "
            "Check your network or download manually from HuggingFace.",
            file=sys.stderr,
        )
        return 1

    print(f"Done ({size:,} bytes).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

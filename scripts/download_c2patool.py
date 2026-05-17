#!/usr/bin/env python3
"""Download the Windows c2patool binary into inference/metadata/."""

from __future__ import annotations

import shutil
import sys
import urllib.request
import zipfile
from pathlib import Path

RELEASE_TAG = "v0.9.12"
ASSET_NAME = f"c2patool-{RELEASE_TAG}-x86_64-pc-windows-msvc.zip"
DOWNLOAD_URL = f"https://github.com/contentauth/c2patool/releases/download/{RELEASE_TAG}/{ASSET_NAME}"


def main() -> int:
    if sys.platform != "win32":
        print(
            "This helper targets Windows. On Linux/macOS install c2patool from "
            "https://github.com/contentauth/c2patool/releases and add it to PATH.",
        )
        return 0

    root = Path(__file__).resolve().parents[1]
    dest_dir = root / "inference" / "metadata"
    dest_exe = dest_dir / "c2patool.exe"
    dest_dir.mkdir(parents=True, exist_ok=True)

    if dest_exe.is_file():
        print(f"OK: c2patool already present at {dest_exe}")
        return 0

    zip_path = dest_dir / ASSET_NAME
    print(f"Downloading {DOWNLOAD_URL} …")
    urllib.request.urlretrieve(DOWNLOAD_URL, zip_path)

    with zipfile.ZipFile(zip_path, "r") as zf:
        exe_names = [n for n in zf.namelist() if n.lower().endswith("c2patool.exe")]
        if not exe_names:
            print("ERROR: c2patool.exe not found inside the release archive.", file=sys.stderr)
            return 1
        with zf.open(exe_names[0]) as src, open(dest_exe, "wb") as dst:
            shutil.copyfileobj(src, dst)

    zip_path.unlink(missing_ok=True)
    print(f"Installed c2patool to {dest_exe}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

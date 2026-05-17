import subprocess
import json
import os
import logging
import shutil

logger = logging.getLogger(__name__)


def _resolve_c2patool_binary() -> str | None:
    """Return the first usable c2patool executable path, or None."""
    dir_path = os.path.dirname(os.path.realpath(__file__))
    candidates = [
        os.path.join(dir_path, "c2patool.exe"),
        os.path.join(dir_path, "c2patool_bin.exe"),
        os.path.join(dir_path, "c2patool_bin"),
        shutil.which("c2patool"),
        shutil.which("c2patool.exe"),
    ]
    for path in candidates:
        if path and os.path.isfile(path):
            return path
    return None


def check_c2pa_provenance(image_path: str) -> dict:
    """
    Subprocesses the offline `c2patool_bin` binary to check C2PA metadata.
    Returns a dictionary:
    {
      "is_ai": bool,      # True if C2PA indicates AI generation
      "confidence": float, # 1.0 for detected AI
      "info": str,        # Extracted tool info or error
      "manifest": dict    # The parsed JSON manifest
    }
    """
    binary_path = _resolve_c2patool_binary()
    if not binary_path:
        hint = (
            "Install c2patool from https://github.com/contentauth/c2patool/releases "
            "and place c2patool.exe next to this module, or add it to PATH."
        )
        return {"is_ai": False, "confidence": 0.0, "info": f"C2PA binary not found. {hint}", "manifest": {}}

    # Execute the offline binary
    try:
        # c2patool outputs JSON with detailed manifest information.
        # We redirect stderr to devnull to avoid clutter.
        result = subprocess.run(
            [binary_path, image_path], 
            stdout=subprocess.PIPE, 
            stderr=subprocess.PIPE,
            text=True
        )
        
        # If no c2pa data exists, c2patool might fail or return nothing valid.
        if result.returncode != 0 and "No C2PA data found" in result.stderr:
            return {"is_ai": False, "confidence": 0.0, "info": "No C2PA data attached.", "manifest": {}}
        elif not result.stdout.strip():
            return {"is_ai": False, "confidence": 0.0, "info": "No C2PA data.", "manifest": {}}

        # Parse the JSON
        manifest_data = result.stdout.lower()
        
        try:
            parsed_json = json.loads(result.stdout)
        except json.JSONDecodeError:
            parsed_json = {"raw_output": result.stdout}
            
        # Common AI Generative Signatures found in C2PA metadata
        ai_indicators = [
            'generative ai', 'dall-e', 'midjourney', 'stable diffusion',
            'firefly', 'image creator', 'dreamstudio', 'openai', 'meta ai',
            'bing image creator', 'adobe generative fill'
        ]

        for word in ai_indicators:
            if word in manifest_data:
                return {"is_ai": True, "confidence": 1.0, "info": f"AI Engine Metadata Detected: '{word}'", "manifest": parsed_json}

        # C2PA is found, but no AI signature detected (perhaps a real camera signed it)
        return {"is_ai": False, "confidence": 0.0, "info": "C2PA signed, but no AI indicators detected.", "manifest": parsed_json}

    except OSError as e:
        # [WinError 193] %1 is not a valid Win32 application usually happens when trying to run a Linux binary on Windows.
        if getattr(e, 'winerror', None) == 193:
            logger.warning("c2patool binary is not a valid executable for this OS. C2PA checking skipped.")
            return {
                "is_ai": False,
                "confidence": 0.0,
                "info": "Skipped: bundled c2patool is for another OS. Install the Windows build from contentauth/c2patool.",
                "manifest": {},
            }
        logger.error(f"OS Error executing c2patool: {e}")
        return {"is_ai": False, "confidence": 0.0, "info": "Error executing C2PA Tool.", "manifest": {}}
    except Exception as e:
        logger.error(f"Error executing c2patool: {e}")
        return {"is_ai": False, "confidence": 0.0, "info": "Error parsing C2PA", "manifest": {}}

if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1:
        print(check_c2pa_provenance(sys.argv[1]))
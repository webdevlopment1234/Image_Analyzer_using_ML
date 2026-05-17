# SPAI Project Comprehensive Understanding Document

**Target Audience:** AI Assistants / LLMs / Project Contributors
**Purpose:** Provide a deeply comprehensive, architectural, and low-level understanding of the SPAI (Spectral AI-Generated Image Detector) project. This document serves as the ground truth for creating project reports, debugging, and onboarding.

## 1. Project Origins & Theoretical Foundation
- **Base Architecture:** This project is an extended, production-ready fork of the CVPR 2025 paper "Any-Resolution AI-Generated Image Detection by Spectral Learning".
- **Core ML Concept:** The base ML model (`spai_ml`) employs a self-supervised, masked spectral learning approach. It learns the inherent spectral distribution of authentic, real-world images. Deep-learning synthesized images inherently struggle to perfectly replicate these high-frequency spectral distributions. Thus, AI-generated images are classified as out-of-distribution (OOD) anomalies.
- **Project Evolution:** The original repository was heavily modified to transition from an academic script to a robust, consumer-facing application. The core addition is a **Cascaded Multi-Stage Inference Pipeline** that drastically reduces unnecessary GPU compute by prioritizing lightweight cryptographic and metadata analysis before invoking the heavy neural network.

## 2. Directory Architecture
The project root is localized and decluttered for clean deployment: `c:\Users\baris\Documents\College\Major Project\spai`

- `/inference`: The primary execution environment containing the cascaded pipeline and UI servers.
  - `/metadata`: Houses the C2PA and EXIF extraction modules.
  - `/sample_images`: A directory designed to hold `.jpg`/`.png` files. If populated, `app.py` dynamically builds an interactive testing gallery in the UI.
- `/spai`: The core ML library containing model definitions, data transforms, and config parsers.
- `/configs` & `/weights`: Stores YAML files and `.pth` weight checkpoints (e.g., `spai.yaml`, `spai.pth`).
- `/development`: A localized archive directory created to declutter the root. It safely houses `training/`, `tests/`, `data/`, and legacy source code without interfering with the inference runtime.

## 3. The Cascaded Inference Pipeline
The backend brain is centralized in `inference/pipeline.py` via the `InferencePipeline` class. The cascaded evaluation logic follows a strict hierarchy of operations:

### Phase 1: Cryptographic Provenance Verification (C2PA)
- **Module:** `inference/metadata/c2pa_detector.py`
- **Mechanism:** Executes the `c2patool_bin` binary via `subprocess` to extract cryptographic manifest data. It scans the parsed JSON for known AI injection strings (e.g., "midjourney", "openai", "adobe generative fill").
- **Reliability:** 100% definitive. If an AI signature is found here, the pipeline immediately halts and flags the image as **Synthetically Generated**.
- **Low-Level Detail:** Handles `[WinError 193]` gracefully. If the local binary is an incompatible Linux ELF file on a Windows host, the module catches the `OSError`, logs a safe warning, and bypasses the C2PA check rather than crashing the stack.

### Phase 2: Authentic Hardware Signatures (EXIF)
- **Module:** `inference/metadata/exif_detector.py`
- **Mechanism:** Parses raw camera headers using the `exifread` library. It searches for structured manufacturer tags (e.g., "Image Make", "Image Model").
- **Reliability:** High confidence for authentic photos. If valid camera hardware signatures are found without conflicting software editing tags (like "photoshop"), it flags the image as an **Authentic Capture**.

### Phase 3: Spectral Machine Learning Analysis (SPAI ML)
- **Mechanism:** If metadata is stripped, missing, or inconclusive, the image is passed to the PyTorch neural network.
- **Architecture:** The image is transformed into a tensor and processed through the SPAI feature extraction batch. The network outputs a raw sigmoid score between 0.0 and 1.0. 
- **Probabilistic Output:** Because deep learning analysis is statistical, the UI does not claim absolute certainty. Instead, it translates the score into a probabilistic layman explanation (e.g., "Probable AI Generation (85.0% Statistical Match)").

## 4. Frontend User Interface (`app.py`)
The frontend is powered by **Gradio** but uses the `gr.Blocks` API with custom CSS to mirror a highly professional, Google Material Design aesthetic (Google Sans typography, soft shadows, rounded white cards).

**Key Features:**
- **Metadata Preservation:** The `gr.Image` component has `sources=["upload"]` strictly enforced. Webcams are disabled because browser-based captures inherently strip EXIF/C2PA metadata, which would trigger false negatives.
- **Hardware Management:** Exposes explicit "Load Model" and "Unload Model" actions. This defers the initialization of the PyTorch model, allowing the app to boot instantly. Users can manually un-allocate GPU VRAM using `gc.collect()` and `torch.cuda.empty_cache()`.
- **Explicit Compute Selection:** Users can force execution on `CUDA` or `CPU`. It alerts the user if their PyTorch environment lacks CUDA bindings.
- **Professional Metadata Formatting:** Extracted C2PA/EXIF JSON data is natively injected into a `gr.JSON` output block for transparent, technical forensic review.
- **Sample Testing Integration:** Automatically hooks into the `/sample_images` directory to provide click-to-test functionality for product demonstrations.

## 5. Technical Specifications & Dependencies
- **Target OS:** Windows 11 / Linux compatible.
- **Python Version:** `3.11` (Recommended via Conda).
- **Core Dependencies:**
  - **Machine Learning:** `torch>=2.0.0` (Requires CUDA-enabled builds, e.g., `cu121`), `torchvision`, `numpy<2.0.0`, `scipy`.
  - **Vision & Augmentation:** `pillow`, `albumentations>=1.4.0`, `timm>=0.9.0`.
  - **Web & Interface:** `fastapi`, `uvicorn`, `python-multipart`, `gradio`.
  - **Forensics & Config:** `exifread`, `pyyaml`, `yacs`.

## 6. Known Context for Future AI Agents
When expanding on this project or writing reports, adhere to these operational truths:
1. **Terminology:** Never refer to the SPAI ML verdict as "100% AI". Use "Statistical Match" or "Probable Synthesized Media". Only C2PA can trigger definitive synthetically generated verdicts.
2. **Modularity:** The inference pipeline is completely decoupled from the training pipeline (which resides in `/development`). Do not attempt to load training configurations into the `InferencePipeline`.
3. **Environment Assumptions:** Always verify `torch.cuda.is_available()` when modifying the backend, as Windows environments frequently default to CPU-only PyTorch wheels.

# SPAI — Content Provenance Analyzer

Production fork of [SPAI](https://github.com/mever-team/spai) (CVPR 2025: *Any-Resolution AI-Generated Image Detection by Spectral Learning*), extended with a **cascaded inference pipeline**, Gradio UI, detection history analytics, and spectral explainability (XAI).

## Features

| Stage | Method | Outcome |
|-------|--------|---------|
| 1 | C2PA cryptographic provenance | Definitive AI verdict when generative signatures are present |
| 2 | EXIF camera metadata | High-confidence authentic capture when hardware tags match |
| 3 | Spectral ML (SPAI ViT) | Probabilistic score when metadata is missing or inconclusive |

The web app also logs every analysis to SQLite and exposes an **Analytics Dashboard** (trends, method mix, recent detections).

## Quick start

### 1. Environment

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # Linux/macOS
pip install -r requirements.txt
```

Use a **CUDA-enabled** PyTorch wheel if you want GPU inference (`pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121`).

### 2. One-shot setup (weights + DB + optional c2patool)

```bash
python scripts/setup.py
```

This downloads `weights/spai.pth` (~892 MB), initializes the SQLite history DB, copies a demo image into `inference/sample_images/`, and on Windows installs `c2patool.exe` into `inference/metadata/`.

Manual weight download only:

```bash
python scripts/download_weights.py
```

Manual alternative: [HuggingFace TFG-model](https://huggingface.co/aminasifar1/TFG-model/tree/main/spai/weights).

### 3. Run the UI

```bash
cd inference
python init_db.py    # optional; pipeline also auto-creates tables
python app.py
```

Open **http://127.0.0.1:7860** → **Analyzer** tab → **Load Model** → upload an image → **Analyze Image**.

Every analysis includes a **Forensic Analysis Report** (theoretical write-up covering C2PA, EXIF, spectral ML, and frequency-domain interpretation).

Optional: enable **FFT visualizations** for FFT/PSD plots (ML path only; spectral metrics still feed the report).

### 4. REST API (optional)

```bash
cd inference
uvicorn server:app --host 127.0.0.1 --port 7860
```

- `POST /api/detect` — multipart image upload, JSON pipeline result  
- `/ui` — lightweight Gradio mount on the same server  

Query params: `enable_xai=true` for spectral figures on ML detections (returned as `figure_png_base64`).

Other endpoints:

- `GET /api/health` — model loaded, device, CUDA availability  
- `POST /api/model/load` — JSON body `{"device": "cuda"}` optional  
- `POST /api/model/unload`  

`auto_load=true` (default) loads weights automatically when metadata is inconclusive.

Verify the stack:

```bash
python scripts/verify_inference.py
```

## C2PA on Windows

Phase 1 requires the [c2patool](https://github.com/contentauth/c2patool/releases) CLI. Either:

- Add `c2patool.exe` to your PATH, or  
- Copy `c2patool.exe` into `inference/metadata/`

Without it, the pipeline skips C2PA and falls through to EXIF / ML.

## Project layout

```
spai/                 Core ML library (models, data, config)
configs/spai.yaml     Model configuration
weights/spai.pth      Fine-tuned checkpoint (download separately)
inference/            Cascaded pipeline, Gradio app, DB, XAI
development/          Training scripts, tests, legacy data
```

## Training

Training code lives under `development/training/`. See `spai_project_understanding.md` and `module_implementation.txt` for architecture notes.

## Terminology

Only **C2PA** detections are reported as cryptographically verified synthetic media. ML outputs are **statistical matches** (probable AI / probable authentic), not absolute proof.

## License

Apache 2.0 (see `LICENSE`). Based on the mever-team SPAI release.

import os
import shutil
import tempfile
from typing import Optional

import gradio as gr
import torch
from fastapi import FastAPI, File, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from pipeline import InferencePipeline, serialize_detection_result

app = FastAPI(
    title="SPAI Detection API",
    description="Cascaded API for AI image detection (C2PA → EXIF → Spectral ML)",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

pipeline = InferencePipeline()


class ModelLoadRequest(BaseModel):
    device: Optional[str] = None  # "cuda" | "cpu"


@app.get("/api/health")
def health():
    return {
        "status": "ok",
        "model_loaded": pipeline.model is not None,
        "device": pipeline.device,
        "cuda_available": torch.cuda.is_available(),
    }


@app.post("/api/model/load")
def load_model(body: Optional[ModelLoadRequest] = None):
    device = body.device if body and body.device else None
    try:
        message = pipeline.load_model(target_device=device)
        return {"status": "loaded", "message": message, "device": pipeline.device}
    except Exception as exc:
        return JSONResponse(status_code=500, content={"error": str(exc)})


@app.post("/api/model/unload")
def unload_model():
    message = pipeline.unload_model()
    return {"status": "unloaded", "message": message}


@app.post("/api/detect")
async def detect_api(
    file: UploadFile = File(...),
    enable_xai: bool = Query(False),
    auto_load: bool = Query(
        True,
        description="Load the ML model when metadata is inconclusive and weights exist.",
    ),
):
    if not file.filename:
        return JSONResponse(status_code=400, content={"error": "No file uploaded"})

    temp_path = None
    try:
        fd, temp_path = tempfile.mkstemp(suffix=os.path.splitext(file.filename)[1])
        with os.fdopen(fd, "wb") as f:
            shutil.copyfileobj(file.file, f)

        logger_msg = None
        if auto_load and pipeline.model is None and os.path.isfile(pipeline.model_abs):
            try:
                pipeline.load_model()
            except Exception as exc:
                logger_msg = f"Auto-load failed: {exc}"

        result = pipeline.detect(temp_path, enable_xai=enable_xai)
        payload = serialize_detection_result(result)
        if logger_msg:
            payload["warning"] = logger_msg
        return payload

    except Exception as exc:
        return JSONResponse(status_code=500, content={"error": str(exc)})
    finally:
        if temp_path and os.path.exists(temp_path):
            try:
                os.remove(temp_path)
            except OSError:
                pass


def gradio_infer(image_path: str, enable_xai: bool = False):
    if not image_path:
        return "Please upload an image.", 0.0, "N/A"

    if pipeline.model is None and os.path.isfile(pipeline.model_abs):
        pipeline.load_model()

    res = pipeline.detect(image_path, enable_xai=enable_xai)
    info_str = (
        f"Detection Method: {res['details']['method'].upper()}\n"
        f"Details: {res['details']['info']}"
    )
    if res.get("processing_time_ms") is not None:
        info_str += f"\nProcessing: {res['processing_time_ms']} ms"
    return res["result"], res["score"], info_str


ui = gr.Interface(
    fn=gradio_infer,
    inputs=[
        gr.Image(type="filepath", label="Upload Image", sources=["upload"]),
        gr.Checkbox(label="Enable spectral XAI (ML only)", value=False),
    ],
    outputs=[
        gr.Text(label="Detection Result"),
        gr.Slider(minimum=0.0, maximum=1.0, label="AI probability", interactive=False),
        gr.Text(label="Metadata Details"),
    ],
    title="SPAI Cascaded Detector API",
    description="C2PA → EXIF → Spectral ML. Model auto-loads when weights are present.",
)

app = gr.mount_gradio_app(app, ui, path="/ui")

if __name__ == "__main__":
    import uvicorn

    uvicorn.run("server:app", host="127.0.0.1", port=7860, reload=True)

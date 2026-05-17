"""
inference/app.py
-----------------
Gradio frontend for the SPAI Cascaded Inference Pipeline.

New in this version
-------------------
- Forensic Analysis Report (theoretical Markdown) on every detection.
- Optional FFT/PSD visualizations when ML path + checkbox enabled.
- Analytics Dashboard tab backed by SQLite via database/analytics.py.
"""

import os
import torch
import gradio as gr
from pipeline import InferencePipeline



pipeline = InferencePipeline()

# ---------------------------------------------------------------------------
# Model control callbacks
# ---------------------------------------------------------------------------

def load_model_btn(device_choice):
    try:
        return pipeline.load_model(target_device=device_choice.lower())
    except Exception as e:
        return f"Error loading model on {device_choice}: {str(e)}"

def unload_model_btn():
    return pipeline.unload_model()

# ---------------------------------------------------------------------------
# Gauge HTML templates
# ---------------------------------------------------------------------------

empty_gauge = '''
<div style="display:flex;flex-direction:column;align-items:center;justify-content:center;padding:20px;">
    <h3 style="margin-bottom:20px;font-weight:500;color:#f1f5f9;text-shadow:0 0 10px rgba(255,255,255,0.1);">AI Probability</h3>
    <div style="position:relative;width:300px;height:150px;overflow:hidden;">
        <svg viewBox="0 0 100 50" style="width:300px;height:150px;overflow:visible;">
            <path d="M 10 50 A 40 40 0 0 1 90 50" fill="none" stroke="rgba(255,255,255,0.1)" stroke-width="12" stroke-linecap="round"/>
        </svg>
        <div style="position:absolute;bottom:0;left:50%;width:6px;height:110px;background-color:rgba(255,255,255,0.5);transform-origin:bottom center;transform:translateX(-50%) rotate(-90deg);border-radius:6px;"></div>
        <div style="position:absolute;bottom:-10px;left:50%;width:24px;height:24px;background-color:rgba(255,255,255,0.5);border-radius:50%;transform:translateX(-50%);"></div>
    </div>
    <div style="font-size:48px;font-weight:700;margin-top:20px;color:#475569;">--%</div>
</div>
'''

def _build_gauge(score: float, color: str) -> str:
    pct = score * 100
    dashoffset = 125.66 * (1 - score)
    rotation = -90 + (score * 180)
    return f'''
<div style="display:flex;flex-direction:column;align-items:center;justify-content:center;padding:20px;">
    <h3 style="margin-bottom:20px;font-weight:500;color:#f1f5f9;text-shadow:0 0 10px rgba(255,255,255,0.2);">AI Probability</h3>
    <div style="position:relative;width:300px;height:150px;overflow:hidden;filter:drop-shadow(0 0 10px {color}80);">
        <svg viewBox="0 0 100 50" style="width:300px;height:150px;overflow:visible;">
            <path d="M 10 50 A 40 40 0 0 1 90 50" fill="none" stroke="rgba(255,255,255,0.1)" stroke-width="12" stroke-linecap="round"/>
            <path d="M 10 50 A 40 40 0 0 1 90 50" fill="none" stroke="{color}" stroke-width="12" stroke-linecap="round"
                  stroke-dasharray="125.66" stroke-dashoffset="{dashoffset}"
                  style="transition:stroke-dashoffset 1.5s cubic-bezier(0.4,0.0,0.2,1);filter:drop-shadow(0 0 5px {color});"/>
        </svg>
        <div style="position:absolute;bottom:0;left:50%;width:6px;height:110px;background-color:#fff;transform-origin:bottom center;transform:translateX(-50%) rotate({rotation}deg);border-radius:6px;transition:transform 1.5s cubic-bezier(0.4,0.0,0.2,1);box-shadow:0 0 10px {color};"></div>
        <div style="position:absolute;bottom:-10px;left:50%;width:24px;height:24px;background-color:#fff;border-radius:50%;transform:translateX(-50%);box-shadow:0 0 10px {color};"></div>
    </div>
    <div style="font-size:48px;font-weight:700;margin-top:20px;color:{color};text-shadow:0 0 15px {color}80;">{pct:.1f}%</div>
</div>'''

# ---------------------------------------------------------------------------
# Main analysis callback
# ---------------------------------------------------------------------------

def analyze_image(image_path, enable_detailed_analysis=False):
    """
    Returns 6 values:
      verdict, gauge_html, method, metadata_json,
      freq_stats, forensic_report_md
    """
    if not image_path:
        return ("No image provided.", empty_gauge, "N/A",
                {"Error": "Please upload an image."}, {}, "")

    # Viz is loaded in a second UI step so Gradio is not blocked on FFT rendering.
    res = pipeline.detect(image_path, enable_xai=False)
    score   = res["score"]
    method  = res["details"]["method"].upper()
    info    = res["details"]["info"]
    manifest = res["details"].get("manifest", {})
    xai     = res.get("spectral_explanation", {})
    pct     = score * 100

    # Verdict text
    if method == "C2PA":
        verdict = "Synthetically Generated (Cryptographically Verified)"
        explanation = "Cryptographic provenance data (C2PA) definitively confirms this media was generated or significantly modified by artificial intelligence tools."
    elif method == "EXIF":
        verdict = "Authentic Capture (Metadata Verified)"
        explanation = "Original hardware signatures indicate this is an authentic photograph. No AI manipulation strings were detected in the metadata."
    elif method == "SPAI_ML":
        if score >= 0.8:
            verdict = f"Probable AI Generation ({pct:.1f}% Statistical Match)"
            explanation = "Spectral analysis indicates substantial structural anomalies consistent with deep learning generation models."
        elif score >= 0.5:
            verdict = f"Inconclusive / Possible AI ({pct:.1f}% Statistical Match)"
            explanation = "The image exhibits partial traits associated with artificial generation."
        elif score >= 0.2:
            verdict = f"Probable Authentic Capture ({pct:.1f}% AI Probability)"
            explanation = "The image structure is consistent with natural camera captures."
        else:
            verdict = f"Highly Probable Authentic Capture ({pct:.1f}% AI Probability)"
            explanation = "Spectral analysis aligns strongly with natural, unedited photographic distributions."
    else:
        verdict = "Analysis Inconclusive"
        explanation = "The system could not definitively analyze the media."

    metadata_json = {
        "Analysis Engine": method,
        "Conclusion": explanation,
        "Technical Details": info,
        "Raw Model Probability": f"{score:.4f}",
    }
    if manifest:
        metadata_json["Extracted Metadata"] = manifest
    proc_ms = res.get("processing_time_ms")
    if proc_ms is not None:
        metadata_json["Processing Time (ms)"] = proc_ms

    forensic = res.get("forensic_report") or {}
    if forensic.get("report_id"):
        metadata_json["Forensic Report ID"] = forensic["report_id"]
    if forensic.get("confidence_tier"):
        metadata_json["Confidence Tier"] = forensic["confidence_tier"]

    # Gauge color
    color = ("#ef4444" if score >= 0.8 else
             "#eab308" if score >= 0.5 else
             "#22c55e" if score >= 0.2 else "#3b82f6")
    gauge_html = _build_gauge(score, color)

    freq_stats = xai.get("frequency_stats", {}) or {
        k: xai[k] for k in ("high_freq_ratio", "spectral_entropy", "anomaly_score")
        if k in xai
    }
    forensic_md = forensic.get("markdown", "")

    return verdict, gauge_html, method, metadata_json, freq_stats, forensic_md



# ---------------------------------------------------------------------------
# CSS
# ---------------------------------------------------------------------------

custom_css = """
@import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;500;700&display=swap');

.gradio-container {
    background: transparent !important;
    border: none !important;
}

body {
    background-color: #020617 !important;
    background-image:
        radial-gradient(circle at 15% 50%, rgba(99, 102, 241, 0.25), transparent 40%),
        radial-gradient(circle at 85% 30%, rgba(192, 132, 252, 0.25), transparent 40%),
        radial-gradient(circle at 50% 80%, rgba(236, 72, 153, 0.2), transparent 45%),
        radial-gradient(circle at 80% 90%, rgba(14, 165, 233, 0.2), transparent 35%),
        linear-gradient(rgba(255,255,255,0.03) 1px, transparent 1px),
        linear-gradient(90deg, rgba(255,255,255,0.03) 1px, transparent 1px) !important;
    background-size: 100% 100%, 100% 100%, 100% 100%, 100% 100%, 50px 50px, 50px 50px;
    font-family: 'Outfit', sans-serif !important;
    color: #f1f5f9 !important;
}

body::before, body::after {
    content: '';
    position: fixed;
    border-radius: 50%;
    filter: blur(120px);
    z-index: -1;
    animation: floatOrb 20s infinite ease-in-out alternate;
    pointer-events: none;
}
body::before {
    width: 600px; height: 600px;
    background: rgba(99, 102, 241, 0.12);
    top: -100px; left: -100px;
}
body::after {
    width: 500px; height: 500px;
    background: rgba(236, 72, 153, 0.12);
    bottom: -100px; right: -100px;
    animation-delay: -10s;
}
@keyframes floatOrb {
    0%   { transform: translate(0, 0) scale(1); }
    50%  { transform: translate(100px, 50px) scale(1.2); }
    100% { transform: translate(-50px, 100px) scale(0.9); }
}

.container { max-width: 1100px; margin: auto; padding-top: 3rem; perspective: 1000px; }
.header { text-align: center; margin-bottom: 3rem; }
.header h1 {
    color: #ffffff !important;
    font-weight: 700 !important;
    font-size: 3.5rem !important;
    text-transform: uppercase;
    letter-spacing: 2px;
    background: linear-gradient(135deg, #60a5fa, #c084fc, #f472b6);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    margin-bottom: 0.5rem;
}
.header p { color: #94a3b8 !important; font-size: 1.2rem; }

.card {
    background: rgba(15, 23, 42, 0.6) !important;
    backdrop-filter: blur(16px) !important;
    -webkit-backdrop-filter: blur(16px) !important;
    border: 1px solid rgba(255,255,255,0.08) !important;
    border-radius: 24px !important;
    box-shadow: 0 15px 35px -10px rgba(0,0,0,0.7), inset 0 1px 0 rgba(255,255,255,0.1) !important;
    padding: 2rem !important;
    margin-bottom: 1.5rem;
    transition: transform 0.4s cubic-bezier(0.175,0.885,0.32,1.275), box-shadow 0.4s ease !important;
    transform-style: preserve-3d;
}
.card:hover {
    transform: translateY(-8px) rotateX(2deg) rotateY(-1deg) !important;
    box-shadow: 0 25px 50px -15px rgba(0,0,0,0.8), inset 0 1px 0 rgba(255,255,255,0.2), 0 0 30px rgba(99,102,241,0.3) !important;
}

.primary-btn {
    background: linear-gradient(135deg, #4f46e5 0%, #7c3aed 100%) !important;
    color: white !important; border-radius: 14px !important; border: none !important;
    font-weight: 600 !important; text-transform: uppercase; letter-spacing: 1px;
    padding: 12px 28px !important;
    box-shadow: 0 6px 0 #3b0764, 0 10px 20px rgba(124,58,237,0.4), inset 0 1px 0 rgba(255,255,255,0.2) !important;
    transition: all 0.15s ease !important; position: relative; top: 0;
}
.primary-btn:hover {
    box-shadow: 0 4px 0 #3b0764, 0 8px 15px rgba(124,58,237,0.5), inset 0 1px 0 rgba(255,255,255,0.3) !important;
    transform: translateY(2px) !important;
}
.primary-btn:active {
    box-shadow: 0 0px 0 #3b0764, 0 0px 5px rgba(124,58,237,0.3) !important;
    transform: translateY(6px) !important;
}

.secondary-btn {
    background: rgba(30,41,59,0.8) !important; color: #e2e8f0 !important;
    border-radius: 14px !important; border: 1px solid rgba(255,255,255,0.15) !important;
    font-weight: 600 !important; text-transform: uppercase; letter-spacing: 1px;
    padding: 12px 28px !important;
    box-shadow: 0 6px 0 #020617, 0 10px 20px rgba(0,0,0,0.3), inset 0 1px 0 rgba(255,255,255,0.05) !important;
    transition: all 0.15s ease !important; position: relative; top: 0;
}
.secondary-btn:hover {
    box-shadow: 0 4px 0 #020617, 0 8px 15px rgba(0,0,0,0.4), inset 0 1px 0 rgba(255,255,255,0.1) !important;
    transform: translateY(2px) !important;
}

.warning-text {
    color: #fca5a5 !important; font-size: 0.95em; margin-top: 0.8rem;
    background: rgba(239,68,68,0.15); padding: 12px 16px;
    border-radius: 12px; border-left: 4px solid #ef4444;
}

h1,h2,h3,h4,h5,h6,.markdown h1,.markdown h2,.markdown h3,.markdown h4 { color: #f8fafc !important; }
label, span.svelte-1gfkn6j { color: #cbd5e1 !important; font-weight: 500 !important; }
input, textarea, select { background: rgba(15,23,42,0.5) !important; border: 1px solid rgba(255,255,255,0.1) !important; color: white !important; border-radius: 8px !important; }
input:focus, textarea:focus, select:focus { border-color: #8b5cf6 !important; box-shadow: 0 0 0 2px rgba(139,92,246,0.2) !important; }

.upload-container, .image-container {
    border: 2px dashed rgba(99,102,241,0.3) !important;
    border-radius: 16px !important; background: rgba(2,6,23,0.3) !important;
    transition: all 0.3s ease !important;
}
.upload-container:hover, .image-container:hover {
    border-color: rgba(139,92,246,0.8) !important;
    background: rgba(2,6,23,0.5) !important;
    box-shadow: 0 0 30px rgba(139,92,246,0.15) inset !important;
}


"""

# ---------------------------------------------------------------------------
# Static JS
# ---------------------------------------------------------------------------

sample_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "sample_images")
os.makedirs(sample_dir, exist_ok=True)
sample_files = [os.path.join(sample_dir, f) for f in os.listdir(sample_dir)
                if f.lower().endswith(('.png', '.jpg', '.jpeg', '.webp'))]

cursor_js_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "static", "cursor-effects.js")
try:
    with open(cursor_js_path, "r", encoding="utf-8") as f:
        cursor_js_content = f.read()
except FileNotFoundError:
    cursor_js_content = ""

js_head = f"""
<script>{cursor_js_content}</script>
<script>
document.addEventListener('DOMContentLoaded', function() {{
    document.addEventListener('mousemove', function(e) {{
        const moveX = (e.clientX * -0.03);
        const moveY = (e.clientY * -0.03);
        document.body.style.backgroundPosition = `${{moveX}}px ${{moveY}}px`;
    }});
    if (!window.matchMedia("(any-pointer: coarse)").matches) {{
        if (window.cursoreffects && window.cursoreffects.followingDotCursor) {{
            window.cursoreffects.followingDotCursor({{ color: "#1a73e8" }});
        }}
    }}
}});
</script>
"""

# ---------------------------------------------------------------------------
# Gradio UI
# ---------------------------------------------------------------------------

with gr.Blocks() as ui:
    with gr.Column(elem_classes="container"):
        with gr.Column(elem_classes="header"):
            gr.Markdown("# Content Provenance Analyzer")
            gr.Markdown("Identify AI-generated images using C2PA, EXIF, and Spectral Analysis.")

        with gr.Row():
            with gr.Column(scale=1, elem_classes="card"):
                gr.Markdown("### Engine Configuration")
                device_choices = ["CUDA", "CPU"]
                default_device = "CUDA" if torch.cuda.is_available() else "CPU"
                device_dropdown = gr.Dropdown(choices=device_choices, value=default_device, label="Compute Device")
                if not torch.cuda.is_available():
                    gr.Markdown("<div class='warning-text'><b>⚠️ CUDA Not Detected:</b> Your PyTorch installation doesn't see your GPU. Loading CUDA will likely throw an error.</div>")
                with gr.Row():
                    load_btn   = gr.Button("Load Model",   elem_classes="primary-btn")
                    unload_btn = gr.Button("Unload Model", elem_classes="secondary-btn")
                status_text = gr.Textbox(label="System Status", value="Model not loaded. Fast metadata analysis available.", interactive=False)

            with gr.Column(scale=2, elem_classes="card"):
                gr.Markdown("### Input Media")
                image_input = gr.Image(type="filepath", label="Upload Image", sources=["upload"])
                enable_xai_checkbox = gr.Checkbox(
                    label="FFT visualizations (~1s, runs in parallel with ML; cached on re-analyze)",
                    value=False,
                )
                analyze_btn = gr.Button("Analyze Image", elem_classes="primary-btn")

        # Sample images
        if sample_files:
            with gr.Column(elem_classes="card"):
                gr.Markdown("### Sample Media Testing")
                gr.Examples(examples=sample_files, inputs=image_input,
                            label="Select a sample image to test the analyzer pipeline")
        else:
            with gr.Column(elem_classes="card"):
                gr.Markdown("### Sample Media Testing")
                gr.Markdown(f"*(No sample images found. Populate `{sample_dir}` with images to test them here)*")

        # Results
        with gr.Column(elem_classes="card"):
            gr.Markdown("### Analysis Results")
            result_output = gr.Textbox(label="Verdict", text_align="center")
            gauge_html    = gr.HTML(value=empty_gauge)
            method_output = gr.Textbox(label="Detection Method Used", interactive=False)

            with gr.Accordion("Detailed Analysis", open=False):
                metadata_output = gr.JSON()

            # --- Spectral XAI Accordion ---
            with gr.Accordion("📋 Forensic Analysis Report", open=True):
                gr.Markdown(
                    "*Theoretical report: C2PA, EXIF, spectral ML, and frequency-domain "
                    "interpretation. Generated on every analysis.*"
                )
                forensic_report_md = gr.Markdown(value="*Run an analysis to generate the report.*")

            with gr.Accordion("🔭 Frequency-Domain Visualizations", open=False):
                xai_notice = gr.HTML(
                    value="<div style='color:#94a3b8;padding:1rem;'>"
                          "FFT/PSD plots appear when the ML path is used and visualizations are enabled.</div>"
                )
                xai_plot = gr.Image(
                    label="FFT / PSD / Anomaly Overlay",
                    visible=False,
                    interactive=False,
                    height=280,
                    type="filepath",
                )
                xai_stats = gr.JSON(label="Spectral Metrics", visible=False)

    # -----------------------------------------------------------------------
    # Event handlers
    # -----------------------------------------------------------------------

    load_btn.click(fn=load_model_btn, inputs=[device_dropdown], outputs=[status_text])
    unload_btn.click(fn=unload_model_btn, inputs=[], outputs=[status_text])

    method_state = gr.State("")

    def _analyze_core(image_path, enable_detailed_analysis):
        verdict, gauge, method, meta, freq_stats, forensic_md = analyze_image(
            image_path, enable_detailed_analysis
        )
        is_ml = method == "SPAI_ML"
        has_spectral = bool(freq_stats)

        if enable_detailed_analysis and is_ml:
            notice = (
                "<div style='color:#94a3b8;padding:1rem;'>"
                "⏳ Loading frequency-domain plot…</div>"
            )
        elif is_ml:
            notice = (
                "<div style='color:#94a3b8;padding:1rem;'>"
                "Enable FFT visualizations to view frequency-domain plots.</div>"
            )
        else:
            notice = (
                "<div style='color:#94a3b8;padding:1rem;'>"
                "Frequency plots apply to the ML path; see the forensic report.</div>"
            )

        return (
            verdict, gauge, method, meta,
            forensic_md or "*No report generated.*",
            notice,
            gr.update(value=None, visible=False),
            gr.update(value=freq_stats if freq_stats else {}, visible=is_ml and has_spectral),
            method,
        )

    def _load_frequency_viz(image_path, enable_detailed_analysis, method):
        if not enable_detailed_analysis or method != "SPAI_ML" or not image_path:
            return gr.update(visible=False), gr.update()
        try:
            spec = pipeline.load_spectral_visualization(image_path)
        except Exception as exc:
            return gr.update(visible=True), gr.update(value={"error": str(exc)}, visible=True)
        path = spec.get("figure_path")
        stats = spec.get("frequency_stats") or {
            k: spec[k] for k in ("high_freq_ratio", "spectral_entropy", "anomaly_score") if k in spec
        }
        if not path:
            return gr.update(visible=True), gr.update(value={"error": "Viz failed."}, visible=True)
        return gr.update(value=path, visible=True), gr.update(value=stats, visible=True)

    analyze_btn.click(
        fn=_analyze_core,
        inputs=[image_input, enable_xai_checkbox],
        outputs=[
            result_output, gauge_html, method_output, metadata_output,
            forensic_report_md, xai_notice, xai_plot, xai_stats, method_state,
        ],
    ).then(
        fn=_load_frequency_viz,
        inputs=[image_input, enable_xai_checkbox, method_state],
        outputs=[xai_plot, xai_stats],
        show_progress="hidden",
    )



# ---------------------------------------------------------------------------
# Launch
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    ui.launch(
        server_name="127.0.0.1",
        server_port=7860,
        share=False,
        css=custom_css,
        head=js_head,
        theme=gr.themes.Base(),
    )

from __future__ import annotations

import os
import uuid
import json
import shutil
from typing import Optional, Dict, Any

from fastapi import FastAPI, UploadFile, File, Form, Request
from fastapi.responses import HTMLResponse, RedirectResponse, FileResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from .pipeline.enhanced_pipeline import process_video_enhanced
from .pipeline.schemas import PipelineConfig, DeviceType

APP_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
APP_DIR = os.path.dirname(__file__)
DATA_DIR = os.path.join(APP_ROOT, "data")
UPLOADS_DIR = os.path.join(DATA_DIR, "uploads")
OUTPUTS_DIR = os.path.join(DATA_DIR, "outputs")
os.makedirs(UPLOADS_DIR, exist_ok=True)
os.makedirs(OUTPUTS_DIR, exist_ok=True)

app = FastAPI(title="Smart SpeedUp", version="0.1.0")
app.mount("/static", StaticFiles(directory=os.path.join(APP_DIR, "static")), name="static")
templates = Jinja2Templates(directory=os.path.join(APP_DIR, "templates"))

# Load presets
PRESETS_PATH = os.path.join(APP_DIR, "presets.json")
with open(PRESETS_PATH, 'r') as f:
    PRESETS = json.load(f)


def persist_upload(file: UploadFile, dest_path: str):
    with open(dest_path, "wb") as out:
        shutil.copyfileobj(file.file, out)


@app.get("/", response_class=HTMLResponse)
async def index(request: Request):
    return templates.TemplateResponse("premium-index-fixed.html", {
        "request": request,
        "presets": PRESETS
    })

@app.get("/test", response_class=HTMLResponse)
async def simple_test(request: Request):
    return templates.TemplateResponse("simple-test.html", {
        "request": request
    })

@app.get("/minimal", response_class=HTMLResponse)
async def minimal_test(request: Request):
    return templates.TemplateResponse("minimal.html", {
        "request": request
    })

@app.get("/debug")
async def debug_info():
    import os
    return {
        "status": "Server is working",
        "templates_dir": os.path.exists("app/templates"),
        "static_dir": os.path.exists("app/static"),
        "premium_css": os.path.exists("app/static/premium-styles.css"),
        "premium_html": os.path.exists("app/templates/premium-index.html"),
        "presets_count": len(PRESETS)
    }

@app.get("/basic", response_class=HTMLResponse)
async def basic_working(request: Request):
    return templates.TemplateResponse("basic-working.html", {
        "request": request,
        "presets": PRESETS
    })

@app.get("/full", response_class=HTMLResponse)
async def full_version(request: Request):
    return templates.TemplateResponse("premium-index-fixed.html", {
        "request": request,
        "presets": PRESETS
    })

@app.get("/working", response_class=HTMLResponse)
async def working_page(request: Request):
    """Serve the guaranteed working version"""
    return templates.TemplateResponse("working-index.html", {
        "request": request,
        "presets": PRESETS
    })

@app.get("/premium", response_class=HTMLResponse)
async def premium_page(request: Request):
    """Serve the fixed premium version"""
    return templates.TemplateResponse("premium-index-fixed.html", {
        "request": request,
        "presets": PRESETS
    })


@app.post("/process", response_class=HTMLResponse)
async def process(
    request: Request,
    video: UploadFile = File(...),
    preset: str = Form("default"),
    # Advanced overrides (optional)
    whisper_model: Optional[str] = Form(None),
    ocr_languages: Optional[str] = Form(None),
    roi_detection: Optional[bool] = Form(None),
    repeat_thresh: Optional[float] = Form(None),
    silence_thresh: Optional[float] = Form(None),
    max_speed: Optional[float] = Form(None),
    force_speedup_on_writing: Optional[bool] = Form(False),
    force_speed_entire: float = Form(0.0),
):
    vid_id = str(uuid.uuid4())
    in_path = os.path.join(UPLOADS_DIR, f"{vid_id}_{video.filename}")
    out_path = os.path.join(OUTPUTS_DIR, f"{vid_id}_processed.mp4")
    persist_upload(video, in_path)

    # Load preset configuration
    preset_config = PRESETS.get(preset, PRESETS["default"])
    
    # Build configuration with overrides
    config = PipelineConfig(
        whisper_model=whisper_model or preset_config.get("whisper_model", "tiny"),
        whisper_device=DeviceType.CPU,
        whisper_language=preset_config.get("whisper_language"),
        ocr_languages=ocr_languages.split(",") if ocr_languages else preset_config.get("ocr_languages", ["en"]),
        gpu_ocr=False,
        
        fps_ocr_base=preset_config.get("fps_ocr_base", 4.0),
        fps_ocr_writing=preset_config.get("fps_ocr_writing", 8.0),
        ocr_upscale=preset_config.get("ocr_upscale", 1.6),
        roi_detection=roi_detection if roi_detection is not None else preset_config.get("roi_detection", True),
        downscale_width=preset_config.get("downscale_width", 1280),
        
        min_write_duration=preset_config.get("min_write_duration", 0.6),
        text_growth_start=preset_config.get("text_growth_start", 0.12),
        text_growth_stop=preset_config.get("text_growth_stop", 0.08),
        edge_weight=preset_config.get("edge_weight", 0.50),
        ssim_weight=preset_config.get("ssim_weight", 0.30),
        ema_alpha=preset_config.get("ema_alpha", 0.3),
        stability_variance_thresh=preset_config.get("stability_variance_thresh", 0.02),
        stability_min_duration=preset_config.get("stability_min_duration", 0.6),
        
        repeat_thresh=repeat_thresh if repeat_thresh is not None else preset_config.get("repeat_thresh", 70.0),
        silence_thresh=silence_thresh if silence_thresh is not None else preset_config.get("silence_thresh", 0.75),
        max_speed=max_speed if max_speed is not None else preset_config.get("max_speed", 3.0),
        
        static_slide_threshold=preset_config.get("static_slide_threshold", 0.8),
        intro_outro_duration=preset_config.get("intro_outro_duration", 10.0),
        
        loudness_normalize=preset_config.get("loudness_normalize", False),
        crossfade_duration=preset_config.get("crossfade_duration", 0.05),
        
        enable_caching=preset_config.get("enable_caching", True),
        save_artifacts=True,
        
        force_speedup_on_writing=bool(force_speedup_on_writing),
        force_speed_entire=force_speed_entire,
        verbose=False,
    )

    steps: list[dict[str, Any]] = []

    def progress(event: str, payload: Dict[str, Any]):
        steps.append({"event": event, "payload": payload})

    result = process_video_enhanced(in_path, out_path, config=config, progress_callback=progress)

    return templates.TemplateResponse(
        "premium-result.html",
        {
            "request": request,
            "input_path": in_path,
            "output_path": out_path,
            "input_video_url": f"/download?path={in_path}",
            "output_video_url": f"/download?path={out_path}",
            "steps": steps,
            "segments": [(s.start, s.end, s.speed) for s in result.speed_segments],
            "result": result,
            "preset_used": preset,
        },
    )


@app.get("/download")
async def download(path: str):
    abs_path = os.path.abspath(path)
    if not abs_path.startswith(DATA_DIR):
        return HTMLResponse("Invalid path", status_code=400)
    return FileResponse(abs_path, filename=os.path.basename(abs_path), media_type="video/mp4")


def create_app():
    return app



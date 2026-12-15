from __future__ import annotations

import base64
import json
import logging
import os
import secrets
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

from fastapi import Depends, FastAPI, File, Header, HTTPException, Query, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import JSONResponse

from analysis import InvalidImageError, ModelNotLoadedError, from_env

logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO"), format="%(asctime)s %(levelname)s %(name)s: %(message)s")

API_KEY = os.getenv("AI_SERVICE_API_KEY") or None
MAX_FILE_SIZE = int(os.getenv("MAX_FILE_SIZE_MB", "10")) * 1024 * 1024
ALLOWED_TYPES = {"image/jpeg", "image/png", "image/webp"}
# Every Grad-CAM /predict returns is also written here as PNG + JSON. Empty = do not save.
GRAD_CAM_DIR = os.getenv("GRAD_CAM_DIR", "").strip()
ROOT = Path(__file__).resolve().parent.parent

logger = logging.getLogger("core.main")

model = from_env()


@asynccontextmanager
async def lifespan(_: FastAPI):
    await run_in_threadpool(model.load)
    yield


app = FastAPI(title="RetinaCare AI", version="1.0.0", lifespan=lifespan)


def require_key(x_api_key: str | None = Header(default=None)) -> None:
    if API_KEY and not (x_api_key and secrets.compare_digest(x_api_key, API_KEY)):
        raise HTTPException(status_code=401, detail="Invalid or missing API key")


@app.get("/")
def root():
    return {"service": "retinacare-ai", "docs": "/docs"}


@app.get("/health", dependencies=[Depends(require_key)])
def health():
    body = {"status": "ok" if model.loaded else "model_not_loaded", "model_version": model.version, "device": str(model.device)}
    if model.stage2 is not None:
        # Stage 2 being down does not fail /health: Stage 1 still answers, with stage2 = null.
        body["stage2"] = {"loaded": model.stage2.loaded, "error": model.stage2.error}
    if not model.loaded:
        body["error"] = model.error
        return JSONResponse(status_code=503, content=body)
    return body


@app.get("/model-info", dependencies=[Depends(require_key)])
def model_info():
    return model.info()


@app.post("/predict", dependencies=[Depends(require_key)])
async def predict(
    file: UploadFile = File(...),
    grad_cam: bool = Query(default=True),
    mode: Literal["full", "stage1", "stage2"] = Query(
        default="full",
        description="full = Stage 1, then Stage 2 when DR is found; stage1 = Stage 1 only; stage2 = DR grade only",
    ),
):
    if file.content_type and file.content_type not in ALLOWED_TYPES:
        raise HTTPException(status_code=400, detail="Only JPEG, PNG and WEBP images are allowed")
    data = await file.read(MAX_FILE_SIZE + 1)
    await file.close()
    if not data:
        raise HTTPException(status_code=400, detail="The uploaded file is empty")
    if len(data) > MAX_FILE_SIZE:
        raise HTTPException(status_code=413, detail=f"Image must not exceed {MAX_FILE_SIZE // (1024 * 1024)} MB")

    try:
        result = await run_in_threadpool(model.predict, data, mode=mode, grad_cam=grad_cam)
    except InvalidImageError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except ModelNotLoadedError as exc:
        raise HTTPException(status_code=503, detail=f"Model is not loaded: {exc}") from exc

    if GRAD_CAM_DIR and (result.get("grad_cam_png_base64") or (result.get("stage2") or {}).get("grad_cam_png_base64")):
        await run_in_threadpool(save_grad_cam, result, file.filename)
    return result


def save_grad_cam(result: dict, filename: str | None) -> None:
    """Write the overlay and the result (without the base64) to GRAD_CAM_DIR. Never fails the request."""
    try:
        out = Path(GRAD_CAM_DIR)
        if not out.is_absolute():
            out = ROOT / out
        out.mkdir(parents=True, exist_ok=True)
        stem = Path(filename or "upload").stem.replace(" ", "_")[:40]
        name = f"{time.strftime('%Y%m%d-%H%M%S')}_{stem}_{result.get('grad_cam_class') or result.get('mode', 'X')}_{uuid.uuid4().hex[:6]}"
        if result.get("grad_cam_png_base64"):
            (out / f"{name}.png").write_bytes(base64.b64decode(result["grad_cam_png_base64"]))
        meta = {k: v for k, v in result.items() if k != "grad_cam_png_base64"}
        stage2 = result.get("stage2") or {}
        if stage2.get("grad_cam_png_base64"):
            (out / f"{name}_stage2_L{stage2['level']}.png").write_bytes(base64.b64decode(stage2["grad_cam_png_base64"]))
            meta["stage2"] = {k: v for k, v in stage2.items() if k != "grad_cam_png_base64"}
        (out / f"{name}.json").write_text(json.dumps(meta, indent=2))
        logger.info("Saved Grad-CAM to %s", out / name)
    except Exception as exc:
        logger.error("Could not save Grad-CAM: %s", exc)

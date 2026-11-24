"""FastAPI backend cho demo web phân đoạn polyp Kvasir-SEG (§8.2–§8.3)."""
from __future__ import annotations

import io
import os
from contextlib import asynccontextmanager

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image, UnidentifiedImageError

from server.registry import ModelRegistry
from src.infer import predict_image

MAX_UPLOAD_BYTES = 10 * 1024 * 1024  # 10 MB (§8.3)
ALLOWED_CONTENT_TYPES = {
    "image/jpeg",
    "image/jpg",
    "image/png",
    "image/webp",
    "image/bmp",
    "application/octet-stream",
}


def _cors_settings() -> tuple[list[str], str | None]:
    origins = ["http://localhost:3000", "http://127.0.0.1:3000"]
    extra = os.getenv("ALLOWED_ORIGINS", "")
    for item in extra.split(","):
        origin = item.strip()
        if origin and origin not in origins:
            origins.append(origin)

    raw_regex = os.getenv("ALLOWED_ORIGIN_REGEX", r"https://.*\.vercel\.app")
    origin_regex = raw_regex.strip() or None
    return origins, origin_regex


async def _read_upload_limited(file: UploadFile, max_bytes: int = MAX_UPLOAD_BYTES) -> bytes:
    chunks: list[bytes] = []
    total = 0
    while True:
        chunk = await file.read(1024 * 1024)
        if not chunk:
            break
        total += len(chunk)
        if total > max_bytes:
            raise HTTPException(
                status_code=413,
                detail=f"File vượt quá giới hạn {max_bytes // (1024 * 1024)} MB.",
            )
        chunks.append(chunk)
    data = b"".join(chunks)
    if not data:
        raise HTTPException(status_code=400, detail="File rỗng.")
    return data


@asynccontextmanager
async def lifespan(app: FastAPI):
    registry = ModelRegistry()
    registry.load_all()
    app.state.registry = registry
    yield


app = FastAPI(
    title="MedSeg Polyp Segmentation API",
    version="0.1.0",
    lifespan=lifespan,
)

_origins, _origin_regex = _cors_settings()
app.add_middleware(
    CORSMiddleware,
    allow_origins=_origins,
    allow_origin_regex=_origin_regex,
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
)


def _get_registry(request: Request) -> ModelRegistry:
    registry = getattr(request.app.state, "registry", None)
    if registry is None:
        raise HTTPException(status_code=503, detail="Server đang khởi tạo mô hình.")
    return registry


@app.get("/health")
def health(request: Request) -> dict:
    registry = _get_registry(request)
    return {
        "status": "ok",
        "models_loaded": registry.available_ids(),
        "device": registry.device,
    }


@app.get("/models")
def models(request: Request) -> dict:
    registry = _get_registry(request)
    return {"models": registry.list_metadata()}


@app.post("/predict")
async def predict(
    request: Request,
    file: UploadFile = File(...),
    model: str = Form("unet_r34"),
    threshold: float = Form(0.5, ge=0.0, le=1.0),
) -> dict:
    registry = _get_registry(request)
    loaded = registry.get(model)
    if loaded is None:
        raise HTTPException(
            status_code=400,
            detail=f"Mô hình {model!r} không khả dụng. Hiện có: {registry.available_ids()}",
        )

    if file.content_type and file.content_type.lower() not in ALLOWED_CONTENT_TYPES:
        raise HTTPException(
            status_code=400,
            detail=f"Định dạng content-type không hỗ trợ: {file.content_type}",
        )

    raw = await _read_upload_limited(file)
    try:
        with Image.open(io.BytesIO(raw)) as im:
            im.load()
            rgb = im.convert("RGB")
    except (UnidentifiedImageError, OSError) as exc:
        raise HTTPException(status_code=400, detail="Định dạng ảnh không hợp lệ.") from exc

    return await run_in_threadpool(
        predict_image,
        loaded.model,
        rgb,
        model_name=model,
        threshold=threshold,
        img_size=registry.img_size,
        device=registry.device,
    )

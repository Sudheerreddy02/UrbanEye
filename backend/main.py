"""
Urban Asset Intelligence — FastAPI Backend  (main.py)
Run:   uvicorn main:app --reload --host 0.0.0.0 --port 8000
"""
import io, gc, json, time, base64, logging
from pathlib import Path
from typing import Optional, Dict, Any

import cv2
import numpy as np
from PIL import Image

import torch
import torch.nn.functional as F
from torch.cuda.amp import autocast

from fastapi import FastAPI, File, UploadFile, HTTPException, Query, Body
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse

from inference import UrbanAssetInference, compute_asset_metadata, mask_to_geojson

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
log = logging.getLogger("urban_asset_api")

app = FastAPI(
    title="Urban Asset Intelligence API",
    description="AI-powered urban infrastructure detection",
    version="1.0.0",
    docs_url="/api/docs",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

inferrer: Optional[UrbanAssetInference] = None
MODEL_PATH = Path("best_segformer.pth")
MODEL_NAME = "nvidia/segformer-b2-finetuned-ade-512-512"


@app.on_event("startup")
async def load_model():
    global inferrer
    log.info("Loading SegFormer model...")
    t0 = time.time()
    try:
        inferrer = UrbanAssetInference(
            model_name=MODEL_NAME,
            checkpoint_path=MODEL_PATH if MODEL_PATH.exists() else None,
        )
        log.info(f"Model ready in {time.time()-t0:.1f}s  device={inferrer.device}")
    except Exception as e:
        log.error(f"Model load failed: {e}")
        raise


@app.on_event("shutdown")
async def cleanup():
    global inferrer
    del inferrer
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


# ── Helpers ────────────────────────────────────────────────────────
MAX_FILE_BYTES = 200 * 1024 * 1024   # 200 MB

def _check_model():
    if not inferrer:
        raise HTTPException(503, "Model not loaded — try again shortly.")

async def _read_image(file: UploadFile) -> np.ndarray:
    """Validate, read and decode uploaded image to RGB numpy array."""
    raw = await file.read()
    if len(raw) > MAX_FILE_BYTES:
        raise HTTPException(413, "File too large (max 200 MB)")
    try:
        pil = Image.open(io.BytesIO(raw)).convert("RGB")
        return np.array(pil)
    except Exception as e:
        raise HTTPException(400, f"Cannot decode image: {e}")

def _to_b64(arr: np.ndarray) -> str:
    pil = Image.fromarray(arr.astype(np.uint8))
    buf = io.BytesIO()
    pil.save(buf, format="PNG", optimize=True)
    return base64.b64encode(buf.getvalue()).decode()


# ── Health ─────────────────────────────────────────────────────────
@app.get("/api/health")
async def health():
    gpu_mem = None
    if torch.cuda.is_available():
        used  = torch.cuda.memory_allocated() / 1e9
        total = torch.cuda.get_device_properties(0).total_memory / 1e9
        gpu_mem = {"used_gb": round(used,2), "total_gb": round(total,2)}
    return {
        "status":       "ok",
        "model_loaded": inferrer is not None,
        "device":       str(inferrer.device) if inferrer else "unloaded",
        "gpu_memory":   gpu_mem,
    }


# ── Main detection endpoint ────────────────────────────────────────
@app.post("/api/detect")
async def detect(
    file:         UploadFile = File(...),
    pixel_size_m: float = Query(0.5,  ge=0.05, le=10.0),
    tile_size:    int   = Query(512,  ge=256,  le=1024),
    stride:       int   = Query(384,  ge=128,  le=1024),
):
    """
    Upload satellite/drone image → overlay PNG + mask PNG + GeoJSON + stats.
    Returns base64-encoded images so the frontend can display without CORS issues.
    """
    _check_model()
    image = await _read_image(file)
    H, W  = image.shape[:2]
    log.info(f"Detecting: {file.filename}  {W}×{H}")

    t0 = time.time()
    try:
        pred_mask, overlay = inferrer.predict_with_overlay(image, tile_size, stride)
    except Exception as e:
        log.error(f"Inference error: {e}")
        raise HTTPException(500, f"Inference failed: {e}")

    elapsed_ms  = (time.time() - t0) * 1000
    meta        = compute_asset_metadata(pred_mask, pixel_size_m, (H, W))
    gj          = mask_to_geojson(pred_mask)
    colored     = inferrer.colorize_mask(pred_mask)

    log.info(f"Done in {elapsed_ms:.0f}ms — {len(meta)} classes")
    return {
        "success":            True,
        "processing_time_ms": round(elapsed_ms, 1),
        "image_size":         {"width": W, "height": H},
        "overlay_b64":        _to_b64(overlay),
        "mask_b64":           _to_b64(colored),
        "summary":            meta,
        "geojson":            gj,
        "pixel_size_m":       pixel_size_m,
    }


# ── GeoJSON download ────────────────────────────────────────────────
@app.post("/api/export/geojson")
async def export_geojson(file: UploadFile = File(...)):
    _check_model()
    image     = await _read_image(file)
    pred_mask = inferrer.predict(image)
    gj        = mask_to_geojson(pred_mask)
    content   = json.dumps(gj, indent=2)
    return StreamingResponse(
        io.BytesIO(content.encode()),
        media_type="application/geo+json",
        headers={"Content-Disposition": 'attachment; filename="detections.geojson"'},
    )


# ── Change detection ────────────────────────────────────────────────
@app.post("/api/change-detect")
async def change_detect(
    before: UploadFile = File(...),
    after:  UploadFile = File(...),
):
    """
    Two images → highlighted change overlay.
    Green = new assets appeared. Red = assets removed.
    ✅ FIXED: was f.file.read() (sync) — now correctly await file.read()
    """
    _check_model()

    img_before = await _read_image(before)   # ✅ async await
    img_after  = await _read_image(after)    # ✅ async await

    # Resize after to match before if needed
    if img_before.shape[:2] != img_after.shape[:2]:
        img_after = cv2.resize(
            img_after,
            (img_before.shape[1], img_before.shape[0]),
            interpolation=cv2.INTER_LINEAR,
        )

    pred_b = inferrer.predict(img_before)
    pred_a = inferrer.predict(img_after)

    changed      = (pred_b != pred_a)
    changed_pct  = float(changed.sum()) / changed.size * 100

    canvas      = img_after.copy().astype(float)
    new_mask    = changed & (pred_b == 0) & (pred_a != 0)
    rem_mask    = changed & (pred_b != 0) & (pred_a == 0)
    canvas[new_mask] = canvas[new_mask] * 0.3 + np.array([0,  255, 80 ]) * 0.7
    canvas[rem_mask] = canvas[rem_mask] * 0.3 + np.array([255, 50, 50 ]) * 0.7

    meta_b = compute_asset_metadata(pred_b)
    meta_a = compute_asset_metadata(pred_a)

    new_assets, removed_assets = {}, {}
    for cls in set(list(meta_b) + list(meta_a)):
        cnt_b = meta_b.get(cls, {}).get("count", 0)
        cnt_a = meta_a.get(cls, {}).get("count", 0)
        delta = cnt_a - cnt_b
        if   delta > 0: new_assets[cls]     = delta
        elif delta < 0: removed_assets[cls] = abs(delta)

    return {
        "new_assets":     new_assets,
        "removed_assets": removed_assets,
        "changed_pct":    round(changed_pct, 2),
        "overlay_b64":    _to_b64(canvas.clip(0, 255).astype(np.uint8)),
    }


# ── DIGIT Urban Asset Registry push (bonus feature) ───────────────
@app.post("/api/digit/push")
async def digit_push(
    tenant_id: str = Body(...),
    summary:   Dict[str, Any] = Body(...),
):
    """
    Mock DIGIT Urban Asset Registry push.
    In production: replace the mock with real DIGIT API calls.
    Endpoint: https://urban.digit.org/asset-registry/v1/create
    """
    if not summary:
        raise HTTPException(400, "No detection summary to push")

    records = []
    for cls_name, data in summary.items():
        if data.get("count", 0) == 0:
            continue
        records.append({
            "tenantId":      tenant_id,
            "assetType":     cls_name.upper(),
            "count":         data["count"],
            "totalArea":     data["total_area_m2"],
            "source":        "URBANEYE_AI_DETECTION",
            "status":        "ACTIVE",
            "auditDetails":  {
                "createdBy":   "urbaneye-api",
                "createdTime": int(time.time() * 1000),
            },
        })

    # ── Mock DIGIT API call ──────────────────────────────────────
    # In production, replace this with:
    # async with httpx.AsyncClient() as client:
    #     for rec in records:
    #         await client.post(
    #             f"https://urban.digit.org/asset-registry/v1/create",
    #             json={"RequestInfo": {...}, "Assets": [rec]},
    #         )

    log.info(f"[DIGIT] Mock push → tenant={tenant_id}, records={len(records)}")

    return {
        "success":      True,
        "tenant_id":    tenant_id,
        "pushed_count": len(records),
        "endpoint":     "https://urban.digit.org/asset-registry/v1/create (mock)",
        "records":      records,
    }


# ── Class metadata ─────────────────────────────────────────────────
@app.get("/api/classes")
async def get_classes():
    return {"classes": [
        {"id":0,"name":"background", "color":"#080b10"},
        {"id":1,"name":"building",   "color":"#f97316"},
        {"id":2,"name":"water",      "color":"#22d3ee"},
        {"id":3,"name":"vegetation", "color":"#22c55e"},
        {"id":4,"name":"park",       "color":"#84cc16"},
        {"id":5,"name":"vehicle",    "color":"#a855f7"},
        {"id":6,"name":"road",       "color":"#eab308"},
    ]}
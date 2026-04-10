"""
inference.py — UrbanAsset detection engine
Handles model loading, sliding-window inference, post-processing.
"""

import cv2
import json
import numpy as np
from pathlib import Path
from typing import Optional, Tuple

import torch
import torch.nn.functional as F
from torch.cuda.amp import autocast
import albumentations as A
from albumentations.pytorch import ToTensorV2
from transformers import SegformerForSemanticSegmentation


# ── Constants ──────────────────────────────────────────────────────
NUM_CLASSES = 7
IGNORE_IDX  = 255

CLASS_NAMES = [
    "background", "building", "water",
    "vegetation", "park", "vehicle", "road",
]

# RGB overlay colors per class
CLASS_COLORS = np.array([
    [10,  13,  18 ],   # 0 background  — near-black
    [249, 115, 22 ],   # 1 building    — orange
    [34,  211, 238],   # 2 water       — cyan
    [34,  197, 94 ],   # 3 vegetation  — green
    [132, 204, 22 ],   # 4 park        — lime
    [168, 85,  247],   # 5 vehicle     — purple
    [234, 179, 8  ],   # 6 road        — amber
], dtype=np.uint8)

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]


def _build_val_transform(tile_size: int = 512) -> A.Compose:
    return A.Compose([
        A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ToTensorV2(),
    ])


class UrbanAssetInference:
    """
    Wraps SegFormer for end-to-end urban asset detection.
    Handles: model loading, sliding window, overlay generation.
    """

    def __init__(
        self,
        model_name: str = "nvidia/segformer-b2-finetuned-ade-512-512",
        checkpoint_path: Optional[Path] = None,
        num_classes: int = NUM_CLASSES,
    ):
        self.num_classes = num_classes
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # Load SegFormer
        self.model = SegformerForSemanticSegmentation.from_pretrained(
            model_name,
            num_labels=num_classes,
            id2label={i: n for i, n in enumerate(CLASS_NAMES)},
            label2id={n: i for i, n in enumerate(CLASS_NAMES)},
            ignore_mismatched_sizes=True,
        )

        # Load fine-tuned weights if available
        if checkpoint_path and Path(checkpoint_path).exists():
            ckpt = torch.load(checkpoint_path, map_location=self.device)
            state = ckpt.get("state_dict", ckpt)
            self.model.load_state_dict(state, strict=False)
            print(f"[inference] Loaded checkpoint: {checkpoint_path}")
        else:
            print("[inference] No checkpoint — using pretrained weights (demo mode)")

        self.model = self.model.to(self.device)
        self.model.eval()

        # Compile for speed if PyTorch >= 2.0
        # try:
        #     self.model = torch.compile(self.model, mode="reduce-overhead")
        #     print("[inference] Model compiled (torch.compile) ✓")
        # except Exception:
        #     pass

    @torch.no_grad()
    def predict(
        self,
        image: np.ndarray,
        tile_size: int = 512,
        stride: int = 384,
    ) -> np.ndarray:
        """
        Sliding-window inference on arbitrarily large image.
        image: (H, W, 3) uint8 RGB
        returns: (H, W) uint8 class label map
        """
        H, W = image.shape[:2]
        T, S = tile_size, stride
        tf   = _build_val_transform(T)

        accum = np.zeros((self.num_classes, H, W), dtype=np.float32)
        count = np.zeros((H, W), dtype=np.float32)

        # Build tile grid (ensure full coverage)
        y_starts = list(range(0, max(H - T, 0) + 1, S))
        x_starts = list(range(0, max(W - T, 0) + 1, S))
        if not y_starts or y_starts[-1] + T < H:
            y_starts.append(max(H - T, 0))
        if not x_starts or x_starts[-1] + T < W:
            x_starts.append(max(W - T, 0))

        for y in y_starts:
            for x in x_starts:
                tile = image[y:y+T, x:x+T].copy()

                # Pad if edge tile
                pad_h = T - tile.shape[0]
                pad_w = T - tile.shape[1]
                if pad_h > 0 or pad_w > 0:
                    tile = np.pad(tile,
                                  ((0, pad_h), (0, pad_w), (0, 0)),
                                  mode="reflect")

                aug    = tf(image=tile, mask=np.zeros((T, T), dtype=np.uint8))
                tensor = aug["image"].unsqueeze(0).to(self.device)

                with autocast(enabled=self.device.type == "cuda"):
                    out = self.model(pixel_values=tensor)

                logits = F.interpolate(
                    out.logits.float(), size=(T, T),
                    mode="bilinear", align_corners=False,
                )
                probs = torch.softmax(logits, dim=1).squeeze(0).cpu().numpy()

                th = min(T, H - y)
                tw = min(T, W - x)
                accum[:, y:y+th, x:x+tw] += probs[:, :th, :tw]
                count[   y:y+th, x:x+tw] += 1.0

        count = np.maximum(count, 1e-6)
        avg   = accum / count[np.newaxis]
        return avg.argmax(axis=0).astype(np.uint8)

    def predict_with_overlay(
        self,
        image: np.ndarray,
        tile_size: int = 512,
        stride: int = 384,
        alpha: float = 0.45,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Returns (pred_mask, overlay_rgb)."""
        pred   = self.predict(image, tile_size, stride)
        canvas = image.copy().astype(np.float32)

        for cls_id in range(1, self.num_classes):
            mask = pred == cls_id
            if mask.any():
                canvas[mask] = (
                    canvas[mask] * (1 - alpha) +
                    CLASS_COLORS[cls_id].astype(np.float32) * alpha
                )

        return pred, canvas.clip(0, 255).astype(np.uint8)

    @staticmethod
    def colorize_mask(pred: np.ndarray) -> np.ndarray:
        """Convert (H,W) class map to (H,W,3) RGB for display."""
        H, W   = pred.shape
        canvas = np.zeros((H, W, 3), dtype=np.uint8)
        for cls_id in range(NUM_CLASSES):
            canvas[pred == cls_id] = CLASS_COLORS[cls_id]
        return canvas


# ── Post-processing ────────────────────────────────────────────────

def compute_asset_metadata(
    pred_mask: np.ndarray,
    pixel_size_m: float = 0.5,
    image_hw: tuple = None,
) -> dict:
    """
    Per-class: count, total area (m²), avg area, coverage %.
    """
    H, W      = image_hw or pred_mask.shape
    total_px  = H * W
    px_area   = pixel_size_m ** 2
    results   = {}

    for cls_id, cls_name in enumerate(CLASS_NAMES):
        if cls_id == 0:
            continue
        mask = pred_mask == cls_id
        if not mask.any():
            continue

        n_labels, _ = cv2.connectedComponents(
            mask.astype(np.uint8), connectivity=8
        )
        n_instances = n_labels - 1
        total_pix   = int(mask.sum())

        results[cls_name] = {
            "count":        n_instances,
            "total_area_m2": round(total_pix * px_area, 1),
            "avg_area_m2":   round((total_pix * px_area) / max(n_instances, 1), 1),
            "pixel_count":   total_pix,
            "coverage_pct":  round(total_pix / total_px * 100, 2),
        }

    return results


def mask_to_geojson(pred_mask: np.ndarray) -> dict:
    """Vectorize mask to GeoJSON FeatureCollection (pixel coords)."""
    features = []

    for cls_id, cls_name in enumerate(CLASS_NAMES):
        if cls_id == 0:
            continue
        binary = (pred_mask == cls_id).astype(np.uint8) * 255
        contours, _ = cv2.findContours(
            binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        for contour in contours:
            area = cv2.contourArea(contour)
            if area < 20:
                continue
            eps    = 0.01 * cv2.arcLength(contour, True)
            approx = cv2.approxPolyDP(contour, eps, True).squeeze()
            if approx.ndim < 2 or len(approx) < 3:
                continue
            pts = approx.tolist()
            pts.append(pts[0])  # close ring

            features.append({
                "type": "Feature",
                "properties": {
                    "class_id":   cls_id,
                    "class_name": cls_name,
                    "area_px":    round(area, 1),
                    "color":      "#{:02x}{:02x}{:02x}".format(*CLASS_COLORS[cls_id]),
                },
                "geometry": {
                    "type":        "Polygon",
                    "coordinates": [pts],
                },
            })

    return {"type": "FeatureCollection", "features": features}
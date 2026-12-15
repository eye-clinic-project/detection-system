"""Stage-2 inference: five-level DR grading with DenseNet121 (torchvision).

Runs only on images Stage 1 flags as DR. The pipeline follows the graduation
project documentation (Section 1.6, Table 2):
  black-border crop + square padding -> resize to img_size (384)
  -> Gaussian blur + contrast enhancement (cv2.addWeighted, Ben Graham style)
  -> circular mask -> RGB -> ImageNet normalize -> flip TTA -> softmax.

The checkpoint (`densenet121_dr_final.pth`) is a dict with `state_dict`,
`img_size` and `class_names`. The head is Dropout(0.4) + Linear(1024, 5).

The blur sigma and mask radius below are the common Kaggle/APTOS values; if
the training notebook used different ones, change BLUR_SIGMA / MASK_SCALE so the
service matches the notebook's numbers.
"""

from __future__ import annotations

import base64
import logging
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
import torch
import torchvision
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

from analysis import MEAN, STD, ModelNotLoadedError, crop_black_borders

logger = logging.getLogger("core.stage2")

LEVELS = ["No DR", "Mild", "Moderate", "Severe", "Proliferative DR"]
IMG_SIZE = 384
BLUR_SIGMA = 10  # cv2.GaussianBlur(img, (0, 0), sigmaX=BLUR_SIGMA)
MASK_SCALE = 0.95  # circle radius as a fraction of half the image side
DROPOUT = 0.4
REFERABLE_FROM = 2  # Moderate and above (NFR2.2)


# ---------- preprocessing (documentation Table 2, "Image preprocessing") ----------

def ben_graham(rgb: np.ndarray, sigma: float = BLUR_SIGMA) -> np.ndarray:
    blur = cv2.GaussianBlur(rgb, (0, 0), sigmaX=sigma)
    return cv2.addWeighted(rgb, 4, blur, -4, 128)


def circular_mask(rgb: np.ndarray, scale: float = MASK_SCALE) -> np.ndarray:
    h, w = rgb.shape[:2]
    mask = np.zeros((h, w), dtype=np.uint8)
    cv2.circle(mask, (w // 2, h // 2), int(min(h, w) / 2 * scale), 1, thickness=-1)
    return rgb * mask[..., None]


def prepare_rgb(rgb: np.ndarray, size: int = IMG_SIZE) -> np.ndarray:
    """Cropped + resized RGB, before enhancement (used for the Grad-CAM overlay too)."""
    rgb = crop_black_borders(rgb)
    return cv2.resize(rgb, (size, size), interpolation=cv2.INTER_AREA)


def to_tensor(rgb_resized: np.ndarray) -> torch.Tensor:
    x = circular_mask(ben_graham(rgb_resized)).astype(np.float32) / 255.0
    x = (x - MEAN) / STD
    return torch.from_numpy(x.transpose(2, 0, 1).copy()).unsqueeze(0)


# ---------- model ----------

def build_model(num_classes: int = len(LEVELS)) -> torch.nn.Module:
    model = torchvision.models.densenet121(weights=None)
    model.classifier = torch.nn.Sequential(
        torch.nn.Dropout(DROPOUT), torch.nn.Linear(model.classifier.in_features, num_classes)
    )
    return model


@dataclass
class Stage2Model:
    checkpoint_path: Path
    device: torch.device
    model: torch.nn.Module | None = None
    img_size: int = IMG_SIZE
    class_names: list[str] = field(default_factory=lambda: list(LEVELS))
    error: str | None = None
    loaded_at: float | None = None
    _cam: GradCAM | None = None
    _lock: threading.Lock = field(default_factory=threading.Lock)

    version = "densenet121-stage2"

    @property
    def loaded(self) -> bool:
        return self.model is not None and self.error is None

    def load(self) -> None:
        try:
            if not self.checkpoint_path.exists():
                raise FileNotFoundError(f"Missing {self.checkpoint_path}")
            ckpt = torch.load(self.checkpoint_path, map_location="cpu", weights_only=False)
            state = ckpt.get("state_dict", ckpt) if isinstance(ckpt, dict) else ckpt
            state = {k.removeprefix("module."): v for k, v in state.items()}
            self.img_size = int(ckpt.get("img_size", IMG_SIZE)) if isinstance(ckpt, dict) else IMG_SIZE
            names = ckpt.get("class_names") if isinstance(ckpt, dict) else None
            if names and len(names) != len(LEVELS):
                raise ValueError(f"Checkpoint has {len(names)} classes, expected {len(LEVELS)}")

            model = build_model()
            model.load_state_dict(state)
            self.model = model.to(self.device).eval()
            # denseblock4 rather than norm5: torchvision applies an in-place ReLU to norm5's output.
            self._cam = GradCAM(model=self.model, target_layers=[self.model.features.denseblock4])
            self.error = None
            self.loaded_at = time.time()
            logger.info("Loaded densenet121 stage 2 @ %dpx on %s", self.img_size, self.device)
        except Exception as exc:  # stage 1 keeps working without stage 2
            self.model = None
            self.error = str(exc)
            logger.error("Stage 2 not loaded: %s", exc)

    @torch.no_grad()
    def _tta(self, x: torch.Tensor) -> np.ndarray:
        assert self.model is not None
        views = [x, torch.flip(x, dims=[3]), torch.flip(x, dims=[2]), torch.flip(x, dims=[2, 3])]
        probs = torch.stack([torch.softmax(self.model(v).float(), dim=1) for v in views]).mean(0)
        return probs[0].cpu().numpy()

    def _grad_cam_png(self, rgb: np.ndarray, x: torch.Tensor, level: int) -> str:
        assert self._cam is not None
        gray = self._cam(input_tensor=x, targets=[ClassifierOutputTarget(level)])[0]
        overlay = show_cam_on_image(rgb.astype(np.float32) / 255.0, gray, use_rgb=True)
        ok, png = cv2.imencode(".png", cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR))
        if not ok:
            raise RuntimeError("Could not encode the Grad-CAM image")
        return base64.b64encode(png.tobytes()).decode("ascii")

    def predict_rgb(self, rgb: np.ndarray, *, grad_cam: bool = True) -> dict:
        """`rgb` is the decoded upload (uncropped). Returns the `stage2` block of /predict."""
        if not self.loaded:
            raise ModelNotLoadedError(self.error or "Stage 2 model is not loaded")
        started = time.perf_counter()
        rgb = prepare_rgb(rgb, self.img_size)
        x = to_tensor(rgb).to(self.device)

        with self._lock:  # Grad-CAM hooks are not thread-safe
            probs = self._tta(x)
            level = int(np.argmax(probs))
            cam_png = self._grad_cam_png(rgb, x, level) if grad_cam else None

        return {
            "model_version": self.version,
            "level": level,
            "label": LEVELS[level],
            "confidence": round(float(probs[level]), 4),
            "probabilities": [round(float(p), 4) for p in probs],
            "referable": level >= REFERABLE_FROM,
            "grad_cam_png_base64": cam_png,
            "processing_ms": int((time.perf_counter() - started) * 1000),
        }

    def info(self) -> dict:
        return {
            "model_version": self.version,
            "loaded": self.loaded,
            "error": self.error,
            "architecture": "densenet121 (torchvision), Dropout(0.4) + Linear(1024, 5), softmax",
            "checkpoint": self.checkpoint_path.name,
            "input_size": self.img_size,
            "preprocessing": (
                f"crop black borders + pad square, resize {self.img_size}, Gaussian blur (sigma {BLUR_SIGMA}) "
                f"+ addWeighted(4, -4, 128), circular mask ({MASK_SCALE}), ImageNet normalize"
            ),
            "tta": ["original", "hflip", "vflip", "hvflip"],
            "levels": [{"level": i, "label": name} for i, name in enumerate(LEVELS)],
            "runs_when": "stage1.has_dr is true",
            "device": str(self.device),
            "loaded_at": self.loaded_at,
        }

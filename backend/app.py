"""
Skin-lesion classifier API (HAM10000, 7 classes).

Loads the Stage 2 checkpoints (ResNet50, EfficientNet-B0, ViT-B/16), preprocesses the
uploaded image exactly like the validation/test pipeline of the notebooks, predicts the
class probabilities and returns a Grad-CAM overlay.

Run:  uvicorn app:app --host 0.0.0.0 --port 8000
Educational research system, NOT a diagnostic tool.
"""
import base64
import io
import os
import threading
import time
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, UnidentifiedImageError
from torchvision import models

# --------------------------------------------------------------------------- config
BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = Path(os.environ.get("MODELS_DIR", BASE_DIR / "models"))
SAMPLES_DIR = Path(os.environ.get("SAMPLES_DIR", BASE_DIR / "samples"))

IMG_SIZE = 224
MAX_BYTES = 10 * 1024 * 1024
ALLOWED_FORMATS = {"JPEG", "PNG", "WEBP"}
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)   # ImageNet (Stage 1 plan)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

CLASSES = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]   # fixed alphabetical order
CLASS_NAMES = {
    "akiec": "Actinic keratosis / Bowen's disease",
    "bcc": "Basal cell carcinoma",
    "bkl": "Benign keratosis-like lesion",
    "df": "Dermatofibroma",
    "mel": "Melanoma",
    "nv": "Melanocytic nevus",
    "vasc": "Vascular lesion",
}
MODEL_IDS = {
    "resnet50": "ResNet50",
    "efficientnet_b0": "EfficientNet-B0",
    "vit_b_16": "ViT-B/16",
}
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

app = FastAPI(title="Skin lesion classifier", version="1.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_methods=["*"],
    allow_headers=["*"],
)

_models: dict = {}
_lock = threading.Lock()   # hooks are attached to shared models: one inference at a time


# --------------------------------------------------------------------------- models
def build_model(name: str) -> nn.Module:
    """Same architectures and heads as in the training notebooks (no pretrained download)."""
    if name == "resnet50":
        m = models.resnet50(weights=None)
        m.fc = nn.Sequential(nn.Dropout(0.3), nn.Linear(m.fc.in_features, len(CLASSES)))
    elif name == "efficientnet_b0":
        m = models.efficientnet_b0(weights=None)
        m.classifier = nn.Sequential(nn.Dropout(0.3), nn.Linear(m.classifier[1].in_features, len(CLASSES)))
    elif name == "vit_b_16":
        m = models.vit_b_16(weights=None)
        m.heads = nn.Sequential(nn.Dropout(0.3), nn.Linear(m.heads.head.in_features, len(CLASSES)))
    else:
        raise HTTPException(400, f"Unknown model '{name}'. Choose one of: {', '.join(MODEL_IDS)}.")
    return m


def checkpoint_path(name: str) -> Path:
    return MODELS_DIR / name / "best.pt"


def get_model(name: str) -> nn.Module:
    if name not in MODEL_IDS:
        raise HTTPException(400, f"Unknown model '{name}'. Choose one of: {', '.join(MODEL_IDS)}.")
    if name in _models:
        return _models[name]
    path = checkpoint_path(name)
    if not path.exists():
        raise HTTPException(503, f"Checkpoint for {MODEL_IDS[name]} not found. "
                                 f"Copy best.pt to {path.parent}.")
    try:
        ck = torch.load(path, map_location=DEVICE, weights_only=False)
        state = ck["model"] if isinstance(ck, dict) and "model" in ck else ck
        model = build_model(name)
        model.load_state_dict(state)
        model.to(DEVICE).eval()
    except HTTPException:
        raise
    except Exception as e:  # corrupted file, wrong architecture, out of memory...
        raise HTTPException(500, f"Could not load the {MODEL_IDS[name]} checkpoint: {e}")
    _models[name] = model
    return model


# --------------------------------------------------------------------------- preprocessing
def read_image(data: bytes) -> Image.Image:
    """Validate the upload and return an RGB PIL image."""
    if not data:
        raise HTTPException(400, "The file is empty.")
    if len(data) > MAX_BYTES:
        raise HTTPException(413, "The file is too large (maximum 10 MB).")
    try:
        img = Image.open(io.BytesIO(data))
        img.load()
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError, ValueError):
        raise HTTPException(400, "This file is not a valid image. Use a JPG, PNG or WEBP file.")
    if img.format not in ALLOWED_FORMATS:
        raise HTTPException(400, f"Unsupported image format ({img.format}). Use JPG, PNG or WEBP.")
    if min(img.size) < 32:
        raise HTTPException(400, "The image is too small (at least 32 x 32 pixels).")
    return img.convert("RGB")


def preprocess(img: Image.Image):
    """Resize to 224x224 (bilinear) + ImageNet normalisation = eval pipeline of the notebooks."""
    resized = img.resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR)
    arr = np.asarray(resized, dtype=np.float32) / 255.0
    x = torch.from_numpy(((arr - MEAN) / STD).transpose(2, 0, 1).copy()).unsqueeze(0).to(DEVICE)
    return np.asarray(resized, dtype=np.uint8), x


# --------------------------------------------------------------------------- Grad-CAM
def target_layer(model: nn.Module, name: str) -> nn.Module:
    if name == "resnet50":
        return model.layer4[-1]
    if name == "efficientnet_b0":
        return model.features[-1]
    return model.encoder.layers[-1].ln_1          # ViT: tokens before the last attention block


def to_spatial(t: torch.Tensor, name: str) -> torch.Tensor:
    """Feature maps as (1, C, H, W). ViT tokens (1, 197, 768) -> drop CLS -> (1, 768, 14, 14)."""
    if name == "vit_b_16":
        t = t[:, 1:, :]
        n = int(round(t.shape[1] ** 0.5))
        return t.reshape(1, n, n, -1).permute(0, 3, 1, 2)
    return t


def predict_with_gradcam(model: nn.Module, name: str, x: torch.Tensor, target: Optional[int]):
    store = {}
    layer = target_layer(model, name)

    def forward_hook(_module, _inp, out):
        store["act"] = out
        out.register_hook(lambda g: store.__setitem__("grad", g))

    handle = layer.register_forward_hook(forward_hook)
    try:
        with torch.enable_grad():
            model.zero_grad(set_to_none=True)
            logits = model(x)
            probs = F.softmax(logits, dim=1)[0].detach().cpu().numpy()
            cls = int(np.argmax(probs)) if target is None else target
            logits[0, cls].backward()
    finally:
        handle.remove()

    act = to_spatial(store["act"].detach(), name)
    grad = to_spatial(store["grad"].detach(), name)
    weights = grad.mean(dim=(2, 3), keepdim=True)                 # alpha_k
    cam = F.relu((weights * act).sum(dim=1, keepdim=True))        # ReLU(sum_k alpha_k A_k)
    cam = F.interpolate(cam, size=(IMG_SIZE, IMG_SIZE), mode="bilinear", align_corners=False)[0, 0]
    cam = cam.cpu().numpy()
    cam = cam - cam.min()
    peak = cam.max()
    cam = cam / peak if peak > 1e-8 else np.zeros_like(cam)
    return probs, cls, cam


def jet(v: np.ndarray) -> np.ndarray:
    """Jet colormap (blue -> red) without matplotlib. v in [0, 1] -> (..., 3) in [0, 1]."""
    r = np.clip(1.5 - np.abs(4 * v - 3), 0, 1)
    g = np.clip(1.5 - np.abs(4 * v - 2), 0, 1)
    b = np.clip(1.5 - np.abs(4 * v - 1), 0, 1)
    return np.stack([r, g, b], axis=-1)


def overlay(rgb: np.ndarray, cam: np.ndarray) -> np.ndarray:
    heat = jet(cam)
    alpha = (0.25 + 0.5 * cam)[..., None]          # low attention stays close to the original image
    out = (1 - alpha) * (rgb.astype(np.float32) / 255.0) + alpha * heat
    return (np.clip(out, 0, 1) * 255).astype(np.uint8)


def data_uri(arr: np.ndarray) -> str:
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


# --------------------------------------------------------------------------- routes
@app.get("/api/health")
def health():
    return {"status": "ok", "device": str(DEVICE)}


@app.get("/api/models")
def list_models():
    return [{"id": k, "name": v, "available": checkpoint_path(k).exists()} for k, v in MODEL_IDS.items()]


@app.get("/api/samples")
def list_samples():
    if not SAMPLES_DIR.exists():
        return []
    exts = {".jpg", ".jpeg", ".png", ".webp"}
    return sorted(p.name for p in SAMPLES_DIR.iterdir() if p.suffix.lower() in exts)[:24]


@app.get("/api/samples/{name}")
def get_sample(name: str):
    path = SAMPLES_DIR / Path(name).name           # Path(...).name blocks path traversal
    if not path.is_file():
        raise HTTPException(404, "Sample not found.")
    return FileResponse(path)


@app.post("/api/predict")
def predict(
    file: UploadFile = File(...),
    model: str = Form("resnet50"),
    target_class: Optional[str] = Form(None),
):
    target = None
    if target_class:
        if target_class not in CLASSES:
            raise HTTPException(400, f"Unknown class '{target_class}'.")
        target = CLASSES.index(target_class)

    img = read_image(file.file.read())
    net = get_model(model)
    rgb, x = preprocess(img)

    t0 = time.perf_counter()
    try:
        with _lock:
            probs, cls, cam = predict_with_gradcam(net, model, x, target)
    except torch.cuda.OutOfMemoryError:
        raise HTTPException(500, "The GPU ran out of memory. Try again or use a smaller model.")
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(500, f"Prediction failed: {e}")
    elapsed_ms = (time.perf_counter() - t0) * 1000

    top = int(np.argmax(probs))
    return {
        "model": model,
        "model_name": MODEL_IDS[model],
        "predicted": CLASSES[top],
        "predicted_name": CLASS_NAMES[CLASSES[top]],
        "confidence": float(probs[top]),
        "probabilities": [
            {"code": c, "name": CLASS_NAMES[c], "prob": float(p)} for c, p in zip(CLASSES, probs)
        ],
        "explained_class": CLASSES[cls],
        "explained_name": CLASS_NAMES[CLASSES[cls]],
        "input_image": data_uri(rgb),
        "gradcam_image": data_uri(overlay(rgb, cam)),
        "inference_ms": round(elapsed_ms, 1),
        "device": str(DEVICE),
    }

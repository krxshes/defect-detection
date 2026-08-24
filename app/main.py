"""
FastAPI inference service for Industrial Defect Detection.

Serves per-category convolutional autoencoders trained on MVTec AD
(bottle, hazelnut, metal_nut). Given an image and a category, returns
a reconstruction-error-based anomaly score plus a normal/anomalous
verdict against a per-category threshold.

Run locally:
    uvicorn app.main:app --host 0.0.0.0 --port 8000

Run in Docker:
    docker build -t defect-detection .
    docker run -p 8000:8000 -v $(pwd)/models:/app/models defect-detection

Note on PatchCore:
    This service intentionally ships the autoencoder models, not
    PatchCore, to keep the container image small (pure TensorFlow,
    no PyTorch/Lightning/anomalib runtime). PatchCore scored far
    higher in evaluation (~0.99 AUROC vs ~0.6-0.9 for the
    autoencoder depending on category) -- if you want to serve it
    instead, export the trained Patchcore model with anomalib's
    `engine.export()` and swap the inference function below for a
    call into anomalib's OpenVINO/Torch inferencer.
"""
import io
import os

import numpy as np
from fastapi import FastAPI, File, UploadFile, HTTPException, Query
from fastapi.responses import JSONResponse
from PIL import Image
import tensorflow as tf

MODELS_DIR = os.environ.get("MODELS_DIR", "models")
IMG_SIZE = (128, 128)  # must match training (IMG_SIZE_AE)

CATEGORIES = ["bottle", "hazelnut", "metal_nut"]

# Per-category anomaly thresholds (max reconstruction error).
# These are placeholders -- replace with the 95th-percentile threshold
# computed from each category's normal validation set, the same way
# `threshold` was derived during training/evaluation.
DEFAULT_THRESHOLDS = {
    "bottle": 0.340427,
    "hazelnut": 0.078570,
    "metal_nut": 0.245829,
}

app = FastAPI(
    title="Industrial Defect Detection API",
    description="Autoencoder-based anomaly detection for MVTec AD categories (bottle, hazelnut, metal_nut).",
    version="1.0.0",
)

_models = {}  # lazy-loaded cache, keyed by category


def get_model(category: str):
    """Lazy-load and cache the autoencoder for a given category."""
    if category not in CATEGORIES:
        raise HTTPException(
            status_code=400,
            detail=f"Unknown category '{category}'. Choose from {CATEGORIES}.",
        )
    if category not in _models:
        model_path = os.path.join(MODELS_DIR, f"autoencoder_{category}_best.keras")
        if not os.path.exists(model_path):
            raise RuntimeError(
                f"Model not found at {model_path}. Mount your trained .keras files "
                f"into {MODELS_DIR}/ or set MODELS_DIR to the correct path."
            )
        _models[category] = tf.keras.models.load_model(model_path)
    return _models[category]


def preprocess(image_bytes: bytes) -> np.ndarray:
    img = Image.open(io.BytesIO(image_bytes))
    img = img.convert("RGB").resize(IMG_SIZE)
    arr = np.asarray(img, dtype=np.float32) / 255.0
    return arr


def compute_anomaly_score(model, arr: np.ndarray):
    """Reconstruction-error anomaly scoring, same logic used in evaluation."""
    recon = model.predict(np.expand_dims(arr, axis=0), verbose=0)[0]
    error_map = np.mean((arr - recon) ** 2, axis=-1)
    return float(error_map.mean()), float(error_map.max())


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/categories")
def categories():
    return {"categories": CATEGORIES}


@app.post("/predict")
async def predict(
    file: UploadFile = File(...),
    category: str = Query(..., description="One of: bottle, hazelnut, metal_nut"),
):
    if file.content_type not in ("image/jpeg", "image/png", "image/jpg"):
        raise HTTPException(status_code=400, detail="Upload a JPEG or PNG image.")

    try:
        image_bytes = await file.read()
        arr = preprocess(image_bytes)
        model = get_model(category)
        mean_error, max_error = compute_anomaly_score(model, arr)
    except RuntimeError as e:
        raise HTTPException(status_code=503, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Could not process image: {e}")

    threshold = DEFAULT_THRESHOLDS.get(category, 0.25)
    is_anomalous = max_error > threshold

    result = {
        "category": category,
        "mean_reconstruction_error": mean_error,
        "max_reconstruction_error": max_error,
        "threshold": threshold,
        "predicted_anomalous": is_anomalous,
    }
    return JSONResponse(content=result)

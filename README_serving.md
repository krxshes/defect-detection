# Industrial Defect Detection -- Serving, Docker, CI/CD

```
app/main.py                  FastAPI: GET /health, GET /categories, POST /predict?category=...
requirements.txt             Pinned deps (tensorflow-cpu, fastapi, uvicorn)
Dockerfile                   Non-root, healthcheck, small image
tests/test_api.py            Smoke tests, no trained models required
.github/workflows/ci.yml     Lint -> test -> build on every push/PR
```

## Using your trained models

Copy the three `.keras` files produced during training into `models/`:

```
models/autoencoder_bottle_best.keras
models/autoencoder_hazelnut_best.keras
models/autoencoder_metal_nut_best.keras
```

**Important -- set real thresholds before relying on this for anything.**
`DEFAULT_THRESHOLDS` in `app/main.py` are placeholders. Replace them with
the actual 95th-percentile threshold computed from each category's normal
validation set during training (the same value used when you scored AUROC),
otherwise `predicted_anomalous` will be little more than a guess.

## Run

Local:
```bash
uvicorn app.main:app --reload
curl -X POST "http://localhost:8000/predict?category=bottle" -F "file=@test.jpg"
```

Docker:
```bash
docker build -t defect-detection .
docker run -p 8000:8000 -v $(pwd)/models:/app/models defect-detection
```

## Why autoencoder, not PatchCore, is served here

PatchCore scored far higher in your evaluation (~0.99 AUROC across all
three categories vs. 0.84/0.95/0.45 for the autoencoder). It isn't served
by default here because it depends on the much heavier
PyTorch + Lightning + anomalib runtime, which meaningfully increases image
size and cold-start time. If you want PatchCore in production:

1. Export the trained model with anomalib's `engine.export()` (supports
   Torch, ONNX, and OpenVINO formats).
2. Add `anomalib` (or just `torch` + `onnxruntime` if you exported to ONNX)
   to `requirements.txt`.
3. Swap `compute_anomaly_score()` in `app/main.py` for a call into
   anomalib's inferencer, or a raw ONNX Runtime session if you exported
   to ONNX -- ONNX Runtime keeps the image far smaller than shipping
   PyTorch + Lightning.

**Resume framing:** "Containerized inference service (FastAPI + Docker)
with automated CI/CD (GitHub Actions: lint, test, build) serving
per-category anomaly detection models" -- true once this is pushed and
the workflow passes.

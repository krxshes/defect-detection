"""
Smoke tests for the FastAPI service. Avoid requiring trained model
files in CI -- /health and /categories always work, /predict fails
gracefully (503) when a category's model file isn't present, which
is the expected state of a fresh CI runner with no models mounted.
"""
from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


def test_health_check():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_categories_list():
    response = client.get("/categories")
    assert response.status_code == 200
    assert set(response.json()["categories"]) == {"bottle", "hazelnut", "metal_nut"}


def test_predict_unknown_category_returns_400():
    files = {"file": ("test.jpg", b"not-a-real-image", "image/jpeg")}
    response = client.post("/predict?category=not_a_real_category", files=files)
    assert response.status_code == 400


def test_predict_without_model_returns_503_or_400():
    files = {"file": ("test.jpg", b"not-a-real-image", "image/jpeg")}
    response = client.post("/predict?category=bottle", files=files)
    assert response.status_code in (503, 400)


def test_predict_rejects_bad_content_type():
    files = {"file": ("test.txt", b"hello", "text/plain")}
    response = client.post("/predict?category=bottle", files=files)
    assert response.status_code == 400

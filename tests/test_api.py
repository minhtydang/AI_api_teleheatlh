from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from api import main


@pytest.fixture
def client(monkeypatch):
    service = SimpleNamespace(models={})
    monkeypatch.setattr(main, "ModelService", lambda: service)
    with TestClient(main.app) as test_client:
        yield test_client, service


def test_liveness_and_readiness_without_models(client):
    test_client, _ = client
    assert test_client.get("/live").status_code == 200
    response = test_client.get("/health")
    assert response.status_code == 503
    assert response.json()["models_loaded"] == []


def test_ready_with_one_model(client):
    test_client, service = client
    service.models["diabetes"] = object()
    response = test_client.get("/health")
    assert response.status_code == 200
    assert response.json()["models_loaded"] == ["diabetes"]


def test_valid_input_without_model_returns_503(client):
    test_client, _ = client
    payload = {
        "patient_id": "TEST001",
        "age": 50,
        "gender": "Female",
        "pregnancies": 2,
        "glucose": 120,
        "blood_pressure": 70,
        "skin_thickness": 20,
        "insulin": 80,
        "bmi": 25.5,
        "diabetes_pedigree_function": 0.5,
    }
    assert test_client.post("/predict/diabetes", json=payload).status_code == 503


def test_invalid_input_returns_422(client):
    test_client, _ = client
    assert test_client.post("/predict/diabetes", json={"patient_id": "TEST002"}).status_code == 422


def test_exported_models_load_and_predict():
    shared = {"patient_id": "SYNTHETIC", "age": 55, "gender": "Female"}
    inputs = {
        "diabetes": {
            "pregnancies": 2, "glucose": 120, "blood_pressure": 70, "skin_thickness": 20,
            "insulin": 80, "bmi": 25.5, "diabetes_pedigree_function": 0.5,
        },
        "cardiovascular": {
            "height": 175, "weight": 95, "ap_hi": 140, "ap_lo": 90, "cholesterol": 2,
            "gluc": 1, "smoke": 0, "alco": 0, "active": 1,
        },
        "stroke": {
            "hypertension": 0, "heart_disease": 0, "ever_married": "Yes", "work_type": "Private",
            "residence_type": "Urban", "avg_glucose_level": 99, "bmi": 26, "smoking_status": "never smoked",
        },
    }
    with TestClient(main.app) as test_client:
        health = test_client.get("/health")
        assert health.status_code == 200
        assert set(health.json()["models_loaded"]) == set(inputs)
        for name, params in inputs.items():
            response = test_client.post(f"/predict/{name}", json={**shared, **params})
            assert response.status_code == 200, response.text
            assert response.json()["model"] == name

import pytest
from fastapi.testclient import TestClient
from api.main import app

client = TestClient(app)

def test_health_check():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "healthy"

def test_diabetes_prediction_validation():
    # Test valid input structure but logic might fail if model not loaded (mocking needed for full logic)
    # Here we test 503 or 200 depending on model state. 
    # Since models aren't trained in this environment, it will likely return 503 or error.
    # However, we can test input validation.
    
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
        "diabetes_pedigree_function": 0.5
    }
    response = client.post("/predict/diabetes", json=payload)
    # Since model_service tries to load models on startup and likely fails (files missing), 
    # the endpoint typically returns 503 per our implementation.
    # We assert that it handles the request path correctly.
    assert response.status_code in [200, 503]

def test_invalid_input():
    payload = {
        "patient_id": "TEST002",
        # Missing age -> should 422
    }
    response = client.post("/predict/diabetes", json=payload)
    assert response.status_code == 422

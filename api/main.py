from contextlib import asynccontextmanager
from typing import Dict

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from prometheus_client import make_asgi_app, Counter, Histogram

from api.model_service import ModelService
from api.schemas import (
    DiabetesInput,
    CardiovascularInput,
    StrokeInput,
    PredictionResponse,
    HealthResponse,
)

# Prometheus Metrics
PREDICTION_COUNTER = Counter(
    "healthcare_predictions_total",
    "Total number of predictions",
    ["model", "result"]
)
LATENCY_HISTOGRAM = Histogram(
    "healthcare_prediction_latency_seconds",
    "Prediction latency in seconds",
    ["model"]
)

# Service instance
model_service: ModelService = None

@asynccontextmanager
async def lifespan(app: FastAPI):
    global model_service
    model_service = ModelService()
    yield
    # Cleanup if needed

app = FastAPI(
    title="Healthcare Classification AI API",
    description="API for efficient healthcare data classification using DFM & GOA",
    version="1.0.0",
    lifespan=lifespan,
)

# CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Prometheus endpoint
metrics_app = make_asgi_app()
app.mount("/metrics", metrics_app)

@app.get("/health", response_model=HealthResponse)
async def health_check():
    return HealthResponse(
        status="healthy",
        version="1.0.0",
        models_loaded=list(model_service.models.keys()) if model_service else []
    )

@app.post("/predict/diabetes", response_model=PredictionResponse)
async def predict_diabetes(input_data: DiabetesInput):
    if "diabetes" not in model_service.models:
        raise HTTPException(status_code=503, detail="Diabetes model not loaded")
    
    with LATENCY_HISTOGRAM.labels(model="diabetes").time():
        try:
            result = model_service.predict("diabetes", input_data)
            PREDICTION_COUNTER.labels(model="diabetes", result=result.prediction).inc()
            return result
        except Exception as e:
            raise HTTPException(status_code=500, detail=str(e))

@app.post("/predict/cardiovascular", response_model=PredictionResponse)
async def predict_cardiovascular(input_data: CardiovascularInput):
    if "cardiovascular" not in model_service.models:
        raise HTTPException(status_code=503, detail="Cardiovascular model not loaded")
    
    with LATENCY_HISTOGRAM.labels(model="cardiovascular").time():
        try:
            result = model_service.predict("cardiovascular", input_data)
            PREDICTION_COUNTER.labels(model="cardiovascular", result=result.prediction).inc()
            return result
        except Exception as e:
            raise HTTPException(status_code=500, detail=str(e))

@app.post("/predict/stroke", response_model=PredictionResponse)
async def predict_stroke(input_data: StrokeInput):
    if "stroke" not in model_service.models:
        raise HTTPException(status_code=503, detail="Stroke model not loaded")
    
    with LATENCY_HISTOGRAM.labels(model="stroke").time():
        try:
            result = model_service.predict("stroke", input_data)
            PREDICTION_COUNTER.labels(model="stroke", result=result.prediction).inc()
            return result
        except Exception as e:
            raise HTTPException(status_code=500, detail=str(e))

@app.get("/models/{model_name}/info")
async def get_model_info(model_name: str):
    if model_service and model_name in model_service.models:
        return {"model": model_name, "status": "loaded", "type": "DFM-SavedModel"}
    return JSONResponse(status_code=404, content={"detail": "Model not found"})

from typing import List, Optional
from pydantic import BaseModel, Field, validator
from datetime import datetime

class PatientBase(BaseModel):
    patient_id: str = Field(..., description="Unique patient identifier")
    age: float = Field(..., gt=0, lt=150, description="Patient age")
    gender: str = Field(..., description="Gender (Male/Female/Other)")

class DiabetesInput(PatientBase):
    pregnancies: int = Field(0, ge=0)
    glucose: float = Field(..., gt=0)
    blood_pressure: float = Field(..., gt=0)
    skin_thickness: float = Field(..., ge=0)
    insulin: float = Field(..., ge=0)
    bmi: float = Field(..., gt=0)
    diabetes_pedigree_function: float = Field(..., gt=0)

class CardiovascularInput(PatientBase):
    height: float = Field(..., gt=50, description="Height in cm")
    weight: float = Field(..., gt=10, description="Weight in kg")
    ap_hi: float = Field(..., gt=50, description="Systolic blood pressure")
    ap_lo: float = Field(..., gt=30, description="Diastolic blood pressure")
    cholesterol: int = Field(..., ge=1, le=3, description="1: normal, 2: above normal, 3: well above normal")
    gluc: int = Field(..., ge=1, le=3, description="1: normal, 2: above normal, 3: well above normal")
    smoke: int = Field(..., ge=0, le=1)
    alco: int = Field(..., ge=0, le=1)
    active: int = Field(..., ge=0, le=1)

class StrokeInput(PatientBase):
    hypertension: int = Field(..., ge=0, le=1)
    heart_disease: int = Field(..., ge=0, le=1)
    ever_married: str = Field(...)
    work_type: str = Field(...)
    residence_type: str = Field(...)
    avg_glucose_level: float = Field(..., gt=0)
    bmi: float = Field(..., gt=0)
    smoking_status: str = Field(...)

class PredictionResponse(BaseModel):
    patient_id: str
    model: str
    prediction: str = Field(..., description="Positive or Negative")
    confidence: float
    risk_level: str = Field(..., description="Low, Medium, High")
    risk_factors: List[str]
    recommendations: List[str]
    timestamp: datetime
    processing_time_ms: float

class HealthResponse(BaseModel):
    status: str
    version: str
    models_loaded: List[str]

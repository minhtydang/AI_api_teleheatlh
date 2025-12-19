import time
from pathlib import Path
from typing import Dict, List, Any
import joblib
import numpy as np
import pandas as pd
import tensorflow as tf
from loguru import logger
import tf2onnx
import onnxruntime as ort
from pydantic import BaseModel

from api.schemas import (
    DiabetesInput,
    CardiovascularInput,
    StrokeInput,
    PredictionResponse,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
EXPORT_DIR = PROJECT_ROOT / "data" / "export"

class ModelService:
    def __init__(self):
        self.models = {}
        self.pipelines = {}
        self.encoders = {}
        self.load_models()

    def load_models(self):
        datasets = ["diabetes", "cardiovascular", "stroke"]
        for ds in datasets:
            try:
                # Prefer ONNX for inference speed, fallback to SavedModel or Keras if needed
                # For this implementation, let's load the Keras/SavedModel for simplicity with preprocessors
                # In production, ONNX Runtime is preferred.
                
                # Check for exported pipeline and encoder
                pipeline_path = EXPORT_DIR / f"{ds}_pipeline.pkl"
                encoder_path = EXPORT_DIR / f"{ds}_label_encoder.pkl"
                
                if not pipeline_path.exists() or not encoder_path.exists():
                    logger.warning(f"Artifacts for {ds} not found. Skipping.")
                    continue

                self.pipelines[ds] = joblib.load(pipeline_path)
                self.encoders[ds] = joblib.load(encoder_path)

                # Load ONNX Model
                onnx_path = EXPORT_DIR / f"{ds}.onnx"
                if onnx_path.exists():
                    self.models[ds] = ort.InferenceSession(str(onnx_path))
                    logger.info(f"Loaded ONNX model for {ds}")
                else:
                    logger.warning(f"ONNX model for {ds} not found.")

            except Exception as e:
                logger.error(f"Failed to load model {ds}: {e}")

    def _analyze_risk(self, dataset: str, input_data: Dict[str, Any], probability: float) -> dict:
        factors = []
        recommendations = []
        risk_level = "Low"

        # Risk Factors Logic matching user request
        if dataset == "diabetes":
            if input_data.get("glucose", 0) > 140:
                factors.append("High glucose")
            if input_data.get("bmi", 0) > 30:
                factors.append("Obesity")
            if input_data.get("age", 0) > 45:
                factors.append("Age risk")
            
            if probability > 0.7:
                risk_level = "High"
                recommendations.append("Cosult endocrinologist immediately")
            elif probability > 0.4:
                risk_level = "Medium"
                recommendations.append("Monitor blood sugar daily")

        elif dataset == "cardiovascular":
            if input_data.get("cholesterol", 1) >= 2:
                factors.append("High cholesterol")
            if input_data.get("smoke", 0) == 1:
                factors.append("Smoking")
            if input_data.get("ap_hi", 0) > 140:
                factors.append("Hypertension")

            if probability > 0.7:
                risk_level = "High"
            elif probability > 0.4:
                risk_level = "Medium"

        elif dataset == "stroke":
            if input_data.get("hypertension", 0) == 1:
                factors.append("Hypertension")
            if input_data.get("heart_disease", 0) == 1:
                factors.append("Heart disease history")
            if input_data.get("age", 0) > 60:
                factors.append("Age > 60")

            if probability > 0.7:
                risk_level = "High"
            elif probability > 0.4:
                risk_level = "Medium"

        return {
            "risk_level": risk_level,
            "metrics": factors,
            "recommendations": recommendations if recommendations else ["Regular checkup"]
        }

    def predict(self, dataset: str, input_data: BaseModel) -> PredictionResponse:
        start_time = time.time()
        
        if dataset not in self.models:
            raise ValueError(f"Model {dataset} not loaded or unavailable")

        # Convert Pydantic model to dict, then DataFrame
        data_dict = input_data.dict()
        
        # Mapping specifics for preprocessing if needed (e.g. key renaming)
        # The pipeline expects specific columns. The input schema MUST match what the pipeline expects.
        # However, our schema uses snake_case, but some training data might have capitalized keys.
        # We need to map them back to the training data feature names.
        
        # See preprocess_data.py for numerical/categorical lists
        # Diabetes: Pregnancies, Glucose... (Capitalized)
        # Cardio: age, gender... (LowerCase)
        # Stroke: gender, age, hypertension, heart_disease, ever_married... (Mixed)

        df_input = pd.DataFrame([data_dict])

        # Rename columns to match training data
        if dataset == "diabetes":
            rename_map = {
                "pregnancies": "Pregnancies",
                "glucose": "Glucose",
                "blood_pressure": "BloodPressure",
                "skin_thickness": "SkinThickness",
                "insulin": "Insulin",
                "bmi": "BMI",
                "diabetes_pedigree_function": "DiabetesPedigreeFunction",
                "age": "Age"
            }
            df_input = df_input.rename(columns=rename_map)
        
        elif dataset == "stroke":
             # "residence_type" -> "Residence_type"
             df_input = df_input.rename(columns={"residence_type": "Residence_type"})

        # Preprocess
        pipeline = self.pipelines[dataset]
        try:
            X_processed = pipeline.transform(df_input)
            X_processed = X_processed.astype(np.float32) # ONNX requires float32
        except Exception as e:
            # Fallback: maybe columns key error
            logger.error(f"Preprocessing error: {e}")
            raise e

        # Inference with ONNX
        session = self.models[dataset]
        input_name = session.get_inputs()[0].name
        
        # Run inference
        prob = float(session.run(None, {input_name: X_processed})[0][0][0])
        pred_label = "Positive" if prob > 0.5 else "Negative"

        # Risk Analysis
        risk_info = self._analyze_risk(dataset, data_dict, prob)
        
        process_time = (time.time() - start_time) * 1000

        return PredictionResponse(
            patient_id=data_dict["patient_id"],
            model=dataset,
            prediction=pred_label,
            confidence=prob if prob > 0.5 else 1 - prob,
            risk_level=risk_info["risk_level"],
            risk_factors=risk_info["metrics"],
            recommendations=risk_info["recommendations"],
            timestamp=pd.Timestamp.now(),
            processing_time_ms=process_time
        )

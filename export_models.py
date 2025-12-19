import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import tensorflow as tf
import tf2onnx
from loguru import logger

from models import build_dfm, compile_model

PROJECT_ROOT = Path(__file__).resolve().parent
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
METADATA_DIR = PROJECT_ROOT / "data" / "metadata"
MODELS_DIR = PROJECT_ROOT / "data" / "models"
EXPORT_DIR = PROJECT_ROOT / "data" / "export"

EXPORT_DIR.mkdir(parents=True, exist_ok=True)


def load_artifacts(dataset: str):
    X_train = np.load(PROCESSED_DIR / f"{dataset}_X_train.npy")
    y_train = np.load(PROCESSED_DIR / f"{dataset}_y_train.npy")
    X_val = np.load(PROCESSED_DIR / f"{dataset}_X_val.npy")
    y_val = np.load(PROCESSED_DIR / f"{dataset}_y_val.npy")
    X_test = np.load(PROCESSED_DIR / f"{dataset}_X_test.npy")
    y_test = np.load(PROCESSED_DIR / f"{dataset}_y_test.npy")

    preprocess_pipeline = joblib.load(METADATA_DIR / f"{dataset}_preprocess_pipeline.pkl")
    label_encoder = joblib.load(METADATA_DIR / f"{dataset}_label_encoder.pkl")

    # Best model checkpoint
    keras_path = MODELS_DIR / f"{dataset}_best.keras"
    if not keras_path.exists():
        raise FileNotFoundError(f"Không tìm thấy model đã train: {keras_path}")
    model = tf.keras.models.load_model(keras_path)
    return {
        "X_train": X_train,
        "y_train": y_train,
        "X_val": X_val,
        "y_val": y_val,
        "X_test": X_test,
        "y_test": y_test,
        "pipeline": preprocess_pipeline,
        "label_encoder": label_encoder,
        "model": model,
    }


def export_savedmodel(model: tf.keras.Model, export_path: Path):
    tf.saved_model.save(model, str(export_path))


def export_onnx(model: tf.keras.Model, export_path: Path, sample_input):
    spec = (tf.TensorSpec(sample_input.shape, tf.float32, name="features"),)
    onnx_model, _ = tf2onnx.convert.from_keras(
        model,
        input_signature=spec,
        opset=13,
        output_path=str(export_path),
    )
    return onnx_model


def export_metadata(dataset: str, metrics_path: Path, meta_path: Path, extra: dict):
    meta = {
        "dataset": dataset,
        "metrics_file": str(metrics_path),
    }
    meta.update(extra)
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)


def main():
    parser = argparse.ArgumentParser(description="Export Keras model -> SavedModel & ONNX")
    parser.add_argument("--dataset", required=True, choices=["diabetes", "cardiovascular", "stroke"])
    args = parser.parse_args()

    artifacts = load_artifacts(args.dataset)
    model = artifacts["model"]
    X_test = artifacts["X_test"]

    # Export paths
    sm_path = EXPORT_DIR / f"{args.dataset}_savedmodel"
    onnx_path = EXPORT_DIR / f"{args.dataset}.onnx"
    meta_path = EXPORT_DIR / f"{args.dataset}_export_meta.json"
    metrics_path = MODELS_DIR / f"{args.dataset}_metrics.json"

    # SavedModel
    export_savedmodel(model, sm_path)
    logger.info(f"SavedModel exported: {sm_path}")

    # ONNX (dùng một batch nhỏ làm sample input)
    sample = X_test[:1].astype(np.float32)
    export_onnx(model, onnx_path, sample)
    logger.info(f"ONNX exported: {onnx_path}")

    # Lưu pipeline & encoder kèm theo để infer
    joblib.dump(artifacts["pipeline"], EXPORT_DIR / f"{args.dataset}_pipeline.pkl")
    joblib.dump(artifacts["label_encoder"], EXPORT_DIR / f"{args.dataset}_label_encoder.pkl")

    # Metadata export
    export_metadata(
        dataset=args.dataset,
        metrics_path=metrics_path,
        meta_path=meta_path,
        extra={
            "savedmodel": str(sm_path),
            "onnx": str(onnx_path),
            "pipeline": str(EXPORT_DIR / f"{args.dataset}_pipeline.pkl"),
            "label_encoder": str(EXPORT_DIR / f"{args.dataset}_label_encoder.pkl"),
        },
    )
    print(f"Đã export xong {args.dataset}.")


if __name__ == "__main__":
    main()



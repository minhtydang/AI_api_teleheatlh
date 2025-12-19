import argparse
import json
import os
from pathlib import Path
from typing import Dict, Tuple

import joblib
import numpy as np
import tensorflow as tf
from loguru import logger
from tensorflow import keras
from tensorflow.keras import callbacks

from goa_optimizer import GOAConfig, goa_optimize
from models import build_dfm, compile_model


PROJECT_ROOT = Path(__file__).resolve().parent
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
METADATA_DIR = PROJECT_ROOT / "data" / "metadata"
MODELS_DIR = PROJECT_ROOT / "data" / "models"
LOGS_DIR = PROJECT_ROOT / "logs"

MODELS_DIR.mkdir(parents=True, exist_ok=True)
LOGS_DIR.mkdir(parents=True, exist_ok=True)


class NumpyEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, np.integer):
            return int(obj)
        if isinstance(obj, np.floating):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        return super(NumpyEncoder, self).default(obj)


def load_data(dataset: str):
    X_train = np.load(PROCESSED_DIR / f"{dataset}_X_train.npy")
    y_train = np.load(PROCESSED_DIR / f"{dataset}_y_train.npy")
    X_val = np.load(PROCESSED_DIR / f"{dataset}_X_val.npy")
    y_val = np.load(PROCESSED_DIR / f"{dataset}_y_val.npy")
    X_test = np.load(PROCESSED_DIR / f"{dataset}_X_test.npy")
    y_test = np.load(PROCESSED_DIR / f"{dataset}_y_test.npy")
    return X_train, y_train, X_val, y_val, X_test, y_test


def get_callbacks(model_name: str):
    return [
        callbacks.EarlyStopping(monitor="val_auc", patience=10, mode="max", restore_best_weights=True),
        callbacks.ReduceLROnPlateau(monitor="val_auc", factor=0.5, patience=5, mode="max"),
        callbacks.ModelCheckpoint(
            filepath=str(MODELS_DIR / f"{model_name}.keras"),
            monitor="val_auc",
            save_best_only=True,
            mode="max",
        ),
    ]


def evaluate_model(model: keras.Model, X_test: np.ndarray, y_test: np.ndarray) -> Dict[str, float]:
    metrics = model.evaluate(X_test, y_test, verbose=0, return_dict=True)
    return {k: float(v) for k, v in metrics.items()}


def train_one(
    dataset: str,
    learning_rate: float,
    batch_size: int,
    dropout_rate: float,
    hidden_units: Tuple[int, int, int],
    epochs: int = 50,
):
    X_train, y_train, X_val, y_val, X_test, y_test = load_data(dataset)
    input_dim = X_train.shape[1]

    model = build_dfm(
        input_dim=input_dim,
        hidden_units=hidden_units,
        dropout_rate=dropout_rate,
    )
    model = compile_model(model, learning_rate=learning_rate)

    history = model.fit(
        X_train,
        y_train,
        validation_data=(X_val, y_val),
        epochs=epochs,
        batch_size=batch_size,
        callbacks=get_callbacks(f"{dataset}_best"),
        verbose=0,
    )

    test_metrics = evaluate_model(model, X_test, y_test)
    return model, history, test_metrics


def goa_search(dataset: str, epochs: int = 25) -> Dict[str, float]:
    X_train, y_train, X_val, y_val, _, _ = load_data(dataset)
    input_dim = X_train.shape[1]

    def evaluate_fn(params: Dict[str, float]) -> float:
        model = build_dfm(
            input_dim=input_dim,
            hidden_units=(int(params["hidden_units"]), 64, 32),
            dropout_rate=params["dropout_rate"],
        )
        model = compile_model(model, learning_rate=params["learning_rate"])
        hist = model.fit(
            X_train,
            y_train,
            validation_data=(X_val, y_val),
            epochs=epochs,
            batch_size=int(params["batch_size"]),
            callbacks=[
                callbacks.EarlyStopping(monitor="val_auc", patience=5, mode="max", restore_best_weights=True)
            ],
            verbose=0,
        )
        # Dùng AUC tối đa trên val làm fitness
        best_val_auc = max(hist.history.get("val_auc", [0]))
        # Thêm một chút regularization cho dropout để không quá cao
        penalty = 0.0
        return best_val_auc - penalty

    cfg = GOAConfig()
    best_params = goa_optimize(evaluate_fn, cfg)
    # Chuẩn hóa hidden_units thành tuple 3 tầng (giữ pattern 128-64-32 nhưng thay tầng 1)
    best_params["hidden_units"] = (best_params["hidden_units"], 64, 32)
    logger.info(f"GOA best params for {dataset}: {best_params}")
    return best_params


def main():
    parser = argparse.ArgumentParser(description="Huấn luyện mô hình DFM với/không GOA.")
    parser.add_argument("--dataset", required=True, choices=["diabetes", "cardiovascular", "stroke"])
    parser.add_argument("--use-goa", action="store_true", help="Bật GOA hyperparameter search.")
    parser.add_argument("--epochs", type=int, default=50)
    args = parser.parse_args()

    logger.add(LOGS_DIR / "train.log")

    if args.use_goa:
        params = goa_search(args.dataset, epochs=25)
    else:
        params = {
            "learning_rate": 0.001,
            "batch_size": 64,
            "dropout_rate": 0.3,
            "hidden_units": (128, 64, 32),
        }

    model, history, test_metrics = train_one(
        dataset=args.dataset,
        learning_rate=params["learning_rate"],
        batch_size=params["batch_size"],
        dropout_rate=params["dropout_rate"],
        hidden_units=params["hidden_units"],
        epochs=args.epochs,
    )

    # Lưu model (best checkpoint đã lưu qua ModelCheckpoint), lưu history & metrics
    history_path = MODELS_DIR / f"{args.dataset}_history.json"
    metrics_path = MODELS_DIR / f"{args.dataset}_metrics.json"

    with open(history_path, "w", encoding="utf-8") as f:
        json.dump(history.history, f, ensure_ascii=False, indent=2, cls=NumpyEncoder)
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(test_metrics, f, ensure_ascii=False, indent=2, cls=NumpyEncoder)

    logger.info(f"Finished training {args.dataset}. Test metrics: {test_metrics}")
    print(f"Đã train xong {args.dataset}. Test metrics: {test_metrics}")


if __name__ == "__main__":
    # Giảm log TensorFlow
    os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
    main()

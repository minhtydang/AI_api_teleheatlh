from typing import Optional, Tuple

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers


def build_dfm(
    input_dim: int,
    hidden_units: Tuple[int, int, int] = (128, 64, 32),
    dropout_rate: float = 0.3,
    l2_reg: float = 0.0,
) -> keras.Model:
    """Deep Fusion Model cho binary classification."""
    inputs = keras.Input(shape=(input_dim,), name="features")

    x = inputs
    for i, units in enumerate(hidden_units):
        x = layers.Dense(
            units,
            activation="relu",
            kernel_regularizer=keras.regularizers.l2(l2_reg) if l2_reg > 0 else None,
            name=f"dense_{i+1}",
        )(x)
        x = layers.BatchNormalization(name=f"bn_{i+1}")(x)
        x = layers.Dropout(dropout_rate, name=f"dropout_{i+1}")(x)

    outputs = layers.Dense(1, activation="sigmoid", name="output")(x)

    model = keras.Model(inputs=inputs, outputs=outputs, name="deep_fusion_model")
    return model


def compile_model(
    model: keras.Model,
    learning_rate: float = 1e-3,
    metrics: Optional[list] = None,
) -> keras.Model:
    if metrics is None:
        metrics = [
            keras.metrics.BinaryAccuracy(name="accuracy"),
            keras.metrics.Precision(name="precision"),
            keras.metrics.Recall(name="recall"),
            keras.metrics.AUC(name="auc"),
        ]

    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
        loss="binary_crossentropy",
        metrics=metrics,
    )
    return model



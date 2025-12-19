import argparse
import json
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE  # pyright: ignore[reportMissingImports]
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, MinMaxScaler, OneHotEncoder


PROJECT_ROOT = Path(__file__).resolve().parent
RAW_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
METADATA_DIR = PROJECT_ROOT / "data" / "metadata"

PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
METADATA_DIR.mkdir(parents=True, exist_ok=True)


@dataclass
class DatasetConfig:
    name: str
    filename: str
    target: str
    categorical: List[str]
    numerical: List[str]


DATASET_CONFIGS: Dict[str, DatasetConfig] = {
    "diabetes": DatasetConfig(
        name="diabetes",
        filename="Healthcare-Diabetes.csv",
        target="Outcome",
        categorical=[],
        numerical=[
            "Pregnancies",
            "Glucose",
            "BloodPressure",
            "SkinThickness",
            "Insulin",
            "BMI",
            "DiabetesPedigreeFunction",
            "Age",
        ],
    ),
    "cardiovascular": DatasetConfig(
        name="cardiovascular",
        filename="cardio_train.csv",
        target="cardio",
        categorical=["gender", "cholesterol", "gluc", "smoke", "alco", "active"],
        numerical=["age", "height", "weight", "ap_hi", "ap_lo"],
    ),
    "stroke": DatasetConfig(
        name="stroke",
        filename="healthcare-dataset-stroke-data.csv",
        target="stroke",
        categorical=[
            "gender",
            "ever_married",
            "work_type",
            "Residence_type",
            "smoking_status",
        ],
        numerical=["age", "hypertension", "heart_disease", "avg_glucose_level", "bmi"],
    ),
}


def load_dataset(config: DatasetConfig) -> pd.DataFrame:
    path = RAW_DIR / config.filename
    if not path.exists():
        raise FileNotFoundError(f"Không tìm thấy file dataset: {path}")

    # Đọc theo đặc thù từng dataset
    if config.name == "cardiovascular":
        df = pd.read_csv(path, sep=";")
        # Bỏ cột id nếu có
        if "id" in df.columns:
            df = df.drop(columns=["id"])
        # Tuổi trong file gốc là số ngày, chuyển sang năm
        if "age" in df.columns:
            df["age"] = (df["age"] / 365).astype(float)
    else:
        df = pd.read_csv(path)

    if config.name == "diabetes":
        # File thực tế có cột Id, bỏ đi
        if "Id" in df.columns:
            df = df.drop(columns=["Id"])

    if config.name == "stroke":
        # Chuẩn hóa missing
        df.replace("N/A", np.nan, inplace=True)
        if "id" in df.columns:
            df = df.drop(columns=["id"])

    expected_cols = set(config.numerical + config.categorical + [config.target])
    missing = expected_cols.difference(df.columns)
    if missing:
        raise KeyError(
            f"Thiếu cột trong dataset {config.name}: {missing}. "
            f"Các cột hiện có: {list(df.columns)}"
        )

    # Chỉ giữ các cột cần thiết để tránh lỗi ngoài ý muốn
    return df[config.numerical + config.categorical + [config.target]]


def build_preprocess_pipeline(
    config: DatasetConfig, use_pca: bool = True, pca_variance: float = 0.95
) -> Tuple[Pipeline, LabelEncoder]:
    # Imputer + scaler cho numerical
    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", MinMaxScaler()),
        ]
    )

    # Imputer + encoder cho categorical
    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    transformers = []
    if config.numerical:
        transformers.append(("num", numeric_transformer, config.numerical))
    if config.categorical:
        transformers.append(("cat", categorical_transformer, config.categorical))

    preprocessor = ColumnTransformer(transformers=transformers)

    steps = [("preprocessor", preprocessor)]
    if use_pca:
        steps.append(("pca", PCA(n_components=pca_variance)))

    pipeline = Pipeline(steps=steps)

    # Label encoder cho target
    label_encoder = LabelEncoder()

    return pipeline, label_encoder


def apply_smote(X: np.ndarray, y: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    smote = SMOTE(
        sampling_strategy="auto",
        k_neighbors=5,
        random_state=42,
    )
    X_res, y_res = smote.fit_resample(X, y)
    return X_res, y_res


def preprocess_dataset(
    dataset_name: str, use_pca: bool = True, pca_variance: float = 0.95
) -> None:
    if dataset_name not in DATASET_CONFIGS:
        raise ValueError(f"Dataset không được hỗ trợ: {dataset_name}")

    config = DATASET_CONFIGS[dataset_name]
    df = load_dataset(config)

    # X, y
    X = df[config.numerical + config.categorical]
    y = df[config.target]

    pipeline, label_encoder = build_preprocess_pipeline(
        config, use_pca=use_pca, pca_variance=pca_variance
    )

    # Encode target
    y_encoded = label_encoder.fit_transform(y)

    # Fit + transform features
    X_transformed = pipeline.fit_transform(X)

    # Train/val/test split: 70/10/20
    X_train_val, X_test, y_train_val, y_test = train_test_split(
        X_transformed,
        y_encoded,
        test_size=0.2,
        random_state=42,
        stratify=y_encoded,
    )

    # Từ train_val tách train/val (val = 10% tổng dữ liệu => 10/80 của train_val)
    val_size_rel = 0.1 / 0.8
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_val,
        y_train_val,
        test_size=val_size_rel,
        random_state=42,
        stratify=y_train_val,
    )

    # Áp dụng SMOTE trên train
    X_train_bal, y_train_bal = apply_smote(X_train, y_train)

    # Tạo 10-fold stratified CV trên tập train_bal
    skf = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)
    cv_indices = []
    for fold, (train_idx, val_idx) in enumerate(skf.split(X_train_bal, y_train_bal)):
        cv_indices.append(
            {
                "fold": fold,
                "train_idx": train_idx.tolist(),
                "val_idx": val_idx.tolist(),
            }
        )

    # Lưu numpy arrays
    np.save(PROCESSED_DIR / f"{dataset_name}_X_train.npy", X_train_bal)
    np.save(PROCESSED_DIR / f"{dataset_name}_y_train.npy", y_train_bal)
    np.save(PROCESSED_DIR / f"{dataset_name}_X_val.npy", X_val)
    np.save(PROCESSED_DIR / f"{dataset_name}_y_val.npy", y_val)
    np.save(PROCESSED_DIR / f"{dataset_name}_X_test.npy", X_test)
    np.save(PROCESSED_DIR / f"{dataset_name}_y_test.npy", y_test)

    # Lưu pipeline & label encoder
    joblib.dump(
        pipeline,
        METADATA_DIR / f"{dataset_name}_preprocess_pipeline.pkl",
    )
    joblib.dump(
        label_encoder,
        METADATA_DIR / f"{dataset_name}_label_encoder.pkl",
    )

    # Lưu metadata (bao gồm cv indices)
    metadata = {
        "dataset": dataset_name,
        "config": asdict(config),
        "use_pca": use_pca,
        "pca_variance": pca_variance,
        "n_samples_raw": int(len(df)),
        "class_distribution_raw": {
            str(k): int(v) for k, v in df[config.target].value_counts().to_dict().items()
        },
        "n_samples_train_bal": int(len(y_train_bal)),
        "class_distribution_train_bal": {
            str(k): int(v) for k, v in pd.Series(y_train_bal).value_counts().to_dict().items()
        },
        "cv": cv_indices,
    }
    with open(METADATA_DIR / f"{dataset_name}_metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, ensure_ascii=False, indent=2)

    print(f"Đã tiền xử lý xong dataset '{dataset_name}'.")
    print(f"- Train (sau SMOTE): {X_train_bal.shape}, Test: {X_test.shape}, Val: {X_val.shape}")
    print(f"- Metadata lưu tại: {METADATA_DIR / f'{dataset_name}_metadata.json'}")


def main():
    parser = argparse.ArgumentParser(
        description="Tiền xử lý các dataset y tế (SMOTE, PCA, splits, CV)."
    )
    parser.add_argument(
        "--dataset",
        type=str,
        choices=list(DATASET_CONFIGS.keys()) + ["all"],
        default="all",
        help="Tên dataset cần tiền xử lý.",
    )
    parser.add_argument(
        "--no-pca",
        action="store_true",
        help="Tắt PCA (mặc định bật với 95% variance).",
    )
    args = parser.parse_args()

    use_pca = not args.no_pca

    if args.dataset == "all":
        for name in DATASET_CONFIGS:
            preprocess_dataset(name, use_pca=use_pca)
    else:
        preprocess_dataset(args.dataset, use_pca=use_pca)


if __name__ == "__main__":
    main()



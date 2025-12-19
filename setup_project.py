import os
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent


DIRS = [
    "data/raw",
    "data/processed",
    "data/models",
    "data/metadata",
    "logs",
    "config",
    "api",
    "monitoring",
    "tests",
]


FILES_WITH_TEMPLATES = {
    "api/__init__.py": "",
    "monitoring/__init__.py": "",
    "tests/__init__.py": "",
    "config/__init__.py": "",
    ".gitignore": """# Python
__pycache__/
*.py[cod]
*.pyo
*.pyd
*.so
.Python
env/
venv/
.venv/

# Data & models
data/models/
data/processed/
logs/

# VSCode / IDE
.vscode/
.idea/
""",
    "README.md": """## Healthcare Multimodal Classification System

Hệ thống phân loại dữ liệu y tế với Deep Fusion Model (DFM) và Gazelle Optimization Algorithm (GOA).

### Quick start

1. Tạo cấu trúc dự án:

```bash
python setup_project.py
```

2. Đặt các dataset vào thư mục `data/raw/`:
- `diabetes.csv`
- `cardiovascular.csv`
- `stroke.csv`

3. Tiền xử lý:

```bash
python preprocess_data.py
```

4. Huấn luyện:

```bash
python train.py --dataset diabetes --use-goa
python train.py --dataset cardiovascular --use-goa
python train.py --dataset stroke --use-goa
```

5. Export & Deploy:

```bash
python export_models.py
python api/main.py
```
""",
    "requirements.txt": """pandas>=2.0.0
numpy>=1.24.0
scikit-learn>=1.3.0
imbalanced-learn>=0.11.0
tensorflow==2.15.0
onnx>=1.15.0
tf2onnx>=1.16.0
fastapi>=0.111.0
uvicorn[standard]>=0.30.0
python-multipart>=0.0.9
joblib>=1.3.0
prometheus-client>=0.20.0
pyyaml>=6.0.0
loguru>=0.7.0
streamlit>=1.37.0
httpx>=0.27.0
pytest>=8.0.0
pytest-asyncio>=0.23.0
requests>=2.31.0
""",
    "config/training_config.yaml": """# Cấu hình huấn luyện mặc định
random_seed: 42

training:
  epochs: 50
  batch_size: 64
  learning_rate: 0.001
  validation_split: 0.1
  test_size: 0.2
  train_size: 0.7
  n_splits_cv: 10

goa:
  population_size: 30
  max_iterations: 50
  learning_rate_range: [0.0001, 0.1]
  batch_size_range: [8, 256]
  dropout_range: [0.1, 0.8]
  hidden_units_range: [32, 256]
""",
}


def create_directories():
    for d in DIRS:
        path = PROJECT_ROOT / d
        path.mkdir(parents=True, exist_ok=True)


def create_files():
    for rel_path, content in FILES_WITH_TEMPLATES.items():
        file_path = PROJECT_ROOT / rel_path
        if not file_path.parent.exists():
            file_path.parent.mkdir(parents=True, exist_ok=True)
        if not file_path.exists():
            file_path.write_text(content, encoding="utf-8")


def main():
    print("Tạo cấu trúc dự án cho hệ thống Healthcare DFM + GOA...")
    create_directories()
    create_files()
    print("Hoàn tất.")
    print("Tiếp theo:")
    print("1) Đặt các file dataset vào thư mục 'data/raw/'.")
    print("2) Chạy: python preprocess_data.py (sẽ được triển khai ở bước kế tiếp).")


if __name__ == "__main__":
    main()



# Hệ thống Phân loại Dữ liệu Y tế Hiệu quả

Một hệ thống AI toàn diện để dự đoán bệnh tiểu đường, tim mạch và đột quỵ sử dụng **Mô hình Deep Fusion (DFM)** và **Thuật toán Tối ưu hóa Gazelle (GOA)**. Dựa trên nghiên cứu năm 2025 của J. Arockia Jaya & K. Mahalakshmi.

## Tính năng Chính

- **Học sâu Đa phương thức (Multimodal Deep Learning)**: Triển khai DFM với kiến trúc được tối ưu hóa.
- **AutoML**: Tối ưu hóa siêu tham số dựa trên GOA để đạt độ chính xác tối đa.
- **Sẵn sàng cho Production**: Máy chủ FastAPI với kiến trúc hiệu năng cao.
- **Giám sát (Monitoring)**: Dashboard Streamlit thời gian thực + Metrics Prometheus + Phát hiện Data Drift bằng kiểm định Kolmogorov-Smirnov.
- **Có thể mở rộng (Scalable)**: Đóng gói Docker để dễ dàng triển khai.

## Cấu trúc Dự án

```
├── api/                # Ứng dụng FastAPI
├── data/               # Dữ liệu và Mô hình
├── monitoring/         # Dashboard Streamlit & Metrics
├── tests/              # Unit Tests
├── docker-compose.yml  # Cấu hình Triển khai
├── goa_optimizer.py    # Thuật toán Tối ưu hóa Gazelle
├── models.py           # Kiến trúc Deep Fusion Model
├── preprocess_data.py  # Pipeline xử lý dữ liệu (SMOTE, PCA)
├── train.py            # Script huấn luyện với GOA
├── export_models.py    # Xuất mô hình (ONNX/SavedModel)
└── requirements.txt    # Các thư viện phụ thuộc
```

## Hướng dẫn Nhanh

### 1. Cài đặt Môi trường
```bash
python setup_project.py
pip install -r requirements.txt
```

### 2. Chuẩn bị Dữ liệu
Đặt các file CSV của bạn (`diabetes.csv`, `cardiovascular.csv`, `stroke.csv`) vào thư mục `data/raw/`. Sau đó chạy:
```bash
python preprocess_data.py
```
Bước này sẽ xử lý Giá trị thiếu, Mã hóa, Chuẩn hóa, PCA (95%), và cân bằng dữ liệu bằng SMOTE.

### 3. Huấn luyện Mô hình (với Tối ưu hóa GOA)
Huấn luyện các mô hình với thuật toán Gazelle được bật:
```bash
python train.py --dataset diabetes --use-goa
python train.py --dataset cardiovascular --use-goa
python train.py --dataset stroke --use-goa
```

### 4. Xuất Mô hình
Chuyển đổi các mô hình đã huấn luyện sang định dạng SavedModel và ONNX để đưa vào production:
```bash
python export_models.py --dataset diabetes
python export_models.py --dataset cardiovascular
python export_models.py --dataset stroke
```

### 5. Khởi chạy Server Production
Chạy API và Dashboard sử dụng Docker:
```bash
docker-compose up --build
```
- **API**: http://localhost:8000/docs
- **Dashboard**: http://localhost:8501

## Tài liệu API

Các endpoint cụ thể để dự đoán là:
- `POST /predict/diabetes`
- `POST /predict/cardiovascular`
- `POST /predict/stroke`

Ví dụ Payload (`/predict/diabetes`):
```json
{
  "patient_id": "P001",
  "age": 45,
  "gender": "Female",
  "pregnancies": 2,
  "glucose": 145,
  "blood_pressure": 72,
  "skin_thickness": 35,
  "insulin": 0,
  "bmi": 33.6,
  "diabetes_pedigree_function": 0.6
}
```

## Giám sát (Monitoring)
Hệ thống bao gồm tính năng tự động **Phát hiện Trôi dạt Dữ liệu (Data Drift)**.
- **Metrics**: Được expose tại `/metrics` cho Prometheus.
- **Dashboard**: Trực quan hóa độ chính xác và sự trôi dạt dữ liệu trên Streamlit app.

## Tài liệu & Tích hợp (Documentation & Microservices)

Hệ thống đã được thiết lập để sẵn sàng tích hợp vào dự án **MERN Stack** theo hướng **Microservices**:

*   **[Hướng dẫn Tích hợp (MERN)](file:///C:/Users/adminds/.gemini/antigravity/brain/311f3fcb-2d3e-4375-88d3-f9b5f6c59618/integration_guide.md)**: Cách Node.js/Express gọi API từ AI Service.
*   **[Kế hoạch Triển khai (Deployment)](file:///C:/Users/adminds/.gemini/antigravity/brain/311f3fcb-2d3e-4375-88d3-f9b5f6c59618/deployment_guide.md)**: Chiến lược deploy lên Production và CI/CD.

## Kiểm tra nhanh
Để kiểm tra API, bạn có thể sử dụng:
- `test_diabetes_curl.bat`: Script kiểm tra nhanh bằng lệnh curl.
- `verify_installation.py`: Script Python kiểm tra chi tiết trạng thái model.

## Mục tiêu Đánh giá
- Độ chính xác (Accuracy): >98%
- F1-Score: >98%
- Độ trễ (Latency): <100ms

# 🚁 Drone Object Detection – VisDrone2019

Ứng dụng **phát hiện vật thể trên ảnh chụp từ drone** sử dụng nhiều model deep learning (YOLOv5, YOLOv8, YOLOv11, RT-DETR), được train trên bộ dataset [VisDrone2019](https://github.com/VisDrone/VisDrone-Dataset). Hệ thống được chia thành **Backend (FastAPI)** và **Frontend (Gradio)**, hỗ trợ triển khai bằng **Docker Compose**.

---

## 📑 Mục lục

- [Tính năng](#-tính-năng)
- [Kiến trúc hệ thống](#-kiến-trúc-hệ-thống)
- [Cấu trúc thư mục](#-cấu-trúc-thư-mục)
- [Các model hỗ trợ](#-các-model-hỗ-trợ)
- [Các class phát hiện](#-các-class-phát-hiện)
- [Cài đặt & Chạy](#-cài-đặt--chạy)
  - [Docker Compose (Khuyên dùng)](#docker-compose-khuyên-dùng)
  - [Chạy thủ công](#chạy-thủ-công)
- [API Endpoints](#-api-endpoints)
- [SAHI – Sliced Aided Hyper Inference](#-sahi--sliced-aided-hyper-inference)
- [Dataset](#-dataset)
- [Tech Stack](#-tech-stack)

---

## ✨ Tính năng

- 🎯 **Multi-model** – Chọn giữa 5 model detection (YOLOv5, YOLOv8, YOLOv11, YOLOv8-SAHI, RT-DETR)
- 🔪 **SAHI (Sliced Aided Hyper Inference)** – Cắt ảnh lớn thành các tile nhỏ 640×640 rồi merge kết quả bằng Batched NMS, giúp phát hiện vật thể nhỏ tốt hơn
- 🖼️ **Giao diện Gradio** – Upload ảnh, chọn model/mode, điều chỉnh confidence threshold, xem kết quả trực quan
- 📊 **Thống kê theo class** – Hiển thị số lượng detection theo từng class, hỗ trợ filter theo class
- 🐳 **Docker-ready** – Deploy nhanh bằng Docker Compose với healthcheck
- ⚡ **Auto device** – Tự động chọn GPU (CUDA) nếu có, fallback về CPU

---

## 🏗️ Kiến trúc hệ thống

```
┌─────────────────┐         HTTP          ┌─────────────────┐
│                 │  ───────────────────►  │                 │
│   Frontend      │   POST /predict       │   Backend       │
│   (Gradio)      │   POST /visualize     │   (FastAPI)     │
│   :7860         │  ◄───────────────────  │   :8000         │
│                 │      JSON / JPEG      │                 │
└─────────────────┘                       └────────┬────────┘
                                                   │
                                          ┌────────▼────────┐
                                          │  Model Weights  │
                                          │  (YOLOv5/v8/v11 │
                                          │   RT-DETR)      │
                                          └─────────────────┘
```

---

## 📂 Cấu trúc thư mục

```
Drone_image_detection/
├── compose.yaml                 # Docker Compose config
├── back_end/
│   ├── main.py                  # FastAPI app + lifespan (load/unload models)
│   ├── Dockerfile
│   ├── requirements.txt
│   ├── .dockerignore
│   ├── core/
│   │   └── config.py            # Danh sách model, device, weight paths
│   ├── models/
│   │   └── registry.py          # Load/get/unload YOLO & RT-DETR models
│   ├── routers/
│   │   ├── detection.py         # POST /predict, POST /visualize
│   │   └── system.py            # GET /health, GET /models
│   ├── schemas/
│   │   └── detection.py         # Pydantic schemas (Detection, PredictResponse)
│   ├── services/
│   │   ├── detection_service.py # Logic chạy inference (full & SAHI mode)
│   │   ├── slicing.py           # Cắt ảnh thành tile, merge kết quả (NMS)
│   │   ├── preprocess.py        # Đọc ảnh upload → PIL Image
│   │   └── visualize.py         # Vẽ bounding box + legend lên ảnh
│   └── weights/                 # Chứa các file .pt (pre-trained weights)
│       ├── best_yolov5.pt
│       ├── best_yolov8_640.pt
│       ├── best_yolov8_sahi.pt
│       ├── best_yolov11.pt
│       └── best_rt_detr.pt
└── front_end/
    ├── app.py                   # Gradio UI
    ├── Dockerfile
    └── requirements.txt
```

---

## 🤖 Các model hỗ trợ

| Tên model       | Kiến trúc  | Weight file            | Ghi chú                                |
|------------------|-----------|------------------------|-----------------------------------------|
| `yolov8s`        | YOLOv8    | `best_yolov8_640.pt`   | Model chính, balanced speed/accuracy    |
| `yolov5su`       | YOLOv5    | `best_yolov5.pt`       | Model nhẹ, tốc độ nhanh                |
| `yolo11s`        | YOLOv11   | `best_yolov11.pt`      | Phiên bản mới nhất của YOLO             |
| `yolov8s-sahi`   | YOLOv8    | `best_yolov8_sahi.pt`  | Được train riêng cho mode SAHI          |
| `rtdetr`         | RT-DETR   | `best_rt_detr.pt`      | Transformer-based, không cần NMS        |

---

## 🏷️ Các class phát hiện

Hệ thống phát hiện **10 class** vật thể thường gặp trên ảnh drone (theo chuẩn VisDrone):

| Class              | Mô tả              |
|--------------------|---------------------|
| `pedestrian`       | Người đi bộ         |
| `people`           | Nhóm người          |
| `bicycle`          | Xe đạp              |
| `car`              | Ô tô                |
| `van`              | Xe van              |
| `truck`            | Xe tải              |
| `tricycle`         | Xe ba bánh           |
| `awning-tricycle`  | Xe ba bánh có mái   |
| `bus`              | Xe buýt             |
| `motor`            | Xe máy              |

---

## 🚀 Cài đặt & Chạy

### Yêu cầu

- Python 3.11+
- Docker & Docker Compose (nếu dùng Docker)
- (Tùy chọn) NVIDIA GPU + CUDA cho inference nhanh hơn

### Docker Compose (Khuyên dùng)

```bash
# Clone project và đảm bảo thư mục weights có đầy đủ file .pt

# Build và chạy
docker compose up --build

# Backend: http://localhost:8000
# Frontend: http://localhost:7860
```

> [!NOTE]
> Docker image mặc định dùng **CPU**. Nếu muốn dùng GPU, cần thêm cấu hình `deploy.resources.reservations.devices` trong `compose.yaml` và dùng base image có CUDA.

### Chạy thủ công

**1. Backend (FastAPI)**

```bash
cd back_end

# Tạo virtual environment
python -m venv .venv
.venv\Scripts\activate        # Windows
# source .venv/bin/activate   # Linux/macOS

# Cài PyTorch (CPU)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
# Hoặc PyTorch (CUDA) – xem https://pytorch.org/get-started/locally/

# Cài dependencies
pip install -r requirements.txt

# Chạy server
cd ..
uvicorn back_end.main:app --host 0.0.0.0 --port 8000
```

**2. Frontend (Gradio)**

```bash
cd front_end

pip install -r requirements.txt

python app.py
# Mở trình duyệt: http://localhost:7860
```

### Biến môi trường

| Biến                | Mặc định                     | Mô tả                                       |
|---------------------|------------------------------|----------------------------------------------|
| `WEIGHTS_DIR`       | `back_end/weights`           | Thư mục chứa file weight `.pt`               |
| `INFERENCE_DEVICE`  | `auto`                       | `auto` / `cuda` / `cpu`                      |
| `API_URL`           | `http://localhost:8000`      | URL backend (dùng cho frontend)              |

---

## 📡 API Endpoints

### `GET /health`

Kiểm tra trạng thái server.

```json
{ "status": "ok" }
```

### `GET /models`

Lấy danh sách model đã load.

```json
{ "models": ["yolov8s", "yolov5su", "yolo11s", "yolov8s-sahi", "rtdetr"] }
```

### `POST /predict`

Gửi ảnh lên và nhận kết quả detection dạng JSON.

**Parameters:**

| Param   | Type   | Default    | Mô tả                               |
|---------|--------|------------|--------------------------------------|
| `file`  | File   | (bắt buộc) | Ảnh upload                           |
| `model` | string | `yolov8s`  | Tên model                           |
| `mode`  | string | `null`     | `full` hoặc `sahi` (null = tự chọn) |
| `conf`  | float  | `0.25`     | Confidence threshold (0–1)           |

**Response:**

```json
{
  "model": "yolov8s",
  "mode": "full",
  "num_forwards": 1,
  "num_detections": 42,
  "counts": { "car": 20, "pedestrian": 15, "motor": 7 },
  "latency_ms": 123.4,
  "detections": [
    {
      "class_name": "car",
      "confidence": 0.892,
      "bbox": [100.0, 200.0, 350.5, 400.2]
    }
  ]
}
```

### `POST /visualize`

Giống `/predict` nhưng trả về **ảnh JPEG** đã vẽ bounding box, metadata nằm trong response headers (`X-Model`, `X-Mode`, `X-Num-Detections`, `X-Latency-Ms`, ...).

---

## 🔪 SAHI – Sliced Aided Hyper Inference

Ảnh drone thường có **độ phân giải rất cao** (2000×1500 trở lên) với nhiều **vật thể nhỏ**. SAHI giải quyết vấn đề này bằng cách:

1. **Cắt ảnh** thành các tile 640×640 với overlap 20%
2. **Chạy inference** trên ảnh gốc (full) + tất cả các tile (batch)
3. **Loại bỏ** các box chạm mép tile (vật thể bị cắt dở)
4. **Dời toạ độ** box từ tile về ảnh gốc
5. **Merge** bằng Batched NMS (IoU = 0.5) để loại bỏ box trùng lặp

```
Mode "full":  1 lần forward → nhanh nhưng dễ miss vật thể nhỏ
Mode "sahi":  1 + N lần forward → chậm hơn nhưng detect tốt hơn
```

---

## 📊 Dataset

**VisDrone2019-DET** – Bộ dataset chuẩn cho object detection từ drone, bao gồm:

- **6,471 ảnh training** + **548 ảnh validation** + **1,610 ảnh test**
- Chụp bằng drone tại nhiều địa điểm, thời tiết, và độ cao khác nhau ở Trung Quốc
- 10 class vật thể (pedestrian, car, bus, truck, ...)
- Annotation dạng bounding box

> 🔗 [VisDrone Dataset – GitHub](https://github.com/VisDrone/VisDrone-Dataset)

---

## 🛠️ Tech Stack

| Thành phần   | Công nghệ                                               |
|-------------|----------------------------------------------------------|
| Backend     | **FastAPI**, Uvicorn, Pydantic                           |
| Frontend    | **Gradio** (≥ 5.0)                                      |
| ML Models   | **Ultralytics** (YOLOv5, YOLOv8, YOLOv11), **RT-DETR**  |
| Deep Learning | **PyTorch**, TorchVision                               |
| Image Processing | OpenCV, Pillow, NumPy                              |
| Deployment  | **Docker**, Docker Compose                               |
| Language    | Python 3.11                                              |

---

## 📄 License

*Chưa có license.*

---

<p align="center">
  Made with ❤️ for drone object detection research
</p>

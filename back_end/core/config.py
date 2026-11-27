import os
from pathlib import Path
from enum import Enum

WEIGHTS_DIR = os.getenv(
    "WEIGHTS_DIR", str(Path(__file__).resolve().parent.parent / "weights")
)
DEVICE = os.getenv("INFERENCE_DEVICE", "auto")

MODELS = {
    "yolov8s": ("yolo", f"{WEIGHTS_DIR}/best_yolov8_640.pt"),
    "yolov5su": ("yolo", f"{WEIGHTS_DIR}/best_yolov5.pt"),
    "yolo11s": ("yolo", f"{WEIGHTS_DIR}/best_yolov11.pt"),
    "yolov8s-sahi": ("yolo", f"{WEIGHTS_DIR}/best_yolov8_sahi.pt"),
    "rtdetr": ("rtdetr", f"{WEIGHTS_DIR}/best_rt_detr.pt"),
}


class ModelName(str, Enum):
    yolov8s = "yolov8s"
    yolov5su = "yolov5su"
    yolo11s = "yolo11s"
    yolov8s_sahi = "yolov8s-sahi"
    rtdetr = "rtdetr"

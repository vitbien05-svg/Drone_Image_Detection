from fastapi import HTTPException
from ultralytics import RTDETR, YOLO
from back_end.core.config import MODELS
import torch
from pathlib import Path
from back_end.core.config import DEVICE


def resolve_device():
    if DEVICE == "auto":
        return 0 if torch.cuda.is_available() else "cpu"
    return 0 if DEVICE == "cuda" else "cpu"


ml = {}  # chỗ cất model đã load


def load_all():
    for name, (arch, path) in MODELS.items():
        if arch == "rtdetr":
            model = RTDETR(path)
        else:
            model = YOLO(path)
        ml[name] = model
        print(f"[startup] {name} loaded")


def unload_all():
    ml.clear()
    print("[shutdown] models released")


def get_model(name: str):
    if name not in ml:
        raise HTTPException(
            status_code=404,
            detail=f"Model '{name}' not found. Available: {list(ml)}",
        )
    return ml[name]

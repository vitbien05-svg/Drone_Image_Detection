from collections import Counter
from typing import Literal

import cv2
from fastapi import APIRouter, File, Query, UploadFile
from fastapi.responses import Response

from back_end.core.config import ModelName
from back_end.schemas.detection import PredictResponse
from back_end.services.detection_service import resolve_mode, run_detection
from back_end.services.preprocess import read_image
from back_end.services.visualize import draw_boxes

router = APIRouter(tags=["detection"])


@router.post("/predict", response_model=PredictResponse)
def predict(
    file: UploadFile = File(...),
    conf: float = Query(0.25, ge=0, le=1),
    model: ModelName = Query("yolov8s"),
    mode: Literal["full", "sahi"] | None = Query(None),
):
    img = read_image(file)
    mode = resolve_mode(model, mode)

    boxes, scores, classes, names, latency_ms, num_forwards = run_detection(
        img, model, conf, mode
    )
    detections = []
    for box, score, cls in zip(boxes.tolist(), scores.tolist(), classes.tolist()):
        detections.append(
            {
                "class_name": names[cls],
                "confidence": round(score, 3),
                "bbox": [round(v, 1) for v in box],
            }
        )

    counts = Counter(d["class_name"] for d in detections)
    return {
        "model": model,
        "mode": mode,
        "num_forwards": num_forwards,
        "num_detections": len(detections),
        "counts": dict(counts),
        "latency_ms": round(latency_ms, 1),
        "detections": detections,
    }


@router.post("/visualize")
def visualize(
    file: UploadFile = File(...),
    conf: float = Query(0.25, ge=0, le=1),
    model: ModelName = Query("yolov8s"),
    mode: Literal["full", "sahi"] | None = Query(None),
):
    img = read_image(file)
    mode = resolve_mode(model, mode)

    boxes, scores, classes, names, latency_ms, num_forwards = run_detection(
        img, model, conf, mode
    )
    plotted = draw_boxes(img, boxes, scores, classes, names)
    _, buf = cv2.imencode(".jpg", plotted)

    counts = Counter(names[int(c)] for c in classes)
    return Response(
        content=buf.tobytes(),
        media_type="image/jpeg",
        headers={
            "X-Model": model,
            "X-Mode": mode,
            "X-Num-Detections": str(len(boxes)),
            "X-Num-Forwards": str(num_forwards),
            "X-Counts": str(dict(counts)),
            "X-Latency-Ms": f"{latency_ms:.1f}",
        },
    )

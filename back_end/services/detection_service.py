import time

import numpy as np

from back_end.models.registry import get_model
from back_end.services.slicing import drop_border_boxes, make_slices, merge


def resolve_mode(model_name: str, mode: str | None) -> str:
    """Không chỉ định mode thì: model SAHI chạy sahi, model khác chạy full."""
    if mode is None:
        return "sahi" if model_name == "yolov8s-sahi" else "full"
    return mode


def to_numpy(r):
    b = r.boxes
    return (
        b.xyxy.cpu().numpy(),
        b.conf.cpu().numpy(),
        b.cls.cpu().numpy().astype(np.int64),
    )


def run_detection(img, model_name: str, conf: float, mode: str):
    detect_model = get_model(model_name)
    w, h = img.size
    tiles = make_slices(w, h, size=640, overlap=0.2)

    t0 = time.perf_counter()
    if mode == "full" or len(tiles) == 1:  # ảnh nhỏ hơn 1 ô thì cắt cũng vô ích
        r = detect_model.predict(img, imgsz=640, conf=conf, verbose=False)[0]
        boxes, scores, classes = to_numpy(r)
        num_forwards = 1
    else:
        # chạy ảnh full + tất cả các ô trong 1 lần gọi (batch)
        crops = [img.crop(t) for t in tiles]
        results = detect_model.predict(
            [img] + crops, imgsz=640, conf=conf, verbose=False
        )

        all_boxes, all_scores, all_classes = [], [], []

        # kết quả ảnh full: giữ nguyên
        b, s, c = to_numpy(results[0])
        all_boxes.append(b)
        all_scores.append(s)
        all_classes.append(c)

        # kết quả từng ô: bỏ box ở mép, dời toạ độ về ảnh gốc
        for tile, r in zip(tiles, results[1:]):
            b, s, c = to_numpy(r)
            keep = drop_border_boxes(b, tile, w, h)
            x1, y1 = tile[0], tile[1]
            all_boxes.append(b[keep] + np.array([x1, y1, x1, y1]))
            all_scores.append(s[keep])
            all_classes.append(c[keep])

        boxes, scores, classes = merge(
            np.concatenate(all_boxes),
            np.concatenate(all_scores),
            np.concatenate(all_classes),
            iou=0.5,
            max_det=500,
        )
        num_forwards = 1 + len(tiles)
    latency_ms = (time.perf_counter() - t0) * 1000

    return boxes, scores, classes, detect_model.names, latency_ms, num_forwards

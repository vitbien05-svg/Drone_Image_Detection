import numpy as np
import torch
from torchvision.ops import batched_nms


def make_slices(w, h, size=640, overlap=0.2):
    """Cắt ảnh w×h thành các ô size×size chồng nhau. Trả list (x1, y1, x2, y2)."""

    def starts(L):
        if L <= size:
            return [0]
        step = int(size * (1 - overlap))
        xs = list(range(0, L - size, step)) + [L - size]  # ô cuối sát mép ảnh
        return sorted(set(xs))

    return [
        (x, y, min(x + size, w), min(y + size, h)) for y in starts(h) for x in starts(w)
    ]


def drop_border_boxes(boxes, tile, w, h, margin=2):
    """True = giữ box. Bỏ box chạm mép ô (mép nằm trong ảnh): đó là object bị cắt dở."""
    x1, y1, x2, y2 = tile
    keep = np.ones(len(boxes), dtype=bool)
    if x1 > 0:
        keep &= boxes[:, 0] > margin
    if y1 > 0:
        keep &= boxes[:, 1] > margin
    if x2 < w:
        keep &= boxes[:, 2] < (x2 - x1) - margin
    if y2 < h:
        keep &= boxes[:, 3] < (y2 - y1) - margin
    return keep


def merge(boxes, scores, classes, iou=0.5, max_det=300):
    """Gộp box từ ảnh full + các ô: NMS theo từng class, giữ tối đa max_det box."""
    if len(boxes) == 0:
        return boxes, scores, classes
    keep = batched_nms(
        torch.from_numpy(boxes).float(),
        torch.from_numpy(scores).float(),
        torch.from_numpy(classes),
        iou,
    )
    keep = keep[:max_det].numpy()  # batched_nms đã sắp theo score giảm dần
    return boxes[keep], scores[keep], classes[keep]

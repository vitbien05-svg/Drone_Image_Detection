from collections import Counter

import cv2
import numpy as np
import torch
from ultralytics.engine.results import Results
from ultralytics.utils.plotting import colors


def draw_legend(canvas, classes, names):
    counts = Counter(classes.tolist())
    lines = [f"Total: {len(classes)}"] + [
        f"{names[c]}: {n}" for c, n in counts.most_common()
    ]
    scale = 1.2
    W = canvas.shape[1]
    k = (
        max(W / 1400, 0.5) * scale
    )  # ảnh rộng 1400 px -> k = 1; ảnh nhỏ thì k nhỏ, nhưng không dưới 0.5

    line_h = int(18 * k)  # chiều cao 1 dòng
    panel_w = int(150 * k)  # chiều rộng bảng
    x0 = W - panel_w

    cv2.rectangle(canvas, (x0, 0), (W, line_h * len(lines) + int(6 * k)), (0, 0, 0), -1)
    for i, text in enumerate(lines):
        y = line_h * (i + 1)
        if i > 0:
            c = counts.most_common()[i - 1][0]
            cv2.rectangle(
                canvas,
                (x0 + int(6 * k), y - int(10 * k)),
                (x0 + int(16 * k), y),
                colors(c, True),
                -1,
            )
        cv2.putText(
            canvas,
            text,
            (x0 + int(22 * k), y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.4 * k,
            (255, 255, 255),
            1,
        )
    return canvas


def draw_boxes(img, boxes, scores, classes, names):
    canvas = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)
    data = np.concatenate([boxes, scores[:, None], classes[:, None]], axis=1)
    res = Results(
        orig_img=canvas, path="", names=names, boxes=torch.from_numpy(data).float()
    )
    plotted = res.plot(labels=False, conf=True, line_width=1)  # tắt cả tên lẫn conf
    return draw_legend(np.ascontiguousarray(plotted), classes, names)

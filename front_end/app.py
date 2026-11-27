"""
Giao diện Gradio (MVP) cho Drone Image Detection.

python app.py
http://localhost:7860
"""

import os

import gradio as gr
import requests
from PIL import Image, ImageDraw, ImageFont

# Địa chỉ backend. Chạy trên máy: localhost. Chạy trong Docker: http://backend:8000
API_URL = os.getenv("API_URL", "http://localhost:8000")

# Màu cho từng class (nên trùng với màu trong services/visualize.py)
CLASS_COLORS = {
    "pedestrian": "#E6194B",
    "people": "#F58231",
    "bicycle": "#FFE119",
    "car": "#3CB44B",
    "van": "#42D4F4",
    "truck": "#4363D8",
    "tricycle": "#911EB4",
    "awning-tricycle": "#F032E6",
    "bus": "#A9A9A9",
    "motor": "#9A6324",
}


# ============ 1. Các hàm gọi API ============


def check_health():
    """Gọi GET /health để xem backend còn sống không."""
    try:
        response = requests.get(f"{API_URL}/health", timeout=3)
        if response.status_code == 200:
            return "🟢 API running"
    except requests.exceptions.RequestException:
        pass
    return "🔴 Cannot connect to API"


def get_model_list():
    """Gọi GET /models để lấy danh sách model."""
    try:
        response = requests.get(f"{API_URL}/models", timeout=3)
        data = response.json()
        # Backend có thể trả về list, hoặc dict dạng {"models": [...]}
        if isinstance(data, dict):
            data = data["models"]
        return data
    except Exception:
        # Backend chưa chạy thì dùng danh sách mặc định
        return ["yolov8s", "yolov5su", "yolo11s", "yolov8s-sahi", "rtdetr"]


def call_predict(image_path, model, mode, conf):
    """Gửi ảnh lên POST /predict, nhận về JSON (PredictResponse)."""
    params = {"model": model, "mode": mode, "conf": conf}

    with open(image_path, "rb") as f:
        response = requests.post(
            f"{API_URL}/predict",
            files={"file": f},
            params=params,  # nếu backend nhận tham số bằng Form thì đổi thành data=params
            timeout=300,  # sahi trên CPU có thể chạy lâu
        )

    if response.status_code != 200:
        raise gr.Error(f"Backend error {response.status_code}: {response.text}")
    return response.json()


# ============ 2. Các hàm tạo phần hiển thị ============


def draw_boxes(image_path, detections):
    """Vẽ box + confidence lên 1 ảnh duy nhất."""
    image = Image.open(image_path).convert("RGB")
    draw = ImageDraw.Draw(image)

    line_width = max(2, image.width // 500)  # ảnh càng to thì viền càng dày
    font_size = max(12, image.width // 120)  # ảnh càng to thì chữ càng to
    font = ImageFont.load_default(size=font_size)

    for det in detections:
        x1, y1, x2, y2 = det["bbox"]
        color = CLASS_COLORS.get(det["class_name"], "#FFFFFF")

        # 1. Vẽ khung
        draw.rectangle([x1, y1, x2, y2], outline=color, width=line_width)

        # 2. Vẽ nhãn phía trên khung:
        label = f"{det['confidence']:.2f}"
        left, top, right, bottom = draw.textbbox((x1, y1), label, font=font)
        text_h = bottom - top
        label_y = y1 - text_h - 4 if y1 - text_h - 4 > 0 else y1
        draw.rectangle(
            [x1, label_y, x1 + (right - left) + 4, label_y + text_h + 4], fill=color
        )
        draw.text((x1 + 2, label_y + 2 - top + y1), label, fill="white", font=font)

    return image


def stat_cards_html(result):
    """2 ô số lớn: số box và thời gian (ms), kèm dòng số lần forward."""
    card = "background:#f3f4f6;border-radius:8px;padding:10px 12px;flex:1"
    return f"""
    <div style="display:flex;gap:8px">
      <div style="{card}">
        <div style="font-size:13px;color:#6b7280">Box</div>
        <div style="font-size:26px;font-weight:600">{result['num_detections']}</div>
      </div>
      <div style="{card}">
        <div style="font-size:13px;color:#6b7280">ms</div>
        <div style="font-size:26px;font-weight:600">{result['latency_ms']:.0f}</div>
      </div>
    </div>
    <div style="font-size:13px;color:#6b7280;margin-top:8px">
      {result['num_forwards']} number of forward · {result['mode']}
    </div>
    """


# ============ 3. Hàm chạy khi bấm nút ============


def detect(image_path, model, mode, conf):
    if image_path is None:
        raise gr.Error("Bạn chưa chọn ảnh")

    try:
        result = call_predict(image_path, model, mode, conf)
    except requests.exceptions.ConnectionError:
        raise gr.Error("Không kết nối được backend. Backend đã chạy chưa?")

    image = draw_boxes(image_path, result["detections"])

    # Danh sách class để bấm: "Tất cả (60)", "car (25)", ... nhiều nhất xếp trên
    choices = [(f"Tất cả ({result['num_detections']})", "all")]
    sorted_counts = sorted(
        result["counts"].items(), key=lambda item: item[1], reverse=True
    )
    for name, count in sorted_counts:
        if count > 0:
            choices.append((f"{name} ({count})", name))
    class_filter = gr.Radio(choices=choices, value="all")

    return image, stat_cards_html(result), class_filter, result


def filter_class(image_path, result, selected_class):
    """Chạy khi bấm vào 1 class: chỉ vẽ box của class đó, KHÔNG gọi lại API."""
    if result is None:
        return None
    if selected_class == "all":
        return draw_boxes(image_path, result["detections"])
    only_this_class = [
        det for det in result["detections"] if det["class_name"] == selected_class
    ]
    return draw_boxes(image_path, only_this_class)


# ============ 4. Giao diện ============

with gr.Blocks(title="Drone Detection") as demo:
    gr.Markdown("# 🚁 Drone Object Detection")

    with gr.Row():
        # Cột trái: chọn ảnh và tham số
        with gr.Column(scale=1, min_width=220):
            image_input = gr.Image(
                type="filepath",
                label="push image",
                height=180,
                sources=["upload", "clipboard"],
            )
            model_input = gr.Dropdown(
                choices=get_model_list(), value="yolov8s", label="Model"
            )
            mode_input = gr.Radio(["full", "sahi"], value="full", label="Mode")
            conf_input = gr.Slider(0.05, 0.95, value=0.25, step=0.05, label="Conf")
            run_button = gr.Button("Detect", variant="primary")
            status_text = gr.Markdown()

        # Cột giữa: ảnh kết quả
        with gr.Column(scale=4):
            image_output = gr.Image(label="Kết quả", height=600, show_label=False)

        # Cột phải: thống kê
        with gr.Column(scale=1, min_width=200):
            stats_output = gr.HTML()
            class_filter = gr.Radio(label="class filer")

    # Nơi cất kết quả /predict để lọc class mà không phải gọi lại API
    result_state = gr.State()

    run_button.click(
        fn=detect,
        inputs=[image_input, model_input, mode_input, conf_input],
        outputs=[image_output, stats_output, class_filter, result_state],
    )
    class_filter.change(
        fn=filter_class,
        inputs=[image_input, result_state, class_filter],
        outputs=image_output,
    )
    demo.load(fn=check_health, outputs=status_text)  # kiểm tra backend khi mở trang


if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7860)

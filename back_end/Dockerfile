
FROM python:3.11-slim

# 2. Cài 2 thư viện hệ thống mà OpenCV cần 
RUN apt-get update && apt-get install -y libgl1 libglib2.0-0

WORKDIR /app

RUN pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu

COPY requirements.txt .
RUN pip install -r requirements.txt


COPY . ./back_end/

# 7. Lệnh chạy server (giống lúc bạn gõ uvicorn trên máy)
CMD ["uvicorn", "back_end.main:app", "--host", "0.0.0.0", "--port", "8000"]
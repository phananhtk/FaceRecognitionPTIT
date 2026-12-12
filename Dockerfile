# Một image dùng cho cả 2 microservice: web admin (app.py) và service nhận dạng (recognizer.py).
# Mô hình ONNX không đóng vào image: mount ./models (tải bằng scripts/fetch_models.sh).
FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1 TZ=Asia/Ho_Chi_Minh
RUN apt-get update && apt-get install -y --no-install-recommends tzdata libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt .
# Trong container không có màn hình -> OpenCV bản headless (vẫn đọc được RTSP qua FFmpeg đi kèm)
RUN sed 's/^opencv-python\b/opencv-python-headless/' requirements.txt > /tmp/req.txt \
    && pip install -r /tmp/req.txt

COPY *.py schema.sql ./
COPY templates templates
COPY static static
RUN useradd --uid 1000 --create-home app && mkdir -p /app/data /app/models && chown app /app/data
USER app

EXPOSE 5001 8001
CMD ["python", "app.py"]

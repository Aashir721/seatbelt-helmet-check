FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

# Shared libraries that OpenCV needs
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# Dependencies first, so that a code change does not install them again.
# torch comes from the CPU index: the Linux build on PyPI brings GBs of CUDA.
WORKDIR /app
COPY requirements.txt ./
RUN grep -E '^torch(vision)?==' requirements.txt > /tmp/torch.txt \
    && pip install -r /tmp/torch.txt --index-url https://download.pytorch.org/whl/cpu \
    && pip install -r requirements.txt \
    && rm /tmp/torch.txt \
    && YOLO_CONFIG_DIR=/tmp YOLO_AUTOINSTALL=false \
       python -c "import cv2, torch, ultralytics, easyocr; assert torch.version.cuda is None" \
    && rm -rf /tmp/*

# Code only: weights are mounted at /app/models, data lives in the /data volume
COPY main.py ./
COPY scripts/download_models.py ./scripts/
COPY src/ ./src/
COPY static/ ./static/

RUN useradd --system --uid 10001 --create-home app \
    && mkdir -p /app/models /data/easyocr /data/ultralytics /data/torch \
    && chown -R app:app /data

ENV SEATBELT_HOST=0.0.0.0 \
    SEATBELT_MODEL=/app/models/seatbelt_yolov8.pt \
    PLATE_MODEL=/app/models/plate_yolov8.pt \
    GATE_MODEL=/app/models/yolov8n.pt \
    HELMET_MODEL=/app/models/helmet_yolo11m.pt \
    SEATBELT_DOWNLOAD_HINT="docker compose -f docker/compose.yaml run --rm download-models" \
    EASYOCR_MODULE_PATH=/data/easyocr \
    YOLO_CONFIG_DIR=/data/ultralytics \
    YOLO_AUTOINSTALL=false \
    TORCH_HOME=/data/torch

# The app keeps violations.db, output/ and uploads_tmp/ in its working folder
WORKDIR /data
USER 10001:10001
EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=120s --retries=3 \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=4)"]

CMD ["python", "/app/main.py"]

FROM python:3.11-slim

COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv

ARG RUNTIME=cpu
ARG SPL_WHEEL_URL="https://github.com/chottokun/embedding-sentencepiece-lite/releases/download/v0.1.1/sentencepiece_lite-0.1.1-cp311-abi3-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl"

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    HF_HOME=/home/appuser/.cache/huggingface

WORKDIR /app

RUN uv pip install --system --no-cache \
        fastapi \
        "uvicorn[standard]" \
        numpy \
        huggingface_hub \
        "${SPL_WHEEL_URL}" && \
    if [ "${RUNTIME}" = "gpu" ]; then \
        uv pip install --system --no-cache \
            onnxruntime-gpu \
            nvidia-cudnn-cu12 \
            nvidia-cublas-cu12 \
            nvidia-cuda-runtime-cu12 \
            nvidia-cufft-cu12 \
            nvidia-curand-cu12 \
            nvidia-nvjitlink-cu12; \
    else \
        uv pip install --system --no-cache onnxruntime; \
    fi

RUN useradd --create-home --shell /bin/bash appuser && \
    mkdir -p /app/dist_assets /home/appuser/.cache/huggingface && \
    chown -R appuser:appuser /app /home/appuser/.cache

COPY --chown=appuser:appuser dist_assets/ruri_v3_lite.py dist_assets/ruri_v3_reranker_lite.py /app/dist_assets/
COPY --chown=appuser:appuser server/ /app/server/

USER appuser

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=10s --start-period=180s --retries=5 \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=5).read()"]

CMD ["uvicorn", "server.app:app", "--host", "0.0.0.0", "--port", "8000"]

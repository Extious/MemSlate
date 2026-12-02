FROM python:3.12-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    MEMSLATE_HOST=0.0.0.0 \
    MEMSLATE_PORT=6767 \
    MEMSLATE_DATA_DIR=/data \
    MEMSLATE_ENABLE_WORKER=true

COPY pyproject.toml README.md LICENSE ./
COPY memslate ./memslate

RUN pip install --no-cache-dir ".[onnx]" && mkdir -p /data

VOLUME ["/data"]
EXPOSE 6767

CMD ["memslate", "--host", "0.0.0.0", "--port", "6767"]

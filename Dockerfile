# Control plane image (webhooks, REST API, dashboard). Heavy agent work is dispatched to
# GitHub Actions by default, so this fits comfortably in free-tier containers (~100 MB RAM).
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

RUN apt-get update \
    && apt-get install -y --no-install-recommends git ca-certificates curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY pyproject.toml README.md LICENSE ./
COPY src ./src
RUN pip install ".[server,postgres]"

RUN useradd --create-home --uid 10001 autodev && mkdir -p /data && chown autodev:autodev /data
USER autodev

ENV AUTODEV_DATA_DIR=/data \
    AUTODEV_DATABASE_URL=sqlite:////data/autodev.db \
    AUTODEV_LOG_JSON=true \
    PORT=8000
EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s CMD curl -fsS "http://127.0.0.1:${PORT}/healthz" || exit 1

CMD ["sh", "-c", "exec uvicorn --factory autodev.server.app:create_app --host 0.0.0.0 --port ${PORT} --proxy-headers --forwarded-allow-ips='*'"]

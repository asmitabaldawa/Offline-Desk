FROM python:3.12-slim

ARG CREATED=unknown
ARG REVISION=unknown
ARG SOURCE=unknown
LABEL org.opencontainers.image.title="Offline Assistant" \
      org.opencontainers.image.description="Local desktop assistant and benchmark API" \
      org.opencontainers.image.created="${CREATED}" \
      org.opencontainers.image.revision="${REVISION}" \
      org.opencontainers.image.source="${SOURCE}"

WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    BENCHMARK_HOST=0.0.0.0 \
    BENCHMARK_DB=/data/benchmarks.db

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        libgl1 libx11-6 libxext6 libxrandr2 libxi6 libxcursor1 libxinerama1 \
        libgomp1 \
    && rm -rf /var/lib/apt/lists/* \
    && groupadd --system app \
    && useradd --system --gid app --home-dir /app --shell /usr/sbin/nologin app \
    && mkdir -p /data \
    && chown app:app /data

COPY requirements.txt .
RUN python -m pip install --no-cache-dir -r requirements.txt \
        flask==3.1.3 gunicorn==23.0.0

COPY . .
RUN chown -R app:app /app

USER app

EXPOSE 5001
VOLUME ["/data"]

HEALTHCHECK --interval=10s --timeout=5s --start-period=10s --retries=3 \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:5001/health', timeout=3)"]

CMD ["gunicorn", "-b", "0.0.0.0:5001", "--workers", "2", "benchmark_api:create_app()"]

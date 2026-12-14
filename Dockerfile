FROM python:3.12-slim

WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    BENCHMARK_HOST=0.0.0.0 \
    BENCHMARK_DB=/data/benchmarks.db

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        libgl1 libx11-6 libxext6 libxrandr2 libxi6 libxcursor1 libxinerama1 \
        libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN python -m pip install --no-cache-dir -r requirements.txt

COPY . .

EXPOSE 5001
VOLUME ["/data"]

CMD ["python", "benchmark_api.py"]

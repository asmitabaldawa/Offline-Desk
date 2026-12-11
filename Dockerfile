FROM python:3.12-slim

WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    BENCHMARK_HOST=0.0.0.0 \
    BENCHMARK_DB=/data/benchmarks.db

RUN python -m pip install --no-cache-dir "flask>=3.0"

COPY benchmark_api.py .

EXPOSE 5001
VOLUME ["/data"]
CMD ["python", "benchmark_api.py"]

FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

# Non-root user created early so it's a cached layer (no chown -R copying the model each build)
RUN useradd --create-home --uid 10001 appuser

# Heavy layer first (CPU wheels exist for cp312 x86_64 and aarch64)
RUN pip install torch==2.9.1 torchvision==0.24.1 --index-url https://download.pytorch.org/whl/cpu

COPY app/requirements.txt /app/app/requirements.txt
RUN pip install -r /app/app/requirements.txt

COPY app/ /app/app/

# Last: model artifacts change every build
COPY model/model.pt model/metrics.json /app/model/

USER appuser

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
  CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=3)"]

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]

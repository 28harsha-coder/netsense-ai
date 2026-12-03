# Small CPU image. For a GPU server, start from an nvidia/cuda or pytorch/pytorch base image.
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY src ./src
COPY docs/lab_kb ./docs/lab_kb

# Train at build time so the image ships with ready models (synthetic data, no torch).
RUN python -m netsense.train --no-dl --n-normal 6000

# Do not run as root inside the container
RUN useradd --create-home appuser && chown -R appuser /app
USER appuser

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=3s CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')"
CMD ["uvicorn", "netsense.api:app", "--host", "0.0.0.0", "--port", "8000"]

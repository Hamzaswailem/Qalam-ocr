# syntax=docker/dockerfile:1

# ---------------------------------------------------------------------------
# Qalam OCR: production image
#
# Runs the FastAPI service (qalam.main:app) under uvicorn. The DB schema is
# migrated automatically at startup (init_db -> `alembic upgrade head`), so the
# container is ready as soon as it boots.
#
# All Python deps ship manylinux wheels (PyMuPDF, Pillow, …), so the slim base
# needs no compiler/system build tools.
# ---------------------------------------------------------------------------
FROM python:3.13-slim AS base

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app

# Install dependencies first so this layer is cached across code-only changes.
COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

# BASE_DIR in qalam/core/config.py resolves to this WORKDIR (/app), so
# alembic.ini + alembic/ must sit here, and storage/ defaults to /app/storage.
COPY qalam/ ./qalam/
COPY alembic/ ./alembic/
COPY alembic.ini cli.py ./

RUN mkdir -p storage/pdf storage/markdown

# Run as an unprivileged user that owns the writable storage tree.
RUN useradd --create-home --uid 1000 appuser \
    && chown -R appuser:appuser /app
USER appuser

VOLUME ["/app/storage"]
EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
    CMD python -c "import urllib.request,sys; sys.exit(0) if urllib.request.urlopen('http://localhost:8000/health', timeout=3).status==200 else sys.exit(1)"

CMD ["python", "-m", "uvicorn", "qalam.main:app", "--host", "0.0.0.0", "--port", "8000"]

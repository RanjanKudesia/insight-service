# ---- Build stage ----
FROM python:3.12-slim AS builder

WORKDIR /app

# hatchling needs pyproject + README (referenced as the project readme) + the
# package source to build and install the app and its dependencies.
COPY pyproject.toml README.md ./
COPY app ./app

RUN pip install --upgrade pip \
    && pip install --no-cache-dir --prefix=/install .

# ---- Runtime stage ----
FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app
COPY --from=builder /install /usr/local
COPY . .

EXPOSE 8000

# Railway injects $PORT; default to 8000 for local runs. --timeout is set above
# the app's REQUEST_TIMEOUT_SECONDS budget (120s) so gunicorn does not kill a
# worker mid-request before the app's own timeout returns a clean 504.
CMD ["sh", "-c", "gunicorn app.main:app -w 2 -k uvicorn.workers.UvicornWorker --bind 0.0.0.0:${PORT:-8000} --timeout 180 --graceful-timeout 30"]

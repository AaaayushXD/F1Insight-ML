# F1Insight-ML runtime image
#
# Installs requirements-runtime.txt only. The full requirements.txt pulls the
# Linux `xgboost` wheel (depends on nvidia-nccl, ~1GB installed) plus shap,
# fastf1, optuna, matplotlib, and pytest, which the API process never imports.
# xgboost-cpu==2.1.4 matches the version the joblib models were trained with.

# ---------- Stage 1: install wheels ----------
FROM python:3.11-slim-bookworm AS builder

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /install

COPY requirements-runtime.txt .

# Wheels only: a source build of scipy/numpy leaves unstripped objects and
# balloons the prefix. Fail the build if a wheel is missing.
# Do not strip the .so files. strip mis-aligns NumPy's bundled OpenBLAS and
# the interpreter then fails with "ELF load command address/offset not page-aligned".
RUN pip install --prefix=/install/deps --only-binary=:all: -r requirements-runtime.txt \
    && find /install/deps -depth -type d \( -name '__pycache__' -o -name 'tests' \) -exec rm -rf {} + \
    && find /install/deps \( -name '*.pyc' -o -name '*.pyo' \) -delete


# ---------- Stage 2: runtime ----------
FROM python:3.11-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PATH="/deps/bin:$PATH" \
    PYTHONPATH="/deps/lib/python3.11/site-packages:/app"

# OpenMP runtime used by scikit-learn and the CPU XGBoost build
RUN apt-get update && apt-get install -y --no-install-recommends \
        libgomp1 \
    && rm -rf /var/lib/apt/lists/* \
    && rm -rf /usr/local/lib/python3.11/site-packages/pip* \
              /usr/local/lib/python3.11/site-packages/setuptools* \
              /usr/local/lib/python3.11/site-packages/wheel* \
              /usr/local/bin/pip*

RUN useradd --create-home --shell /bin/bash appuser

WORKDIR /app

COPY --from=builder /install/deps /deps

COPY --chown=appuser:appuser app ./app

# Writable data dirs. cleaned_dataset is already in the image; the others are
# empty placeholders for optional collection jobs.
RUN mkdir -p /app/app/data/raw_dataset \
             /app/app/data/cleaned_dataset \
             /app/app/data/processed_dataset \
             /app/app/data/fastf1_cache \
    && chown -R appuser:appuser /app

USER appuser

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=3)" || exit 1

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "2"]

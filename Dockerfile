# AI Sudoku Solver — serving image (no torch, no training deps).
# Multi-arch: builds natively on rpi5 (arm64) and x86_64.
FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /srv

COPY requirements.txt .
RUN pip install -r requirements.txt

COPY app/ app/
COPY static/ static/
COPY data/model.onnx data/model.onnx

RUN useradd --uid 10001 --no-create-home --shell /usr/sbin/nologin sudoku
USER sudoku

EXPOSE 8321
HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8321/api/health', timeout=4)"

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8321"]

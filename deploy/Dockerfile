FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    HOME=/tmp \
    TMPDIR=/tmp \
    XDG_CACHE_HOME=/tmp/.cache \
    TORCH_HOME=/tmp/torch \
    PYTHONPATH=/app/src

RUN groupadd --gid 1000 app \
    && useradd --uid 1000 --gid 1000 --no-create-home --shell /usr/sbin/nologin app \
    && pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch==2.9.1+cpu \
    && pip install --no-cache-dir "numpy>=1.26,<3"

WORKDIR /app

COPY --chown=1000:1000 src/tiny_llm /app/src/tiny_llm
COPY --chown=1000:1000 checkpoints/phase2/clean/best.pt /app/checkpoints/phase2/clean/best.pt
COPY --chown=1000:1000 data/phase2/tokenizer.json /app/data/phase2/tokenizer.json
COPY --chown=1000:1000 data/phase7/corpus /app/data/phase7/corpus

USER 1000:1000

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=3s --start-period=10s --retries=3 \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=2).read()"]

ENTRYPOINT ["python", "-m", "tiny_llm.server"]
CMD ["--host", "0.0.0.0", "--port", "8000", "--checkpoint", "/app/checkpoints/phase2/clean/best.pt", "--tokenizer", "/app/data/phase2/tokenizer.json"]

FROM python:3.12-slim-trixie

# Print logs immediately
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1

# OMP_THREAD_LIMIT: one thread per OCR job, since several run at once
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    FASTEMBED_CACHE_PATH=/opt/models \
    OMP_THREAD_LIMIT=1

WORKDIR /app

# Tesseract reads the text in scanned pages
RUN apt-get update \
    && apt-get install -y --no-install-recommends tesseract-ocr tesseract-ocr-eng \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt


# Download the embedding model now, so running the app needs no downloads
RUN python -c "from fastembed import TextEmbedding; TextEmbedding('nomic-ai/nomic-embed-text-v1.5-Q')" \
    && chmod -R a+rX /opt/models
ENV HF_HUB_OFFLINE=1

# Run as an unprivileged user instead of root
RUN useradd --system --uid 10001 --no-create-home app

# the app as the last step
COPY app.py rag.py ingest.py search.py ./
USER app


CMD ["python", "app.py"]
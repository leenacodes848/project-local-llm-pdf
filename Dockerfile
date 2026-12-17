FROM python:3.12-slim-trixie

# Print logs immediately
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1

WORKDIR /app

# Dependencies first
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Run as an unprivileged user instead of root
RUN useradd --system --uid 10001 --no-create-home app

# the app
COPY app.py .
USER app

CMD ["python", "app.py"]
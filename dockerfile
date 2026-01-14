# Dockerfile
FROM python:3.11-slim

# System deps (optional, but often useful)
RUN apt-get update && apt-get install -y build-essential && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Copy dependency files first to maximize cache
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy code & models
COPY src ./src
COPY models ./models

ENV PYTHONPATH=/app

EXPOSE 8000

CMD ["uvicorn", "src.serve_api:app", "--host", "0.0.0.0", "--port", "8000"]

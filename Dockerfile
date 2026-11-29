# Base Image
FROM python:3.11-slim

# Working Directory
WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y \
    build-essential \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Copy Requirements
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy Project Code
COPY . .

# Security: Run as non-root user
RUN useradd -m appuser && chown -R appuser /app
USER appuser

# Expose API Port
EXPOSE 8000

# Production Command: Use Gunicorn for process management
CMD ["gunicorn", "-w", "4", "-k", "uvicorn.workers.UvicornWorker", "api.main:app", "--bind", "0.0.0.0:8000"]

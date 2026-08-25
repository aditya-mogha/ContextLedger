# Stage 1: Builder
FROM python:3.11-slim AS builder

WORKDIR /build

COPY requirements.txt ./
RUN pip install --no-cache-dir --prefix=/install -r requirements.txt

# Stage 2: Runtime
FROM python:3.11-slim

# Create non-root user
RUN groupadd -r appuser && useradd -r -g appuser -d /app -s /sbin/nologin appuser

WORKDIR /app

# Copy installed packages from builder
COPY --from=builder /install /usr/local

# Copy application code
COPY rag_pipeline/ ./rag_pipeline/
COPY finetuned_model/ ./finetuned_model/
COPY agent/ ./agent/
COPY app/ ./app/

# Create data directory for logs.db
RUN mkdir -p /app/data && chown -R appuser:appuser /app

USER appuser

EXPOSE 8000

ENV LOG_DB_PATH=data/logs.db
ENV ADAPTER_PATH=

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]

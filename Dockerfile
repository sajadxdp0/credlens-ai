FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1

WORKDIR /app
COPY pyproject.toml README.md ./
COPY app ./app
COPY docs ./docs
COPY data ./data
COPY scripts ./scripts
RUN pip install --no-cache-dir .

# Train + evaluate inside the image so the deployed container is self-contained:
# synthetic data -> compare -> calibrate -> threshold -> test metrics -> model card
# -> GenAI golden-set evals (RAG + guardrails).
RUN python -m app.train && python -m app.report && python -m app.evals

# Run unprivileged. The app only reads files at runtime, so no write access
# to /app is needed beyond what already exists.
RUN useradd --create-home --uid 10001 appuser && chown -R appuser:appuser /app
USER appuser

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/api/health/ready')" || exit 1

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]

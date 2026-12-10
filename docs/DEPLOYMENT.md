# Deployment Guide

CredLens AI ships as one Docker image that **trains the model and runs the
GenAI evals during build**, so the running container is fully self-contained
(no artifact downloads, no API key required).

## Option A — Docker Compose (recommended)

```bash
docker compose up --build
# http://localhost:8000  ·  health: /api/health/ready
```

Optional LLM drafting (any OpenAI-compatible endpoint — OpenAI, Azure
OpenAI, Ollama, vLLM):

```bash
AI_PROVIDER=openai-compatible AI_API_KEY=... AI_MODEL=gpt-4o-mini \
  docker compose up --build
```

## Option B — Render (Blueprint included)

The repo root contains `render.yaml`. In the Render dashboard choose
**New → Blueprint**, point it at this repository, and apply. Settings:

- Runtime: Docker (`Dockerfile`), health check path `/api/health/ready`
- Environment: `AI_PROVIDER=local` (default), optionally `AI_API_KEY`, `AI_MODEL`
- The free tier may sleep; the first request after idle pays a cold start

## Option C — Any VM / container host

Requirements: Docker, 1 CPU / 512 MB RAM is enough for the demo
(training happens at build time, ~1 minute; runtime is light).

```bash
docker build -t credlens-ai .
docker run -d --restart unless-stopped -p 8000:8000 credlens-ai
curl http://localhost:8000/api/health/ready
```

## Configuration

| Variable | Default | Purpose |
|---|---|---|
| `AI_PROVIDER` | `local` | `local` deterministic drafter · `openai-compatible` · `fake` (tests) |
| `AI_BASE_URL` | `https://api.openai.com/v1` | Any chat-completions endpoint |
| `AI_API_KEY` | _(empty)_ | Only needed for external LLMs — set as a platform secret, never in git |
| `AI_MODEL` | `gpt-4o-mini` | Model name for the endpoint |
| `AI_INPUT_USD_PER_1M` / `AI_OUTPUT_USD_PER_1M` | `0.15` / `0.60` | Cost-estimate rates for traces |
| `MODEL_PATH` / `METRICS_PATH` | `models/model.joblib` / `artifacts/metrics.json` | Artifact locations |

## Production hardening (beyond this demo)

This is a synthetic-data portfolio system. Before any real use: put TLS and
authentication (SSO) in front, keep it on a private network, rotate API keys
via your secret manager, add rate limiting, persist audit traces to your
observability stack (the trace payloads map 1:1 to OpenTelemetry spans), and
complete legal review of adverse-action/fairness outputs. See
[SECURITY.md](../SECURITY.md).

## Rollback

Rebuild the previous image tag (`docker build -t credlens-ai:<prev> .` from
the old commit) — artifacts are generated deterministically from the seed,
so no data migration is involved.

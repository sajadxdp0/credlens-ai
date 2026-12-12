# Changelog

All notable changes to this project are documented here.
Format based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Changed

- Full codebase audit and optimisation pass:
  - Explainer/what-if scoring batched into single model calls
    (contributions ~136 ms → ~10 ms per call).
  - Drift scenarios and metrics parsed/cached at startup instead of being
    regenerated or re-read per request.
  - BM25 index precomputes term frequencies; eval harness reuses search
    results instead of searching twice.
  - Test suite shares one tiny training run across ML/API/GenAI tests
    (25 tests, ~3 s).
  - Agent now accumulates token/cost/latency accounting across repair
    attempts and validates malformed LLM types without raising.
- Paths in settings resolve against the project root (CWD-independent);
  CORS origins configurable via `CORS_ORIGINS`; request-id/timing logging
  middleware added.
- Docker: `.dockerignore` (excludes the host venv and generated artifacts
  from the build context) and a non-root runtime user.
- Packaging: wheel now includes `app/static/` (`MANIFEST.in` +
  `include-package-data`); CI installs with `uv sync --frozen`.
- README rewritten; age-band fairness labels corrected to 18–34.

## [1.0.0] - 2026-12-10

### Added

- **Credit Memo Agent** (`app/agent.py`): guarded LLM workflow —
  guardrails → ML scoring tool → hybrid RAG retrieval → structured JSON
  drafting → citation/decision verification → human-in-the-loop, with
  validate→repair→deterministic-fallback and per-run traces
  (step timings, synthesis route, token counts, estimated cost).
- **LLM provider abstraction** (`app/llm.py`): local deterministic drafter,
  OpenAI-compatible client (JSON mode, retry, usage accounting) and a
  deterministic fake client for tests.
- **Guardrails** (`app/guardrails.py`): PII redaction and prompt-injection
  screening with graceful LLM-path blocking.
- **Hybrid retrieval** (`app/rag.py`): TF-IDF cosine + hand-rolled BM25 fusion
  over section-chunked credit policy with citations.
- **GenAI evaluation harness** (`app/evals.py`, `data/policy_eval_v1.jsonl`):
  Recall@3/MRR/fact-coverage/citation-validity over 16 golden questions and
  guardrail precision/recall/F1 over 12 labelled prompts.
- **ML credit scoring** (`app/train.py`): synthetic 40k loan book with known
  ground-truth risk process; logistic regression / random forest /
  gradient boosting comparison, Platt calibration and cost-optimal threshold
  (test ROC-AUC 0.914, PR-AUC 0.698, ECE 0.011).
- Explainability (occlusion reason codes in log-odds), counterfactual
  what-ifs, batch scoring, fairness slices (disparate-impact screening) and
  PSI drift monitoring.
- FastAPI service + dependency-free dashboard (GenAI Studio, scorer,
  policy copilot, model evidence, governance), Docker image that trains
  and evaluates in-image, 21 hermetic tests, model card and GenAI eval report
  generated from runs.
- Professional repository structure: CI (lint/test/train/evals/docker),
  templates, deployment and demo documentation.

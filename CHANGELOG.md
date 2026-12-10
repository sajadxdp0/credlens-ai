# Changelog

All notable changes to this project are documented here.
Format based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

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

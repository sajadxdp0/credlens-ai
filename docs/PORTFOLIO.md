# Portfolio Kit — CredLens AI

Copy-paste assets for applications. Keep numbers in sync with
`artifacts/metrics.json` and `artifacts/genai_eval.json`
(regenerate with `make train && make evals`).

## GitHub repository description

Applied GenAI credit-risk platform: guarded LLM Credit Memo Agent over calibrated ML scoring + hybrid RAG, with golden-set evals, guardrails and drift/fairness monitoring.

## Suggested topics

`ai-engineering` `genai` `llm` `rag` `agents` `guardrails` `evals`
`machine-learning` `credit-risk` `fastapi` `explainability` `mlops`

## LinkedIn headline options

- AI Engineer | GenAI · RAG · LLM Evals & Guardrails | FastAPI · scikit-learn
- Applied AI Engineer | Building governed LLM workflows that ship in production

## LinkedIn "About" snippet

I build governed AI systems end-to-end: this project ships a Credit Memo
Agent (guardrails → ML/RAG tools → structured LLM drafting → citation
verification → human review) benchmarked with a golden-set eval harness,
on top of a calibrated credit-scoring model with drift and fairness
monitoring. Offline-first, Dockerised, 21 hermetic tests. Repo:
https://github.com/sajadxdp0/credlens-ai

## Résumé project block (AI/GenAI roles)

**CredLens AI — Applied GenAI Credit Memo Platform** (Python, FastAPI, scikit-learn)
github.com/sajadxdp0/credlens-ai

- Designed a guarded LLM agent workflow (PII/injection guardrails → ML + hybrid
  TF-IDF/BM25 RAG tools → strict-JSON drafting → citation/decision verification
  → human review) with validate→repair→deterministic-fallback; LLM least-privilege.
- Built a golden-set eval harness (16 RAG questions + 12 guardrail prompts):
  Recall@3/MRR/fact-coverage/citation-validity and guardrail F1, deterministic in CI.
- Calibrated credit model selected by validation PR-AUC (test ROC-AUC 0.914,
  PR-AUC 0.698, ECE 0.011); cost-optimal threshold; PSI drift + fairness slices.
- Provider-agnostic LLM layer (local / OpenAI-compatible / test fake) with
  per-trace token & cost accounting; Docker train-in-image; 21 tests.

See `docs/INTERVIEW_GUIDE.md` for the full pitch, demo order and Q&A.

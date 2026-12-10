# Documentation

| Document | Contents |
|---|---|
| [GENAI_ARCHITECTURE.md](GENAI_ARCHITECTURE.md) | Agent workflow, structured memo contract, provider routing, retrieval, guardrails, eval methodology, production roadmap |
| [INTERVIEW_GUIDE.md](INTERVIEW_GUIDE.md) | GenAI-first pitch, demo orders, résumé bullets (AI/GenAI + ML), hard-question answers, honest limitations |
| [DEPLOYMENT.md](DEPLOYMENT.md) | Docker Compose, Render blueprint, VM deployment, configuration, hardening, rollback |
| [DEMO_SCRIPT.md](DEMO_SCRIPT.md) | 60–90 second video walkthrough script |
| [PORTFOLIO.md](PORTFOLIO.md) | GitHub description/topics, LinkedIn snippets, résumé block |
| [credit_policy.md](credit_policy.md) | Demo lender's credit policy — the RAG corpus |
| [assets/architecture.svg](assets/architecture.svg) | System architecture diagram (also embedded in the README) |

Generated evidence (do not hand-edit; regenerate via `make train` / `make evals`):

| File | Source |
|---|---|
| [`../reports/MODEL_CARD.md`](../reports/MODEL_CARD.md) | `python -m app.report` from `artifacts/metrics.json` |
| [`../reports/GENAI_EVAL.md`](../reports/GENAI_EVAL.md) | `python -m app.evals` from `artifacts/genai_eval.json` |

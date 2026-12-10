# Contributing to CredLens AI

Thanks for your interest! Contributions — bug reports, eval cases, docs,
and code — are welcome.

## Development setup

```bash
git clone https://github.com/sajadxdp0/credlens-ai.git
cd credlens-ai
uv venv .venv && uv pip install -e ".[dev]"
# or: uv sync --extra dev
```

## Before opening a PR

```bash
make lint     # ruff check + format check
make test     # pytest -q (21 tests, hermetic — no network/API keys)
make train    # regenerate model + metrics (only if you touch ML code)
make evals    # regenerate GenAI eval report (only if you touch RAG/agent/guardrails)
```

Rules of the road:

- **Deterministic first.** New features must work offline with no API key
  (local fallbacks already exist — follow that pattern).
- **Tests for behaviour changes**, especially guardrails, agent workflows,
  retrieval and evaluation. Use `FakeLLMClient` — never call a real LLM in tests.
- **Numbers in docs come from runs.** If you change metrics, regenerate
  `reports/MODEL_CARD.md` / `reports/GENAI_EVAL.md` via the commands above
  instead of hand-editing figures.
- Keep the least-privilege agent design: the LLM must never gain
  approve/disburse/write tools.
- Match the existing style (`ruff format`, type hints, docstrings explaining *why*).

## Reporting bugs

Use the bug-report issue template with reproduction steps, expected vs actual
behaviour, and relevant logs. For security issues, see [SECURITY.md](SECURITY.md)
— please do not open a public issue.

By contributing, you agree your contributions are licensed under the MIT License.

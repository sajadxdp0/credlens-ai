# GenAI Architecture — Credit Memo Agent

## Why a workflow, not a free-form agent

Regulated decisions need predictable control flow. The agent is therefore a
**bounded, deterministic workflow with LLM drafting inside it** — the pattern
enterprise GenAI teams actually ship under governance:

```
officer question + structured applicant
        │
        ▼
1 GUARDRAILS ── PII redaction · prompt-injection screen
        │            └─ injection hit → LLM path blocked, local drafter used
        ▼
2 SCORE (tool) ── calibrated ML model → PD, decision, reason drivers, what-if
        ▼
3 RETRIEVE (tool) ── hybrid TF-IDF + BM25 over credit policy → cited passages
        ▼
4 DRAFT ── LLM (if allowed+configured) returns STRICT JSON memo
        │      └─ schema/citation/decision validation fails
        │           └─> 1 repair prompt ──> still bad ──> local deterministic drafter
        ▼
5 VERIFY ── citations ⊆ retrieved titles · recommendation == model decision ·
        │   percentages checked against score outputs
        ▼
6 FINALISE ── memo + trace (steps, latency, tokens, est. cost) → human officer
```

The LLM can **phrase** but never **decide**: it has no approve/disburse/write
tools, its recommendation must equal the ML tool's decision, and every
citation is machine-checked against the retrieved set. Least privilege beats
prompt pleas.

## Structured memo contract

```json
{
  "recommendation": "approve | review | decline",
  "summary": "string",
  "key_reasons": ["string", "..."],
  "policy_basis": ["string", "..."],
  "risks": ["string", "..."],
  "next_steps": ["string", "..."],
  "citations": ["exact retrieved section titles"]
}
```

Validated in `app/agent.py::validate_memo` (presence, types, enum,
decision-consistency, citation subset). One automated repair round with the
validation errors fed back; then deterministic local fallback. This
validate→repair→fallback ladder is the core reliability pattern.

## Providers & routing (`app/llm.py`)

| `AI_PROVIDER` | Behaviour |
|---|---|
| `local` (default) | Deterministic rule drafter synthesises the same schema from tool outputs. Offline, $0, reproducible — the demo always works. |
| `openai-compatible` | Any chat-completions endpoint (OpenAI, Azure, Ollama, vLLM) via `AI_BASE_URL`/`AI_MODEL`; JSON mode, temperature 0.1, 1 transport retry, usage-based token accounting. |
| `fake` | Deterministic test double with a call counter — lets tests *prove* guardrails block LLM calls. |

Cost accounting: tokens (provider usage or chars/4 estimate) × configured
`AI_INPUT_USD_PER_1M` / `AI_OUTPUT_USD_PER_1M`; every trace reports provider,
model, LLM latency, tokens and estimated USD. Production routing extension:
cheap model for extraction/classification, frontier model only for final
drafting — the provider abstraction makes that a config change, not a rewrite.

## Retrieval (`app/rag.py`)

Hybrid fusion over section-chunked policy markdown:
- **TF-IDF cosine** (1–2 grams, sublinear) — paraphrase-friendly ranking.
- **BM25** (hand-rolled, no dependency) — exact-term discipline for numerics
  ("43%", "0.25", "90 days") that embeddings often blur.
- Normalised blend 0.55/0.45, synonym expansion for lender jargon (DTI → debt-to-income…).
- Chunking by policy section = citations are human-meaningful section titles.

Why not embeddings/vector DB here? At 7 sections, TF-IDF+BM25 is exact,
instant and dependency-free. The production trigger to adopt embeddings +
a vector store (pgvector/Qdrant) is corpus growth into thousands of
documents / multi-lingual paraphrase load — the retriever interface
(`search(question, top_k) -> hits`) stays identical.

## Guardrails (`app/guardrails.py`)

- **PII redaction before prompts:** SSN, card, email, phone patterns replaced
  with placeholders; findings recorded in the trace. Structured applicant
  fields travel as tool JSON, never as free text.
- **Prompt-injection screen:** transparent regex families (ignore-instructions,
  override-policy, approve-regardless, reveal-prompt, role-hijack, jailbreak).
  Hits block the LLM path (local drafter still produces a useful memo) —
  graceful degradation, not a hard 500.
- Benchmarked in the eval suite (precision/recall/F1 over labelled prompts).

## Evaluation (`app/evals.py`, `data/policy_eval_v1.jsonl`)

Deterministic, no LLM judge — reproducible in CI:
- **Retrieval:** Recall@3 and MRR against expected sections (16 golden questions).
- **Groundedness proxy:** expected-fact substring coverage in the answer.
- **Citation validity:** cited titles ⊆ retrieved titles.
- **Guardrails:** precision/recall/F1 on benign vs injection prompts; PII check.
- **Agent behaviour:** unit tests for schema validation, repair loop, fallback,
  injection blocking (fake-LLM call counter), PII-safe prompts.

Honest limits: tiny policy corpus (perfect retrieval is achievable — treat
metrics as a regression suite), substring facts ≠ semantic judging. Production
adds LLM-as-judge with a rubric, human spot-checks, and online signals
(officer acceptance/edit distance, appeal outcomes).

## Observability

Every run returns a `trace_id` and per-step records: step name, status
(pass/warn/blocked/repaired/fallback), duration ms, summary — plus guardrail
findings, verification warnings, synthesis route and usage/cost. In
production these map 1:1 to OpenTelemetry spans; the state already carries
everything a trace backend needs.

## Production roadmap (what I'd do next, in order)

1. Embeddings + reranker when the corpus outgrows lexical search; pgvector.
2. LLM-as-judge eval with rubric + calibration set; shadow-mode comparisons.
3. Model routing by task/cost; streaming drafts; prompt registry with versions.
4. Human-feedback loop: officer edits/overrides logged as training/eval data.
5. Framework hardening (LangGraph-style state machines) only once the
   hand-rolled workflow's steps need branching beyond this pipeline.

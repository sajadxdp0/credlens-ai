#!/usr/bin/env bash
# One-shot demo against a running server: score, what-if, policy, drift.
set -euo pipefail
BASE="${BASE:-http://localhost:8000}"

echo "== health =="
curl -fsS "$BASE/api/health"; echo

echo "== score: financially stressed applicant =="
curl -fsS "$BASE/api/sample?profile=stressed" > /tmp/opencode/credlens_applicant.json
curl -fsS -X POST "$BASE/api/predict" -H 'Content-Type: application/json' \
  -d @/tmp/opencode/credlens_applicant.json | python3 -m json.tool

echo "== GenAI agent: draft a verified credit memo for the stressed applicant =="
python3 -c "import json; a=json.load(open('/tmp/opencode/credlens_applicant.json')); json.dump({'applicant':a,'officer_question':'Draft a credit memo: recommendation, principal reasons, policy basis and next steps.'}, open('/tmp/opencode/credlens_agent_req.json','w'))"
curl -fsS -X POST "$BASE/api/agent/run" -H 'Content-Type: application/json' \
  -d @/tmp/opencode/credlens_agent_req.json | python3 -c \
  "import sys,json; d=json.load(sys.stdin); print('recommendation:', d['recommendation'], '| synthesis:', d['synthesis']); print('citations:', d['memo']['citations']); print('steps:', ' -> '.join(s['step']+':'+s['status'] for s in d['steps'])); [print(' -', r) for r in d['memo']['key_reasons']]"

echo "== GenAI evals =="
curl -fsS "$BASE/api/genai/evals" | python3 -c \
  "import sys,json; d=json.load(sys.stdin); r,g=d['rag'],d['guardrails']; print(f\"Recall@3={r['retrieval_recall_at_3']} MRR={r['mrr']} facts={r['mean_fact_coverage']} citations={r['citation_validity_rate']} | guardrail F1={g['f1']}\")"

echo "== policy copilot =="
curl -fsS -X POST "$BASE/api/policy/ask" -H 'Content-Type: application/json' \
  -d '{"question":"What debt-to-income level needs an exception?"}' | python3 -m json.tool

echo "== drift: shifted economy =="
curl -fsS "$BASE/api/drift?scenario=shifted" | python3 -c \
  "import sys,json; d=json.load(sys.stdin); print(d['overall_status'], '| worst:', d['worst_feature'], d['worst_psi'])"

echo "OK — CredLens demo calls passed."

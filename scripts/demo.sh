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

echo "== policy copilot =="
curl -fsS -X POST "$BASE/api/policy/ask" -H 'Content-Type: application/json' \
  -d '{"question":"What debt-to-income level needs an exception?"}' | python3 -m json.tool

echo "== drift: shifted economy =="
curl -fsS "$BASE/api/drift?scenario=shifted" | python3 -c \
  "import sys,json; d=json.load(sys.stdin); print(d['overall_status'], '| worst:', d['worst_feature'], d['worst_psi'])"

echo "OK — CredLens demo calls passed."

# CredLens AI — Enterprise Credit-Risk Intelligence

> **One project that demonstrates the full AI/ML job: data → model → calibration →
> explainability → fairness & drift governance → LLM/RAG copilot → deployed API + dashboard.**

A loan officer scores an applicant and receives a **calibrated default probability**,
a demo risk-based APR, plain-language **reason codes**, and ranked **what-if paths** —
with the model evidence, drift monitoring and fairness audit a credit committee
(or an interviewer) can inspect in the same UI.

![stack](https://img.shields.io/badge/Python-3.12-3776AB) ![ml](https://img.shields.io/badge/scikit--learn-models-1d4ed8) ![api](https://img.shields.io/badge/FastAPI-009688) ![docker](https://img.shields.io/badge/Docker-ready-2496ED) ![tests](https://img.shields.io/badge/12%20tests-passing-brightgreen)

## Run it (90 seconds, no API key, no downloads)

```bash
cd credlens-ai
uv venv .venv && uv pip install -e ".[dev]"
python -m app.train      # ~6s: generates 40k-loan book, trains 3 models, calibrates, evaluates
python -m app.report     # regenerates reports/MODEL_CARD.md from the run
uvicorn app.main:app --port 8000
```

Open <http://localhost:8000>: load the **Borderline** preset → **Score applicant** →
**Find paths to approval** → ask the policy copilot *“What DTI needs an exception?”* →
flip drift to **Shifted economy** and watch PSI breach the retraining threshold.

Or fully containerised: `docker compose up --build` (training runs inside the image).

## Headline results (held-out test, touched once — from `artifacts/metrics.json`)

| | |
|---|---|
| Data | 40,000 synthetic applications · stratified 28k train / 6k val / 6k test · **14.7% default prevalence** |
| Selected model | **Logistic Regression** + Platt calibration (selected on validation PR-AUC) |
| **Test PR-AUC** | **0.698** (vs 0.147 prevalence baseline) |
| **Test ROC-AUC** | **0.914** |
| **Calibration** | **ECE 0.011**, Brier 0.073 (raw balanced model: ECE 0.176 → calibrated) |
| Threshold | 0.10, chosen on validation to minimise lending cost (missed default : declined-good = **8:1**) → recall 0.91 / precision 0.37 / F1 0.53 |
| Fairness (test) | Disparate-impact ratio **0.98** (region), **0.93** (age band) — no group below the 0.80 review flag |
| Drift demo | Stable scenario PSI < 0.10 all features; shifted economy breaches PSI 0.25 (credit score 0.76) |

Candidate comparison on validation — logistic regression, random forest and
histogram gradient boosting all land at PR-AUC ≈ 0.65–0.66 on this ground-truth
process; the near-tie is itself an interview talking point (see Model Card).

## What this demonstrates, skill by skill

| Hiring signal | Where to see it |
|---|---|
| **Problem framing & data realism** | `app/data_gen.py` — explicit ground-truth risk process with non-linearities (utilisation², credit/DTI cliffs), interactions, imbalance, injected missingness. Synthetic by design: reproducible, offline, no gated downloads. |
| **Leakage-free feature engineering** | `app/features.py` — one feature contract for train + serve; `age_years`/`region` are audit-only and excluded; loan-to-income derived identically everywhere. |
| **Honest evaluation** | `app/train.py` — stratified splits, test touched once, selection by validation PR-AUC (not accuracy/ROC under imbalance), Brier + ECE reported alongside ranking metrics. |
| **Calibration & business thresholds** | Platt scaling fitted on validation; threshold from an asymmetric lending cost matrix, not 0.50-by-default. |
| **Explainability & counterfactuals** | `app/explain.py` — occlusion attributions in log-odds (robust to probability saturation), adverse-action-style reason codes, ranked single + combined what-if scenarios. |
| **Fairness governance** | `app/fairness.py` — approval/default/error rates per age-band & region slice, disparate-impact screening. |
| **Drift monitoring (MLOps)** | `app/drift.py` — PSI per feature vs training reference with stable/shifted simulation in the UI. |
| **GenAI / RAG** | `app/rag.py` — local TF-IDF retrieval over the credit policy, cited answers, optional OpenAI-compatible LLM phrasing with safe fallback. Retrieval never sees applicant PII. |
| **Production engineering** | FastAPI service (`app/main.py`), versioned model bundle, batch scoring, Pydantic validation, health/readiness probes, Docker + healthcheck, 12 passing tests. |

## API

| Endpoint | Purpose |
|---|---|
| `GET /api/health` · `/api/health/ready` | Liveness/readiness (503 until a model is trained) |
| `POST /api/predict` | Calibrated PD + decision + suggested APR + reason codes |
| `POST /api/whatif` | Ranked sensitivity scenarios toward approval |
| `POST /api/batch` | Score ≤1,000 applicants; portfolio summary + expected defaults |
| `POST /api/policy/ask` | Cited RAG answers over `docs/credit_policy.md` |
| `GET /api/metrics` · `/api/fairness` · `/api/drift?scenario=` | Evidence, fairness slices, PSI monitoring |
| `GET /api/sample?profile=prime\|borderline\|stressed` | Demo applicants |
| `GET /api/model-card` | Generated model card (markdown) |

Interactive OpenAPI docs at `/docs`.

## Project layout

```
app/
  data_gen.py    synthetic loan book with known ground-truth risk process
  features.py    feature contract (audit-only attributes excluded by design)
  train.py       compare -> select -> calibrate -> threshold -> test -> fairness
  model_core.py  versioned bundle + calibrated serving
  explain.py     occlusion reason codes + counterfactual what-ifs
  fairness.py    group slices + disparate-impact screening
  drift.py       PSI population-stability monitoring
  rag.py         policy retrieval (local TF-IDF) + optional LLM synthesis
  report.py      MODEL_CARD.md generated from metrics.json (no hand-typed numbers)
  main.py        FastAPI service + dashboard
  static/        lender dashboard (no build step, no CDN dependencies)
docs/            credit_policy.md (RAG corpus) · INTERVIEW_GUIDE.md (pitch, résumé, Q&A)
tests/           ML unit tests + API end-to-end tests (hermetic tiny training runs)
reports/         MODEL_CARD.md (auto-generated)
scripts/demo.sh  curl walkthrough of predict / policy / drift
```

## Tests

```bash
uv pip install -e ".[dev]" && pytest -q     # 12 passed
```

Covers generator determinism and prevalence, the no-leakage feature contract,
PSI behaviour, a tiny end-to-end training run beating chance on an untouched
test split, calibration sanity, scoring order (prime < stressed), batch
summaries, what-if ranking, cited DTI policy answers, and stable-vs-shifted drift.

## Honest limitations

Synthetic data (methodology transfers, absolute numbers don't); occlusion
attributions are approximate under correlation; fairness slices are coarse and
need legal review in production; the 8:1 cost ratio is a demo assumption.
All of this is stated in `reports/MODEL_CARD.md` — interviewers respect a
candidate who names the weaknesses first. See `docs/INTERVIEW_GUIDE.md` for the
2-minute demo script, résumé bullets and the hard questions this project answers.

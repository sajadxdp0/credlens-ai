"""CredLens AI API.

Endpoints
---------
GET  /api/health            liveness + whether a trained model is loaded
GET  /api/metrics           held-out test metrics + candidate comparison
GET  /api/fairness          test-set fairness slices (from metrics.json)
GET  /api/drift             PSI monitoring (scenario=stable|shifted simulation)
GET  /api/sample?profile=   preset applicants for demos
POST /api/predict           calibrated PD + decision + pricing + reason codes
POST /api/whatif            ranked single-change scenarios toward approval
POST /api/batch             score up to 1,000 applicants, portfolio summary
POST /api/policy/ask        RAG copilot over the lender credit policy
POST /api/agent/run         guarded Credit Memo Agent (tools -> draft -> verify)
GET  /api/genai/evals       golden-set RAG + guardrail evaluation (live)
GET  /api/model-card        generated MODEL_CARD.md (markdown, text/plain)

Run: uvicorn app.main:app --port 8000   (train first: python -m app.train)
"""

from __future__ import annotations

import json
import logging
import time
import uuid
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles

from .agent import CreditMemoAgent
from .config import Settings, get_settings
from .data_gen import generate
from .drift import drift_report
from .evals import evaluate_guardrails, evaluate_retriever, load_cases
from .explain import contributions, suggest_paths_to_approval
from .features import add_features
from .guardrails import check_input
from .model_core import calibrated_probs, decision_for, load_bundle, suggested_apr
from .rag import PolicyRetriever
from .samples import SAMPLES
from .schemas import AgentRunRequest, Applicant, BatchRequest, PolicyQuestion

STATIC_DIR = Path(__file__).parent / "static"
DRIFT_FEATURES = [
    "annual_income",
    "credit_score",
    "debt_to_income",
    "credit_utilization",
    "loan_amount",
    "delinquencies_2y",
]


def _model_name(bundle: dict) -> str:
    """Best-effort display name that can never break the health endpoint."""
    model = bundle.get("model")
    steps = getattr(model, "named_steps", {}) or {}
    clf = steps.get("clf", model)
    return clf.__class__.__name__ if clf is not None else "unknown"


def create_app(
    settings: Settings | None = None,
    model_path: str | None = None,
    metrics_path: str | None = None,
    llm_client=None,
) -> FastAPI:
    settings = settings or get_settings()
    model_path = model_path or settings.model_path
    metrics_path = metrics_path or settings.metrics_path
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    log = logging.getLogger("credlens")

    bundle = None
    if Path(model_path).exists():
        try:
            bundle = load_bundle(model_path)
        except Exception as exc:  # never crash-loop a portfolio demo on a stale artifact
            log.warning("Model bundle failed to load (%s). Run: python -m app.train", exc)
            bundle = None

    # Metrics are written once per training run — parse them once at startup
    # instead of re-reading the file on every /api/metrics request.
    metrics_cache: dict | None = None
    _metrics_file = Path(metrics_path)
    if _metrics_file.exists():
        try:
            metrics_cache = json.loads(_metrics_file.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            log.warning("Metrics file unreadable (%s); /api/metrics will 503 until retrained.", exc)

    def load_metrics() -> dict:
        if metrics_cache is None:
            raise HTTPException(503, "No trained model found. Run: python -m app.train")
        return metrics_cache

    retriever = None
    if Path(settings.policy_path).exists():
        try:
            retriever = PolicyRetriever(settings.policy_path)
        except Exception as exc:
            log.warning("Policy retriever unavailable: %s", exc)

    agent = None
    if bundle is not None and retriever is not None:
        agent = CreditMemoAgent(bundle, retriever, settings=settings, llm_client=llm_client)

    app = FastAPI(title=settings.app_name, version="1.0.0")
    app.state.settings = settings
    app.state.bundle = bundle
    app.state.agent = agent
    app.add_middleware(
        CORSMiddleware,
        allow_origins=list(settings.cors_origins),
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.middleware("http")
    async def request_context(request, call_next):
        """Request-id + timing on every response; one structured log line per request."""
        request_id = request.headers.get("x-request-id") or uuid.uuid4().hex[:12]
        start = time.perf_counter()
        response = await call_next(request)
        elapsed_ms = round((time.perf_counter() - start) * 1000, 1)
        response.headers["X-Request-ID"] = request_id
        response.headers["X-Response-Time-Ms"] = str(int(elapsed_ms))
        log.info(
            "%s %s -> %s %.1fms (req %s)",
            request.method,
            request.url.path,
            response.status_code,
            elapsed_ms,
            request_id,
        )
        return response

    def require_model() -> dict:
        if bundle is None:
            raise HTTPException(503, "Model not loaded. Train first: python -m app.train")
        return bundle

    def score_frame(frame: pd.DataFrame) -> np.ndarray:
        return calibrated_probs(require_model(), add_features(frame))

    # ---------------- health / meta ----------------
    @app.get("/api/health")
    def health():
        return {
            "status": "ok" if bundle else "degraded_no_model",
            "app": settings.app_name,
            "lender": settings.lender_name,
            "model_loaded": bundle is not None,
            "chosen_model": _model_name(bundle) if bundle else None,
            "threshold": bundle["threshold"] if bundle else None,
            "llm_synthesis": "enabled" if settings.llm_enabled else "local_extractives_only",
            "genai_provider": settings.ai_provider,
            "genai_model": settings.ai_model if settings.ai_provider == "openai-compatible" else None,
            "agent_available": agent is not None,
        }

    @app.get("/api/health/ready")
    def ready():
        if bundle is None:
            raise HTTPException(503, "model not loaded")
        return {"ready": True, "model_loaded": True}

    @app.get("/api/metrics")
    def metrics():
        return load_metrics()

    @app.get("/api/fairness")
    def fairness():
        return load_metrics().get("fairness", {})

    @app.get("/api/model-card", response_class=PlainTextResponse)
    def model_card():
        card = Path(settings.model_card_path)
        if card.exists():
            return card.read_text(encoding="utf-8")
        raise HTTPException(404, "Model card not generated yet. Run: python -m app.report")

    # ---------------- scoring ----------------
    @app.get("/api/sample")
    def sample(profile: str = Query("borderline", pattern="^(prime|borderline|stressed)$")):
        return SAMPLES[profile]

    @app.post("/api/predict")
    def predict(applicant: Applicant):
        data = applicant.model_dump()
        probability, drivers = contributions(require_model(), data)
        threshold = float(bundle["threshold"])
        top = [d for d in drivers if d["log_odds_contribution"] > 0.15][:4]
        return {
            "default_probability": round(probability, 4),
            "decision": decision_for(probability, threshold),
            "threshold": threshold,
            "suggested_apr_percent": suggested_apr(probability),
            "top_risk_drivers": top,
            "protective_factors": [d for d in drivers if d["log_odds_contribution"] < -0.15][:3],
            "explanation": (
                f"Estimated 12-month default probability is {probability:.0%}. "
                + (
                    "Main drivers: " + "; ".join(d["reason"] for d in top) + "."
                    if top
                    else "No single feature is materially elevating risk versus a typical applicant."
                )
            ),
            "disclaimer": "Demo decision support on synthetic data — not a lending decision "
            "or financial advice.",
        }

    @app.post("/api/whatif")
    def whatif(applicant: Applicant):
        data = applicant.model_dump()
        current = float(score_frame(pd.DataFrame([data]))[0])
        return {
            "current_probability": round(current, 4),
            "threshold": float(bundle["threshold"]),
            "scenarios": suggest_paths_to_approval(bundle, data),
            "note": "Hypothetical sensitivity scenarios for the officer conversation — "
            "never instructions to misrepresent information.",
        }

    @app.post("/api/batch")
    def batch(body: BatchRequest):
        frame = pd.DataFrame([a.model_dump() for a in body.applicants])
        probs = score_frame(frame)
        threshold = float(bundle["threshold"])
        decisions = [decision_for(float(p), threshold) for p in probs]
        return {
            "n": int(len(probs)),
            "mean_default_probability": round(float(np.mean(probs)), 4),
            "expected_defaults": round(float(np.sum(probs)), 1),
            "decision_counts": {d: decisions.count(d) for d in ("approve", "review", "decline")},
            "probabilities": [round(float(p), 4) for p in probs],
        }

    # ---------------- monitoring simulation ----------------
    # The simulated populations are fixed-seed, so each scenario's PSI report
    # is computed once and served from cache (previously regenerated 12k
    # rows per request).
    @lru_cache(maxsize=2)
    def _drift_scenario(scenario: str) -> dict:
        reference = generate(n=6_000, seed=42, inject_missing=False)
        current = generate(n=6_000, seed=999, inject_missing=False)
        if scenario == "shifted":
            # Simulated regime shift: weaker incomes/scores, higher utilisation.
            current = current.copy()
            current["annual_income"] = (current["annual_income"] * 0.88).round()
            current["credit_score"] = (current["credit_score"] - 28).clip(300, 850)
            current["credit_utilization"] = (current["credit_utilization"] + 0.09).clip(upper=0.98)
            current["inquiries_6m"] = current["inquiries_6m"] + 1
        return drift_report(add_features(reference), add_features(current), DRIFT_FEATURES)

    @app.get("/api/drift")
    def drift(scenario: str = Query("stable", pattern="^(stable|shifted)$")):
        require_model()
        return {**_drift_scenario(scenario), "scenario": scenario}

    # ---------------- policy copilot + GenAI agent ----------------
    @app.post("/api/policy/ask")
    def policy_ask(body: PolicyQuestion):
        if retriever is None:
            raise HTTPException(503, "Credit policy document not found (docs/credit_policy.md).")
        guard = check_input(body.question)
        result = retriever.answer(guard["redacted_text"], settings)
        if guard["injection_flags"]:
            result = {
                **result,
                "answer": (
                    "Guardrail: this request contains an instruction to bypass policy, "
                    "so no LLM synthesis was used. Policy passages are still shown for reference."
                ),
                "synthesis": "extractive_guardrail_blocked",
            }
        # Echo only the redacted question — never bounce raw user text (which
        # may contain PII) back in the response.
        return {"question": guard["redacted_text"], "guardrails": guard, **result}

    @app.post("/api/agent/run")
    def agent_run(body: AgentRunRequest):
        if agent is None:
            raise HTTPException(
                503,
                "Agent unavailable: train the model (python -m app.train) and ensure "
                "docs/credit_policy.md exists.",
            )
        try:
            return agent.run(body.applicant.model_dump(), body.officer_question)
        except Exception:
            log.exception("Agent run failed unexpectedly")
            raise HTTPException(500, "Agent run failed unexpectedly; see server logs.") from None

    @app.get("/api/genai/evals")
    def genai_evals():
        if retriever is None:
            raise HTTPException(503, "Credit policy document not found (docs/credit_policy.md).")
        cases_path = Path(settings.genai_eval_path)
        if not cases_path.exists():
            raise HTTPException(404, f"Golden set not found at {cases_path}.")
        return {
            "rag": evaluate_retriever(retriever, load_cases(cases_path)),
            "guardrails": evaluate_guardrails(),
        }

    @app.get("/api/genai/report", response_class=PlainTextResponse)
    def genai_report():
        report = Path(settings.genai_report_path)
        if report.exists():
            return report.read_text(encoding="utf-8")
        raise HTTPException(404, "GenAI eval report not generated yet. Run: python -m app.evals")

    # ---------------- dashboard ----------------
    if STATIC_DIR.exists():
        app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    @app.get("/", include_in_schema=False)
    def index():
        page = STATIC_DIR / "index.html"
        return FileResponse(page) if page.exists() else {"app": settings.app_name, "docs": "/docs"}

    return app


app = create_app()

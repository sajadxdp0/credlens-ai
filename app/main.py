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
GET  /api/model-card        generated MODEL_CARD.md (markdown, text/plain)

Run: uvicorn app.main:app --port 8000   (train first: python -m app.train)
"""
from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles

from .config import Settings, get_settings
from .data_gen import generate
from .drift import drift_report
from .explain import contributions, suggest_paths_to_approval
from .features import NUMERIC_FEATURES, add_features
from .model_core import calibrated_probs, load_bundle
from .rag import PolicyRetriever
from .samples import SAMPLES
from .schemas import Applicant, BatchRequest, PolicyQuestion

STATIC_DIR = Path(__file__).parent / "static"
DRIFT_FEATURES = ["annual_income", "credit_score", "debt_to_income",
                 "credit_utilization", "loan_amount", "delinquencies_2y"]


def _decision(probability: float, threshold: float) -> str:
    if probability < threshold:
        return "approve"
    if probability < threshold + 0.15:
        return "review"
    return "decline"


def _suggested_apr(probability: float) -> float:
    """Demo risk-based pricing: 6% base + ~28pp per unit of PD, capped."""
    return round(min(6.0 + probability * 28.0, 29.0), 2)


def create_app(settings: Settings | None = None, model_path: str | None = None,
               metrics_path: str | None = None) -> FastAPI:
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

    def load_metrics() -> dict:
        p = Path(metrics_path)
        if not p.exists():
            raise HTTPException(503, "No trained model found. Run: python -m app.train")
        return json.loads(p.read_text(encoding="utf-8"))

    retriever = None
    if Path(settings.policy_path).exists():
        try:
            retriever = PolicyRetriever(settings.policy_path)
        except Exception as exc:
            log.warning("Policy retriever unavailable: %s", exc)

    app = FastAPI(title=settings.app_name, version="1.0.0")
    app.state.settings = settings
    app.state.bundle = bundle
    app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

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
            "chosen_model": bundle["model"].named_steps["clf"].__class__.__name__ if bundle else None,
            "threshold": bundle["threshold"] if bundle else None,
            "llm_synthesis": "enabled" if settings.llm_enabled else "local_extractives_only",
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
        card = Path("reports/MODEL_CARD.md")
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
            "decision": _decision(probability, threshold),
            "threshold": threshold,
            "suggested_apr_percent": _suggested_apr(probability),
            "top_risk_drivers": top,
            "protective_factors": [d for d in drivers if d["log_odds_contribution"] < -0.15][:3],
            "explanation": (
                f"Estimated 12-month default probability is {probability:.0%}. "
                + ("Main drivers: " + "; ".join(d["reason"] for d in top) + "." if top
                   else "No single feature is materially elevating risk versus a typical applicant.")
            ),
            "disclaimer": "Demo decision support on synthetic data — not a lending decision or financial advice.",
        }

    @app.post("/api/whatif")
    def whatif(applicant: Applicant):
        data = applicant.model_dump()
        current = float(score_frame(pd.DataFrame([data]))[0])
        return {
            "current_probability": round(current, 4),
            "threshold": float(bundle["threshold"]),
            "scenarios": suggest_paths_to_approval(bundle, data),
            "note": "Hypothetical sensitivity scenarios for the officer conversation — never instructions to misrepresent information.",
        }

    @app.post("/api/batch")
    def batch(body: BatchRequest):
        frame = pd.DataFrame([a.model_dump() for a in body.applicants])
        probs = score_frame(frame)
        threshold = float(bundle["threshold"])
        decisions = [_decision(float(p), threshold) for p in probs]
        return {
            "n": int(len(probs)),
            "mean_default_probability": round(float(np.mean(probs)), 4),
            "expected_defaults": round(float(np.sum(probs)), 1),
            "decision_counts": {d: decisions.count(d) for d in ("approve", "review", "decline")},
            "probabilities": [round(float(p), 4) for p in probs],
        }

    # ---------------- monitoring simulation ----------------
    @app.get("/api/drift")
    def drift(scenario: str = Query("stable", pattern="^(stable|shifted)$")):
        require_model()
        reference = generate(n=6_000, seed=42, inject_missing=False)
        current = generate(n=6_000, seed=999, inject_missing=False)
        if scenario == "shifted":
            # Simulated regime shift: weaker incomes/scores, higher utilisation.
            current = current.copy()
            current["annual_income"] = (current["annual_income"] * 0.88).round()
            current["credit_score"] = (current["credit_score"] - 28).clip(300, 850)
            current["credit_utilization"] = (current["credit_utilization"] + 0.09).clip(upper=0.98)
            current["inquiries_6m"] = current["inquiries_6m"] + 1
        report = drift_report(add_features(reference), add_features(current), DRIFT_FEATURES)
        report["scenario"] = scenario
        return report

    # ---------------- policy copilot ----------------
    @app.post("/api/policy/ask")
    def policy_ask(body: PolicyQuestion):
        if retriever is None:
            raise HTTPException(503, "Credit policy document not found (docs/credit_policy.md).")
        return {"question": body.question, **retriever.answer(body.question, settings)}

    # ---------------- dashboard ----------------
    if STATIC_DIR.exists():
        app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    @app.get("/", include_in_schema=False)
    def index():
        page = STATIC_DIR / "index.html"
        return FileResponse(page) if page.exists() else {"app": settings.app_name, "docs": "/docs"}

    return app


app = create_app()

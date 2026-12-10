"""API tests against a tiny trained bundle (hermetic, tmp artifacts)."""

import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app
from app.samples import SAMPLES
from app.train import train_and_save


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    out = tmp_path_factory.mktemp("api")
    train_and_save(
        n=6_000,
        seed=11,
        small=True,
        data_path=None,
        model_path=str(out / "model.joblib"),
        metrics_path=str(out / "metrics.json"),
    )
    settings = Settings(policy_path="docs/credit_policy.md")
    app = create_app(
        settings=settings, model_path=str(out / "model.joblib"), metrics_path=str(out / "metrics.json")
    )
    return TestClient(app)


def test_health_and_metrics(client):
    h = client.get("/api/health").json()
    assert h["status"] == "ok" and h["model_loaded"] is True
    m = client.get("/api/metrics").json()
    assert m["test"]["pr_auc"] > 0.2 and "fairness" in m
    assert client.get("/api/health/ready").status_code == 200


def test_prime_scores_safer_than_stressed(client):
    prime = client.post("/api/predict", json=SAMPLES["prime"]).json()
    stressed = client.post("/api/predict", json=SAMPLES["stressed"]).json()
    assert 0 <= prime["default_probability"] < stressed["default_probability"] <= 1
    assert prime["decision"] == "approve"
    assert stressed["decision"] in ("review", "decline")
    assert stressed["top_risk_drivers"], "stressed applicant should surface adverse drivers"
    assert all(
        f in SAMPLES["stressed"]
        for f in [d["feature"] for d in stressed["top_risk_drivers"] if d["feature"] != "loan_to_income"]
    )


def test_validation_bounds(client):
    bad = {**SAMPLES["prime"], "credit_score": 9999}
    assert client.post("/api/predict", json=bad).status_code == 422


def test_batch_portfolio_summary(client):
    r = client.post("/api/batch", json={"applicants": [SAMPLES["prime"], SAMPLES["stressed"]]})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["n"] == 2 and len(body["probabilities"]) == 2
    assert 0 < body["expected_defaults"] < 2
    assert sum(body["decision_counts"].values()) == 2


def test_whatif_scenarios_are_ranked_and_valid(client):
    r = client.post("/api/whatif", json=SAMPLES["borderline"]).json()
    assert r["scenarios"], "expected at least one scenario"
    probs = [s["new_default_probability"] for s in r["scenarios"]]
    assert probs == sorted(probs)
    assert all(0 <= p <= 1 for p in probs)


def test_policy_copilot_cites_dti_section(client):
    r = client.post(
        "/api/policy/ask",
        json={"question": "What is the debt-to-income ceiling and when is an exception needed?"},
    )
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["sources"], "expected cited passages"
    assert any(
        "debt-to-income" in (s["title"] + s["passage"]).lower()
        or "dti" in (s["title"] + s["passage"]).lower()
        for s in body["sources"]
    )
    assert "43%" in body["answer"] or "0.43" in body["answer"] or "exception" in body["answer"].lower()


def test_drift_stable_scenario_is_calm(client):
    stable = client.get("/api/drift?scenario=stable").json()
    assert stable["overall_status"] == "stable"
    shifted = client.get("/api/drift?scenario=shifted").json()
    assert shifted["worst_psi"] > stable["worst_psi"]

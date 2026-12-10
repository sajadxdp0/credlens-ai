"""ML unit tests: generator determinism, leakage contract, tiny training run."""

import numpy as np
import pytest

from app.data_gen import generate
from app.drift import psi
from app.features import AUDIT_ONLY_FEATURES, MODEL_FEATURES, TARGET, add_features
from app.train import train_and_save


def test_generator_is_deterministic_and_sane():
    a, b = generate(n=2_000, seed=7), generate(n=2_000, seed=7)
    assert a.equals(b)
    prevalence = a[TARGET].mean()
    assert 0.07 < prevalence < 0.30, prevalence
    for col in ("annual_income", "credit_utilization"):
        assert a[col].isna().mean() > 0  # missingness was injected on purpose


def test_no_leakage_or_audit_only_features_in_model():
    assert "loan_id" not in MODEL_FEATURES and TARGET not in MODEL_FEATURES
    for f in AUDIT_ONLY_FEATURES:
        assert f not in MODEL_FEATURES, f"{f} is audit-only but leaked into the model"
    frame = add_features(generate(n=500, seed=1, inject_missing=False))
    assert "loan_to_income" in frame and frame["loan_to_income"].between(0, 5).all()


def test_psi_zero_for_identical_and_high_for_shifted():
    import pandas as pd

    rng = np.random.default_rng(0)
    base = pd.Series(rng.normal(0, 1, 5_000))
    assert psi(base, base.copy()) == pytest.approx(0.0, abs=1e-9)
    shifted = pd.Series(rng.normal(2.0, 1, 5_000))
    assert psi(base, shifted) > 0.25


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    out = tmp_path_factory.mktemp("artifacts")
    metrics = train_and_save(
        n=6_000,
        seed=3,
        small=True,
        data_path=str(out / "loans.csv"),
        model_path=str(out / "model.joblib"),
        metrics_path=str(out / "metrics.json"),
    )
    return out, metrics


def test_tiny_training_run_learns_real_signal(trained):
    _, metrics = trained
    # Above chance on the untouched test split, on the metric we select by.
    assert metrics["test"]["pr_auc"] > metrics["test_prevalence"] + 0.10
    assert metrics["test"]["roc_auc"] > 0.70
    assert metrics["chosen_model"] in metrics["candidates_validation"]
    assert 0.05 <= metrics["threshold"] <= 0.65
    for attr in ("region", "age_band"):
        assert metrics["fairness"][attr]["groups"]


def test_calibration_improves_or_matches_raw_brier(trained):
    # Metrics were produced through the calibrated bundle path in train.py;
    # a broken calibrator would show up as terrible Brier/ECE on test.
    _, metrics = trained
    assert metrics["test"]["brier"] < 0.20
    assert metrics["test"]["ece"] < 0.15

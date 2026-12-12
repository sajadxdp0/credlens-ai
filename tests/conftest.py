"""Shared test fixtures.

Previously each test module trained its own tiny model (4 training runs per
suite). One session-scoped tiny training run now produces artifacts that the
ML, API and GenAI tests all share — same coverage, a fraction of the time.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from app.train import train_and_save


@pytest.fixture(scope="session")
def trained_artifacts(tmp_path_factory) -> dict:
    out = tmp_path_factory.mktemp("artifacts")
    model_path = str(out / "model.joblib")
    metrics_path = str(out / "metrics.json")
    metrics = train_and_save(
        n=6_000,
        seed=42,
        small=True,
        data_path=None,
        model_path=model_path,
        metrics_path=metrics_path,
    )
    return {
        "dir": Path(out),
        "model_path": model_path,
        "metrics_path": metrics_path,
        "metrics": metrics,
    }

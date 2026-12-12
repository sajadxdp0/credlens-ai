"""Bundle loading + calibrated probability serving.

Artifact layout (single joblib dict, versioned):
    {"model": fitted sklearn pipeline,
     "calibrator": fitted LogisticRegression on logit(p) | None,
     "threshold": validation-cost-optimal decision threshold,
     "meta": {medians, modes, reference quantiles, features, version}}

Keeping calibration *inside* the bundle means every consumer (API,
explainer, batch scorer) gets the same calibrated probability.
"""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from .features import MODEL_FEATURES, add_features

BUNDLE_VERSION = "1.0.0"


def logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def fit_calibrator(probs: np.ndarray, y) -> LogisticRegression:
    """Platt scaling: a 1-D logistic regression on logit(model probability)."""
    cal = LogisticRegression(C=1e6, solver="lbfgs", max_iter=1000)
    cal.fit(logit(probs).reshape(-1, 1), np.asarray(y))
    return cal


def calibrated_probs(bundle: dict, df: pd.DataFrame) -> np.ndarray:
    frame = add_features(df)[MODEL_FEATURES]
    raw = bundle["model"].predict_proba(frame)[:, 1]
    cal = bundle.get("calibrator")
    if cal is None:
        return raw
    return cal.predict_proba(logit(raw).reshape(-1, 1))[:, 1]


def decision_for(probability: float, threshold: float) -> str:
    """Single decision-band definition shared by the API and the agent:
    approve below the cost-optimal threshold, human review within +0.15, else decline."""
    if probability < threshold:
        return "approve"
    if probability < threshold + 0.15:
        return "review"
    return "decline"


def suggested_apr(probability: float) -> float:
    """Demo risk-based pricing: 6% base + ~28pp per unit of PD, capped at 29%."""
    return round(min(6.0 + probability * 28.0, 29.0), 2)


def load_bundle(path: str | Path) -> dict:
    # NOTE: joblib artifacts are pickle — only ever load bundles you trained
    # yourself (or otherwise trust completely). Never load untrusted artifacts.
    bundle = joblib.load(path)
    if bundle.get("version") != BUNDLE_VERSION:
        raise ValueError(
            f"Model bundle version mismatch: {bundle.get('version')} != {BUNDLE_VERSION}. Retrain."
        )
    return bundle

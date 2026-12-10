"""Population Stability Index (PSI) — the lending industry's drift staple.

PSI compares the reference (training) distribution of a feature with a
current monitoring batch using decile bins learned from the reference:

    PSI < 0.10  no significant shift      0.10–0.25  moderate shift
    PSI > 0.25  significant shift — investigate / retrain review
"""

from __future__ import annotations

import numpy as np
import pandas as pd

EPS = 1e-4


def psi(reference: pd.Series, current: pd.Series, bins: int = 10) -> float:
    ref = pd.to_numeric(reference, errors="coerce").dropna().to_numpy(dtype=float)
    cur = pd.to_numeric(current, errors="coerce").dropna().to_numpy(dtype=float)
    if len(ref) == 0 or len(cur) == 0:
        return 0.0
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:
        return 0.0
    edges[0], edges[-1] = -np.inf, np.inf
    ref_counts, _ = np.histogram(ref, bins=edges)
    cur_counts, _ = np.histogram(cur, bins=edges)
    ref_pct = np.clip(ref_counts / ref_counts.sum(), EPS, None)
    cur_pct = np.clip(cur_counts / cur_counts.sum(), EPS, None)
    return float(np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct)))


def psi_band(value: float) -> str:
    if value >= 0.25:
        return "significant_shift"
    if value >= 0.10:
        return "moderate_shift"
    return "stable"


def drift_report(reference_df: pd.DataFrame, current_df: pd.DataFrame, features: list[str]) -> dict:
    per_feature = {}
    worst_feature, worst_value = None, -1.0
    for feat in features:
        value = psi(reference_df[feat], current_df[feat])
        per_feature[feat] = {"psi": round(value, 4), "band": psi_band(value)}
        if value > worst_value:
            worst_feature, worst_value = feat, value
    return {
        "per_feature": per_feature,
        "worst_feature": worst_feature,
        "worst_psi": round(worst_value, 4),
        "overall_status": psi_band(worst_value),
        "reference_n": int(len(reference_df)),
        "current_n": int(len(current_df)),
        "note": "PSI >= 0.25 on any core feature triggers a retraining review (demo policy).",
    }

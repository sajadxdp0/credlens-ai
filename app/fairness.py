"""Group fairness slices for audit-only attributes (age band, region).

These attributes are EXCLUDED from the model (features.py) but routinely
audited: approval rate, realised default rate, and error rates per group.
``disparate_impact_ratio`` is the min/max approval-rate ratio; the 0.80
"four-fifths" line is a screening heuristic that triggers human legal /
compliance review — it is not a legal determination.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def age_band(age: pd.Series) -> pd.Series:
    return pd.cut(age, bins=[0, 34, 49, 200], labels=["21-34", "35-49", "50+"]).astype(str)


def slice_metrics(df: pd.DataFrame, probs: np.ndarray, y: np.ndarray, threshold: float) -> dict:
    approved = probs < threshold
    frame = df.assign(_approved=approved, _p=probs, _y=y)
    out: dict[str, dict] = {}
    for col in ("region", "age_band"):
        groups = age_band(frame["age_years"]) if col == "age_band" else frame[col].astype(str)
        rows = {}
        for name, idx in groups.groupby(groups).groups.items():
            sub = frame.loc[idx]
            defaulters = sub[sub["_y"] == 1]
            non_default = sub[sub["_y"] == 0]
            rows[str(name)] = {
                "n": int(len(sub)),
                "approval_rate": round(float(sub["_approved"].mean()), 4) if len(sub) else 0.0,
                "actual_default_rate": round(float(sub["_y"].mean()), 4) if len(sub) else 0.0,
                # approving an applicant who actually defaults (missed default)
                "false_negative_rate": round(float(defaulters["_approved"].mean()), 4)
                if len(defaulters)
                else 0.0,
                # predicted default (rejected) although applicant repaid
                "false_positive_rate": round(float(1 - non_default["_approved"].mean()), 4)
                if len(non_default)
                else 0.0,
            }
        rates = [r["approval_rate"] for r in rows.values()]
        ratio = (min(rates) / max(rates)) if rates and max(rates) > 0 else 1.0
        out[col] = {
            "groups": rows,
            "disparate_impact_ratio": round(float(ratio), 4),
            "review_flag": bool(ratio < 0.80),
        }
    return out

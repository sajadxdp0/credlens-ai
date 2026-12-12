"""Feature contract — the single source of truth shared by training and serving.

Fairness-by-design choices (see reports/MODEL_CARD.md):
- ``age`` and ``region`` are AUDIT-ONLY: generated and used for fairness
  slices, but deliberately excluded from MODEL_FEATURES.
- ``loan_id`` and any post-decision fields are never generated as features,
  so target leakage is impossible by construction.
- ``loan_to_income`` is a pure function of application-time fields, computed
  here for BOTH the training frame and every API request, so train/serve
  skew cannot occur.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

# Audit-only attributes: collected for fairness slices, never model inputs.
AUDIT_ONLY_FEATURES = ["age_years", "region"]

RAW_NUMERIC_FEATURES = [
    "age_years",
    "annual_income",
    "employment_years",
    "credit_score",
    "debt_to_income",
    "loan_amount",
    "loan_term_months",
    "open_accounts",
    "delinquencies_2y",
    "credit_utilization",
    "inquiries_6m",
]
RAW_CATEGORICAL_FEATURES = ["housing_status", "loan_purpose", "region", "verification_channel"]

MODEL_NUMERIC = [f for f in RAW_NUMERIC_FEATURES if f not in AUDIT_ONLY_FEATURES] + ["loan_to_income"]
MODEL_CATEGORICAL = [f for f in RAW_CATEGORICAL_FEATURES if f not in AUDIT_ONLY_FEATURES]

MODEL_FEATURES = MODEL_NUMERIC + MODEL_CATEGORICAL
# Backwards-compatible aliases for the raw applicant schema.
NUMERIC_FEATURES = RAW_NUMERIC_FEATURES
CATEGORICAL_FEATURES = RAW_CATEGORICAL_FEATURES
TARGET = "defaulted"


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    income = pd.to_numeric(out["annual_income"], errors="coerce").replace(0, np.nan)
    out["loan_to_income"] = pd.to_numeric(out["loan_amount"], errors="coerce") / income
    out["loan_to_income"] = out["loan_to_income"].clip(0, 5)
    return out

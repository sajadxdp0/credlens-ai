"""Deterministic synthetic loan-book generator with a *known* risk process.

Why synthetic? A portfolio project must run offline, be reproducible, and
not depend on gated downloads (e.g. Kaggle auth). We therefore simulate a
loan book from an explicit ground-truth logit that includes the pathologies
interviewers ask about:

- non-linearities: utilisation squared, credit-score cliff below 580,
  high-DTI cliff above 0.43, loan-to-income interaction;
- class imbalance (~1 in 7 defaults);
- small amounts of missing data (income / utilisation / employment),
  injected AFTER sampling so the preprocessing pipeline must handle it;
- ``age_years`` and ``region`` exist only for fairness auditing and are
  excluded from the model by design (see features.py).

The generator is the *simulation*, not the model: the ML models still have
to learn this structure from finite, noisy, imbalanced samples.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

HOUSING = ["own", "mortgage", "rent"]
PURPOSES = ["debt_consolidation", "home_improvement", "auto", "education", "business", "personal"]
REGIONS = ["Northeast", "Midwest", "South", "West"]
CHANNELS = ["online", "branch", "broker"]


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-z))


def true_default_probability(df: pd.DataFrame) -> np.ndarray:
    """Ground-truth risk used ONLY to sample labels in this simulator."""
    z = (
        -4.65  # calibrated so E[default] ~= 15% on the seed-42 population
        - 0.011 * (df["credit_score"] - 650)
        + np.where(df["credit_score"] < 580, 0.85, 0.0)  # credit cliff
        + 3.1 * (df["debt_to_income"] - 0.25)
        + np.where(df["debt_to_income"] > 0.43, 0.65, 0.0)  # DTI cliff
        + 2.4 * df["credit_utilization"]
        + 1.3 * df["credit_utilization"] ** 2  # non-linear utilisation
        + 0.55 * df["delinquencies_2y"]
        + 0.28 * df["inquiries_6m"]
        - 0.035 * df["employment_years"].clip(upper=20)
        + 2.1 * (df["loan_amount"] / df["annual_income"]).clip(upper=2.0)
        + np.where(df["verification_channel"] == "broker", 0.28, 0.0)
        + np.where(df["loan_purpose"] == "business", 0.32, 0.0)
        + np.where(df["housing_status"] == "rent", 0.18, 0.0)
    )
    return _sigmoid(z.to_numpy(dtype=float))


def generate(n: int = 40_000, seed: int = 42, inject_missing: bool = True) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    age = np.clip(rng.normal(41, 13, n).round(), 21, 72).astype(int)
    income = np.clip(rng.lognormal(mean=np.log(68_000), sigma=0.55, size=n), 18_000, 420_000).round()
    employment = np.clip(rng.normal(3 + np.maximum(age - 22, 0) * 0.28, 4.5, n), 0, 38).round(1)
    credit = np.clip(rng.normal(688, 92, n) + (income - 68_000) / 900, 305, 850).round().astype(int)
    dti = np.clip(0.42 - (credit - 300) / 1400 + rng.normal(0, 0.085, n), 0.02, 0.68).round(3)
    loan_amount = np.clip(rng.lognormal(np.log(14_000), 0.75, n), 1_000, 60_000).round()
    term = rng.choice([12, 24, 36, 48, 60, 72, 84], n, p=[0.08, 0.18, 0.26, 0.22, 0.14, 0.08, 0.04])
    utilization = np.clip(rng.beta(2.0, 3.2, n) - (credit - 650) / 2200, 0.01, 0.98).round(3)
    delinq = rng.poisson(np.clip(1.15 - (credit - 300) / 650, 0.06, 1.8), n)
    inquiries = rng.poisson(np.clip(2.4 - (credit - 550) / 500, 0.3, 4.2), n)

    df = pd.DataFrame(
        {
            "loan_id": [f"L{i:07d}" for i in range(n)],
            "age_years": age,
            "annual_income": income,
            "employment_years": employment,
            "credit_score": credit,
            "debt_to_income": dti,
            "loan_amount": loan_amount,
            "loan_term_months": term,
            "open_accounts": rng.integers(1, 16, n),
            "delinquencies_2y": delinq,
            "credit_utilization": utilization,
            "inquiries_6m": inquiries,
            "housing_status": rng.choice(HOUSING, n, p=[0.34, 0.38, 0.28]),
            "loan_purpose": rng.choice(PURPOSES, n, p=[0.24, 0.18, 0.17, 0.13, 0.12, 0.16]),
            "region": rng.choice(REGIONS, n, p=[0.22, 0.26, 0.34, 0.18]),
            "verification_channel": rng.choice(CHANNELS, n, p=[0.52, 0.33, 0.15]),
        }
    )
    df["defaulted"] = (rng.random(n) < true_default_probability(df)).astype(int)

    if inject_missing:
        for col, frac in [("annual_income", 0.02), ("credit_utilization", 0.015), ("employment_years", 0.01)]:
            mask = rng.random(n) < frac
            df.loc[mask, col] = np.nan
    return df.sample(frac=1.0, random_state=seed).reset_index(drop=True)

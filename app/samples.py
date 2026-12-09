"""Preset applicants for the dashboard demos (prime / borderline / stressed)."""
from __future__ import annotations

SAMPLES: dict[str, dict] = {
    "prime": {
        "age_years": 38, "annual_income": 92000, "employment_years": 9, "credit_score": 761,
        "debt_to_income": 0.16, "loan_amount": 12000, "loan_term_months": 36, "open_accounts": 4,
        "delinquencies_2y": 0, "credit_utilization": 0.12, "inquiries_6m": 0,
        "housing_status": "own", "loan_purpose": "home_improvement", "region": "Midwest",
        "verification_channel": "online",
    },
    "borderline": {
        "age_years": 29, "annual_income": 54000, "employment_years": 2, "credit_score": 641,
        "debt_to_income": 0.31, "loan_amount": 18000, "loan_term_months": 48, "open_accounts": 7,
        "delinquencies_2y": 1, "credit_utilization": 0.46, "inquiries_6m": 2,
        "housing_status": "rent", "loan_purpose": "debt_consolidation", "region": "South",
        "verification_channel": "branch",
    },
    "stressed": {
        "age_years": 44, "annual_income": 41000, "employment_years": 1, "credit_score": 552,
        "debt_to_income": 0.52, "loan_amount": 24000, "loan_term_months": 60, "open_accounts": 11,
        "delinquencies_2y": 3, "credit_utilization": 0.81, "inquiries_6m": 4,
        "housing_status": "rent", "loan_purpose": "business", "region": "West",
        "verification_channel": "broker",
    },
}

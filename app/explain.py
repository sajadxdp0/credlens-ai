"""Instance explanations that a loan officer (and an interviewer) can audit.

Method: occlusion/ablation against the training population. For each
feature we replace the applicant's value with the training median (numeric)
or mode (categorical), re-score, and measure the probability movement.
Positive movement = this feature is pushing the applicant toward default.

This is model-agnostic, works identically for every candidate model, and
needs no extra SHAP dependency — at the cost of not being a full Shapley
decomposition (stated honestly in the model card).
"""

from __future__ import annotations

import copy

import pandas as pd

from .features import MODEL_CATEGORICAL, MODEL_NUMERIC
from .model_core import calibrated_probs, logit

LABELS = {
    "annual_income": "Annual income",
    "employment_years": "Employment history",
    "credit_score": "Credit score",
    "debt_to_income": "Debt-to-income ratio",
    "loan_amount": "Loan amount",
    "loan_term_months": "Loan term",
    "open_accounts": "Open accounts",
    "delinquencies_2y": "Delinquencies (2y)",
    "credit_utilization": "Credit utilization",
    "inquiries_6m": "Recent credit inquiries",
    "loan_to_income": "Loan-to-income",
    "housing_status": "Housing status",
    "loan_purpose": "Loan purpose",
    "verification_channel": "Verification channel",
}

# Human-readable adverse-action style reason templates.
REASON_TEXT = {
    "credit_score": "Credit score is below the level associated with reliable repayment",
    "debt_to_income": "Existing debts consume a high share of income (DTI)",
    "credit_utilization": "Revolving credit utilisation is high",
    "delinquencies_2y": "Recent delinquencies on file",
    "inquiries_6m": "Several recent credit inquiries suggest stretching for credit",
    "employment_years": "Short employment history — income stability is hard to evidence",
    "annual_income": "Income is low relative to the requested loan",
    "loan_amount": "Requested loan amount is large relative to income",
    "loan_to_income": "Loan-to-income ratio is elevated",
    "open_accounts": "Many open accounts complicate repayment capacity",
    "loan_term_months": "Loan term structure increases total default exposure",
    "housing_status": "Housing arrangement adds repayment pressure",
    "loan_purpose": "Loan purpose is in a higher-risk category",
    "verification_channel": "Broker-originated applications historically default more often",
}


def contributions(bundle: dict, applicant: dict) -> tuple[float, list[dict]]:
    meta = bundle["meta"]
    base = calibrated_probs(bundle, pd.DataFrame([applicant]))[0]
    rows = []
    for feat in MODEL_NUMERIC + MODEL_CATEGORICAL:
        if feat not in applicant and feat != "loan_to_income":
            continue
        trial = copy.deepcopy(applicant)
        if feat == "loan_to_income":
            trial["loan_to_income"] = meta["medians"]["loan_to_income"]
            # loan_to_income is derived; override happens inside add_features
            # from income/amount, so emulate by scaling amount to median ratio.
            income = trial.get("annual_income") or meta["medians"]["annual_income"]
            trial["loan_amount"] = float(meta["medians"]["loan_to_income"] * income)
        elif feat in meta["medians"]:
            trial[feat] = meta["medians"][feat]
        else:
            trial[feat] = meta["modes"][feat]
        p_ablated = calibrated_probs(bundle, pd.DataFrame([trial]))[0]
        # Log-odds movement stays informative when the probability saturates
        # near 0/1 (probability-point movement compresses there); report both.
        rows.append(
            {
                "feature": feat,
                "label": LABELS.get(feat, feat),
                "applicant_value": applicant.get(feat),
                "typical_value": meta["medians"].get(feat, meta["modes"].get(feat)),
                "risk_contribution_pp": round(float((base - p_ablated) * 100), 2),
                "log_odds_contribution": round(float(logit([base])[0] - logit([p_ablated])[0]), 3),
                "reason": REASON_TEXT.get(feat, ""),
            }
        )
    rows.sort(key=lambda r: r["log_odds_contribution"], reverse=True)
    return float(base), rows


def suggest_paths_to_approval(bundle: dict, applicant: dict) -> list[dict]:
    """Single-change hypothetical scenarios, ranked by probability reduction.

    These are sensitivity analyses for the officer/applicant conversation —
    never instructions to misrepresent information.
    """
    base = calibrated_probs(bundle, pd.DataFrame([applicant]))[0]
    threshold = float(bundle["threshold"])

    def scenario(label: str, changes: dict) -> dict:
        trial = {**applicant, **changes}
        p = float(calibrated_probs(bundle, pd.DataFrame([trial]))[0])
        return {
            "scenario": label,
            "changes": changes,
            "new_default_probability": round(p, 4),
            "delta_pp": round((p - base) * 100, 2),
            "new_decision": "approve" if p < threshold else "review_or_decline",
            "flips_to_approve": bool(base >= threshold and p < threshold),
        }

    candidates = []
    inc = applicant.get("annual_income")
    if inc:
        candidates.append(scenario("Verified income 20% higher", {"annual_income": round(inc * 1.20)}))
        candidates.append(scenario("Verified income 10% higher", {"annual_income": round(inc * 1.10)}))
    amt = applicant.get("loan_amount")
    if amt:
        candidates.append(scenario("Loan amount 20% smaller", {"loan_amount": round(amt * 0.80)}))
    util = applicant.get("credit_utilization")
    if util is not None:
        candidates.append(
            scenario("Utilisation paid down by 0.20", {"credit_utilization": round(max(util - 0.20, 0.0), 3)})
        )
    term = applicant.get("loan_term_months")
    if term is not None and term < 84:
        candidates.append(scenario("Term extended to 84 months", {"loan_term_months": 84}))
    if inc and amt and util is not None:
        candidates.append(
            scenario(
                "Combined plan: income +20%, loan −20%, utilisation −0.20",
                {
                    "annual_income": round(inc * 1.20),
                    "loan_amount": round(amt * 0.80),
                    "credit_utilization": round(max(util - 0.20, 0.0), 3),
                },
            )
        )
        candidates.append(
            scenario(
                "Combined plan (stronger): income +20%, loan −20%, utilisation to 0.10",
                {
                    "annual_income": round(inc * 1.20),
                    "loan_amount": round(amt * 0.80),
                    "credit_utilization": 0.10,
                },
            )
        )
    candidates.sort(key=lambda c: c["new_default_probability"])
    return candidates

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
    """Occlusion attributions, scored in ONE batched pass (base + all trials)
    instead of one model call per feature."""
    meta = bundle["meta"]
    features: list[str] = []
    trials: list[dict] = []
    for feat in MODEL_NUMERIC + MODEL_CATEGORICAL:
        if feat not in applicant and feat != "loan_to_income":
            continue
        trial = dict(applicant)
        if feat == "loan_to_income":
            # loan_to_income is derived inside add_features from income/amount,
            # so emulate "typical ratio" by scaling the amount to the median.
            income = trial.get("annual_income") or meta["medians"]["annual_income"]
            trial.pop("loan_to_income", None)
            trial["loan_amount"] = float(meta["medians"]["loan_to_income"] * income)
        elif feat in meta["medians"]:
            trial[feat] = meta["medians"][feat]
        else:
            trial[feat] = meta["modes"][feat]
        features.append(feat)
        trials.append(trial)

    probs = calibrated_probs(bundle, pd.DataFrame([applicant, *trials]))
    base = float(probs[0])
    rows = []
    for feat, p_ablated in zip(features, probs[1:], strict=True):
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
    return base, rows


def suggest_paths_to_approval(bundle: dict, applicant: dict) -> list[dict]:
    """Single-change hypothetical scenarios, ranked by probability reduction.

    These are sensitivity analyses for the officer/applicant conversation —
    never instructions to misrepresent information.
    """
    threshold = float(bundle["threshold"])

    # Collect scenarios first, then score base + all trials in ONE batch.
    specs: list[tuple[str, dict]] = []
    inc = applicant.get("annual_income")
    if inc:
        specs.append(("Verified income 20% higher", {"annual_income": round(inc * 1.20)}))
        specs.append(("Verified income 10% higher", {"annual_income": round(inc * 1.10)}))
    amt = applicant.get("loan_amount")
    if amt:
        specs.append(("Loan amount 20% smaller", {"loan_amount": round(amt * 0.80)}))
    util = applicant.get("credit_utilization")
    if util is not None:
        specs.append(
            ("Utilisation paid down by 0.20", {"credit_utilization": round(max(util - 0.20, 0.0), 3)})
        )
    term = applicant.get("loan_term_months")
    if term is not None and term < 84:
        specs.append(("Term extended to 84 months", {"loan_term_months": 84}))
    if inc and amt and util is not None:
        specs.append(
            (
                "Combined plan: income +20%, loan −20%, utilisation −0.20",
                {
                    "annual_income": round(inc * 1.20),
                    "loan_amount": round(amt * 0.80),
                    "credit_utilization": round(max(util - 0.20, 0.0), 3),
                },
            )
        )
        specs.append(
            (
                "Combined plan (stronger): income +20%, loan −20%, utilisation to 0.10",
                {
                    "annual_income": round(inc * 1.20),
                    "loan_amount": round(amt * 0.80),
                    "credit_utilization": 0.10,
                },
            )
        )

    frame = pd.DataFrame([applicant, *[{**applicant, **changes} for _, changes in specs]])
    probs = calibrated_probs(bundle, frame)
    base = float(probs[0])
    candidates = [
        {
            "scenario": label,
            "changes": changes,
            "new_default_probability": round(float(p), 4),
            "delta_pp": round((float(p) - base) * 100, 2),
            "new_decision": "approve" if p < threshold else "review_or_decline",
            "flips_to_approve": bool(base >= threshold and p < threshold),
        }
        for (label, changes), p in zip(specs, probs[1:], strict=True)
    ]
    candidates.sort(key=lambda c: c["new_default_probability"])
    return candidates

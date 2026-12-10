"""API request schemas with lending-sane validation bounds."""
from __future__ import annotations

from pydantic import BaseModel, Field


class Applicant(BaseModel):
    age_years: int = Field(21, ge=18, le=90)                      # audit-only, never scored
    annual_income: float = Field(68000, gt=0, le=5_000_000)
    employment_years: float = Field(6, ge=0, le=60)
    credit_score: int = Field(690, ge=300, le=850)
    debt_to_income: float = Field(0.24, ge=0, le=0.95)
    loan_amount: float = Field(15000, gt=0, le=500_000)
    loan_term_months: int = Field(48, ge=6, le=120)
    open_accounts: int = Field(6, ge=0, le=40)
    delinquencies_2y: int = Field(0, ge=0, le=20)
    credit_utilization: float = Field(0.35, ge=0, le=1.0)
    inquiries_6m: int = Field(1, ge=0, le=20)
    housing_status: str = "mortgage"
    loan_purpose: str = "home_improvement"
    region: str = "Midwest"                                       # audit-only, never scored
    verification_channel: str = "online"


class BatchRequest(BaseModel):
    applicants: list[Applicant] = Field(min_length=1, max_length=1000)


class PolicyQuestion(BaseModel):
    question: str = Field(min_length=4, max_length=500)


class AgentRunRequest(BaseModel):
    """One Credit Memo Agent run: structured applicant + officer free text.

    The free text passes guardrails (PII redaction, injection screen) before
    it can reach retrieval or any LLM prompt.
    """
    applicant: Applicant
    officer_question: str = Field(
        "Draft a credit memo: recommendation, principal reasons, policy basis and next steps.",
        min_length=4, max_length=500)

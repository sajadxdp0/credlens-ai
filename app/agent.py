"""Credit Memo Agent — a deterministic, tool-using LLM workflow.

Pipeline (every step traced with latency + status):

    guardrails ──> score (ML tool) ──> retrieve policy (RAG tool)
        │
        └─> draft structured memo (LLM, if guardrails allow)
                └─> validate schema + citations + recommendation consistency
                        ├─ pass ─────> verified memo
                        └─ fail ──> one repair attempt ──> local drafter fallback

Design stance for interviews: this is a *bounded workflow*, not an open-ended
autonomous agent. Tools, order and fallbacks are explicit; the LLM only
phrases grounded tool outputs into a schema-validated memo, and a verifier
can reject its work. The human (loan officer) remains the decision-maker.
"""

from __future__ import annotations

import json
import re
import time
import uuid

from .explain import contributions, suggest_paths_to_approval
from .guardrails import check_input
from .llm import FakeLLMClient, LLMResult, OpenAICompatibleClient
from .model_core import decision_for, suggested_apr
from .rag import PolicyRetriever

RECOMMENDATIONS = {"approve", "review", "decline"}
MEMO_FIELDS = ["recommendation", "summary", "key_reasons", "policy_basis", "risks", "next_steps", "citations"]


def validate_memo(
    data, expected_recommendation: str, available_citations: list[str]
) -> tuple[dict | None, list[str]]:
    """Schema + grounding validation. Returns (cleaned_memo, errors)."""
    if not isinstance(data, dict):
        return None, ["memo is not a JSON object"]
    errors: list[str] = []
    for field in MEMO_FIELDS:
        if field not in data:
            errors.append(f"missing field: {field}")
    if errors:
        return None, errors
    # Type checks come first: an LLM returning e.g. a list/dict here must
    # produce validation errors, never an exception (unhashable-type crash).
    if not isinstance(data["recommendation"], str) or data["recommendation"] not in RECOMMENDATIONS:
        errors.append("recommendation must be approve|review|decline")
    elif data["recommendation"] != expected_recommendation:
        errors.append(
            f"recommendation {data['recommendation']!r} inconsistent "
            f"with model decision {expected_recommendation!r}"
        )
    for field in ("key_reasons", "policy_basis", "risks", "next_steps", "citations"):
        value = data[field]
        if not isinstance(value, list) or not all(isinstance(x, str) and x.strip() for x in value):
            errors.append(f"{field} must be a non-empty list of strings")
    if not isinstance(data.get("summary"), str) or len(data["summary"].strip()) < 20:
        errors.append("summary too short")
    citations = data.get("citations") if isinstance(data.get("citations"), list) else []
    invented = [c for c in citations if c not in available_citations]
    if invented:
        errors.append(f"citations not in retrieved passages: {invented}")
    if errors:
        return None, errors
    cleaned = {
        "recommendation": data["recommendation"],
        "summary": data["summary"].strip(),
        "key_reasons": [x.strip() for x in data["key_reasons"]],
        "policy_basis": [x.strip() for x in data["policy_basis"]],
        "risks": [x.strip() for x in data["risks"]],
        "next_steps": [x.strip() for x in data["next_steps"]],
        "citations": list(dict.fromkeys(citations)),
    }
    return cleaned, []


class CreditMemoAgent:
    def __init__(self, bundle: dict, retriever: PolicyRetriever, settings=None, llm_client=None):
        self.bundle = bundle
        self.retriever = retriever
        self.llm = llm_client
        if self.llm is None and settings is not None and settings.llm_enabled:
            self.llm = FakeLLMClient() if settings.ai_provider == "fake" else OpenAICompatibleClient(settings)
        self.settings = settings

    # -- local deterministic drafter (the always-available fallback) -------
    @staticmethod
    def _local_draft(
        probability: float, decision: str, drivers: list[dict], hits: list[dict], question: str
    ) -> dict:
        reasons = [d["reason"] for d in drivers if d["log_odds_contribution"] > 0.15][:4]
        if not reasons:
            reasons = ["No single feature is materially elevating risk versus a typical applicant."]
        if decision == "approve":
            next_steps = [
                "Verify income and identity documents, then proceed to standard disclosure.",
                "Price using the risk-based APR output by the scoring tool.",
            ]
        elif decision == "review":
            next_steps = [
                "Manual underwriting: verify income, affordability (DTI/utilisation), "
                "and employment stability.",
                "Consider a smaller loan amount or shorter term; re-score after any change.",
            ]
        else:
            next_steps = [
                "Issue adverse-action notice with the principal reason codes from the risk drivers.",
                "Do not base the decision on age or region (audit-only attributes).",
            ]
        return {
            "recommendation": decision,
            "summary": (
                f"Calibrated 12-month default probability is {probability:.1%} for this applicant. "
                f"The deterministic local drafter grounded its memo in the scoring tool output "
                f"and the retrieved policy passages for: {question[:120]}"
            ),
            "key_reasons": reasons,
            "policy_basis": [h["passage"][:260] for h in hits[:3]]
            or ["No policy passage retrieved; apply standard policy manually."],
            "risks": (
                ["Model probability is an estimate on synthetic demo data; monitor drift and calibration."]
                + [
                    f"Driver: {d['label']} ({d['log_odds_contribution']} log-odds vs typical)."
                    for d in drivers[:2]
                    if d["log_odds_contribution"] > 0.15
                ]
            ),
            "next_steps": next_steps,
            "citations": [h["title"] for h in hits[:3]],
        }

    # -- main workflow -------------------------------------------------------
    def run(self, applicant: dict, officer_question: str) -> dict:
        trace_id = uuid.uuid4().hex[:12]
        steps: list[dict] = []

        def step(name: str, status: str, started: float, summary: str, **extra):
            steps.append(
                {
                    "step": name,
                    "status": status,
                    "duration_ms": round((time.perf_counter() - started) * 1000, 1),
                    "summary": summary,
                    **extra,
                }
            )

        # 1) Guardrails on free text.
        t0 = time.perf_counter()
        guard = check_input(officer_question)
        step(
            "guardrails",
            "pass" if guard["llm_allowed"] else "llm_blocked",
            t0,
            "PII redacted: "
            + (", ".join(guard["pii_redacted"]) or "none")
            + "; injection flags: "
            + (", ".join(guard["injection_flags"]) or "none"),
            pii_redacted=guard["pii_redacted"],
            injection_flags=guard["injection_flags"],
        )

        # 2) ML scoring tool.
        t0 = time.perf_counter()
        probability, drivers = contributions(self.bundle, applicant)
        threshold = float(self.bundle["threshold"])
        decision = decision_for(probability, threshold)
        step("score_model", "pass", t0, f"PD={probability:.1%} decision={decision} threshold={threshold:.2f}")

        # 3) RAG retrieval tool (on the REDACTED question).
        t0 = time.perf_counter()
        question = guard["redacted_text"].strip() or "credit policy eligibility affordability adverse action"
        hits = self.retriever.search(question, top_k=3)
        step(
            "retrieve_policy",
            "pass" if hits else "warn",
            t0,
            f"{len(hits)} passages: " + ", ".join(h["title"] for h in hits),
        )
        scenarios = suggest_paths_to_approval(self.bundle, applicant)
        best_path = scenarios[0] if scenarios else None

        score_block = {
            "default_probability": round(probability, 4),
            "decision": decision,
            "threshold": threshold,
            "suggested_apr_percent": suggested_apr(probability),
            "top_drivers": [
                {
                    "label": d["label"],
                    "reason": d["reason"],
                    "log_odds_contribution": d["log_odds_contribution"],
                }
                for d in drivers
                if abs(d["log_odds_contribution"]) > 0.15
            ][:5],
            "best_whatif": best_path,
        }

        # 4) Draft: LLM if allowed+configured, with validate->repair->fallback.
        t0 = time.perf_counter()
        titles = [h["title"] for h in hits]
        memo: dict | None = None
        synthesis = "local_deterministic"
        usage = {
            "provider": "local-deterministic",
            "model": "rule-drafter-v1",
            "llm_latency_ms": 0.0,
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "cost_usd": 0.0,
        }
        draft_status, draft_summary = "fallback_local", "Local deterministic drafter used."
        if self.llm is not None and guard["llm_allowed"]:
            system = (
                "You are a credit memo drafting assistant for a loan officer. "
                "Use ONLY the tool outputs provided. Return ONLY a JSON object with keys: "
                "recommendation (approve|review|decline), summary, key_reasons[], policy_basis[], "
                "risks[], next_steps[], citations[]. Citations must be section titles copied exactly "
                "from Available citations. The recommendation must match the model decision."
            )
            context = {
                "officer_question": question,
                "score": score_block,
                "policy_passages": [{"title": h["title"], "passage": h["passage"]} for h in hits],
            }
            user_prompt = (
                "Available citations: " + json.dumps(titles) + "\n"
                "Tool outputs:\n" + json.dumps(context, indent=2) + "\n"
                f"Draft the memo. Recommendation must be {decision!r}."
            )
            last_errors: list[str] = []
            for attempt in range(2):
                try:
                    result: LLMResult = self.llm.complete_json(system, user_prompt)
                except Exception as exc:  # provider down -> local fallback, never fail the officer
                    last_errors = [f"llm_error:{exc.__class__.__name__}"]
                    break
                # Accumulate across attempts: a repair round really did spend
                # the extra tokens/latency, and the trace should say so.
                usage = {
                    "provider": result.provider,
                    "model": result.model,
                    "llm_latency_ms": round(usage["llm_latency_ms"] + result.latency_ms, 1),
                    "prompt_tokens": usage["prompt_tokens"] + result.prompt_tokens,
                    "completion_tokens": usage["completion_tokens"] + result.completion_tokens,
                    "cost_usd": round(usage["cost_usd"] + result.cost_usd, 6),
                }
                memo, errors = validate_memo(result.data, decision, titles)
                if memo is not None:
                    synthesis = "llm"
                    draft_status = "pass" if attempt == 0 else "repaired"
                    draft_summary = (
                        f"LLM draft validated ({'attempt 1' if attempt == 0 else 'after repair'})."
                    )
                    break
                last_errors = errors
                user_prompt += (
                    "\n\nYour previous JSON failed validation: "
                    + "; ".join(errors)
                    + ". Return a corrected JSON object only."
                )
            if memo is None:
                draft_summary = (
                    "LLM draft unavailable/invalid (" + "; ".join(last_errors[:2]) + "); local fallback used."
                )
        elif self.llm is not None and not guard["llm_allowed"]:
            draft_summary = "LLM skipped: guardrails blocked free-text drafting; local drafter used."
            synthesis = "local_deterministic_guardrail_blocked"

        if memo is None:
            memo = self._local_draft(probability, decision, drivers, hits, question)
        step("draft_memo", draft_status, t0, draft_summary, synthesis=synthesis)

        # 5) Verify grounding + numeric consistency.
        t0 = time.perf_counter()
        citations_ok = all(c in titles for c in memo["citations"])
        allowed_pcts = {round(probability * 100), round(probability * 100, 1), int(threshold * 100)}
        stray_numbers = []
        for pct_text in re.findall(
            r"(\d+(?:\.\d+)?)\s*%", memo["summary"] + " " + " ".join(memo["key_reasons"])
        ):
            value = float(pct_text)
            if not any(abs(value - a) <= 1.0 for a in allowed_pcts):
                stray_numbers.append(value)
        warnings = ([] if citations_ok else ["citation_not_in_retrieved_passages"]) + (
            [f"unverified_percentage:{stray_numbers}"] if stray_numbers else []
        )
        step(
            "verify_output",
            "pass" if not warnings else "warn",
            t0,
            "Citations grounded; recommendation consistent with model decision."
            if not warnings
            else "Warnings: " + "; ".join(warnings),
            warnings=warnings,
            citation_coverage=(len(memo["citations"]) / len(titles) if titles else 0.0),
        )

        # 6) Finalise.
        t0 = time.perf_counter()
        step("finalise", "pass", t0, "Memo ready for loan-officer review (human-in-the-loop).")
        return {
            "trace_id": trace_id,
            "recommendation": memo["recommendation"],
            "memo": memo,
            "score": score_block,
            "sources": hits,
            "guardrails": {
                "pii_redacted": guard["pii_redacted"],
                "injection_flags": guard["injection_flags"],
                "llm_allowed": guard["llm_allowed"],
                "warnings": guard["warnings"],
            },
            "synthesis": synthesis,
            "usage": usage,
            "steps": steps,
            "disclaimer": "Demo decision support on synthetic data — officer review required; "
            "not financial advice.",
        }

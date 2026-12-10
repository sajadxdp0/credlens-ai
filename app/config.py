"""Environment-driven settings. Defaults run fully offline with no API key."""

from __future__ import annotations

import os
from dataclasses import dataclass


@dataclass(frozen=True)
class Settings:
    app_name: str = os.getenv("APP_NAME", "CredLens AI — Enterprise Credit Risk Intelligence")
    lender_name: str = os.getenv("LENDER_NAME", "NorthPeak Financial (demo lender)")
    model_path: str = os.getenv("MODEL_PATH", "models/model.joblib")
    metrics_path: str = os.getenv("METRICS_PATH", "artifacts/metrics.json")
    policy_path: str = os.getenv("POLICY_PATH", "docs/credit_policy.md")
    # LLM provider for structured drafting: "local" (deterministic local
    # drafter, no key), "openai-compatible" (any chat-completions endpoint,
    # incl. Ollama/vLLM via AI_BASE_URL), or "fake" (deterministic test/demo
    # double with the same contract). Retrieval itself is always local.
    ai_provider: str = os.getenv("AI_PROVIDER", "local")
    ai_base_url: str = os.getenv("AI_BASE_URL", "https://api.openai.com/v1")
    ai_api_key: str = os.getenv("AI_API_KEY", "")
    ai_model: str = os.getenv("AI_MODEL", "gpt-4o-mini")
    ai_timeout_s: float = float(os.getenv("AI_TIMEOUT_S", "45"))
    # Cost accounting (estimates only — set to your contracted rates).
    ai_input_usd_per_1m: float = float(os.getenv("AI_INPUT_USD_PER_1M", "0.15"))
    ai_output_usd_per_1m: float = float(os.getenv("AI_OUTPUT_USD_PER_1M", "0.60"))
    genai_eval_path: str = os.getenv("GENAI_EVAL_PATH", "data/policy_eval_v1.jsonl")

    @property
    def llm_enabled(self) -> bool:
        if self.ai_provider == "fake":
            return True
        return self.ai_provider == "openai-compatible" and bool(self.ai_api_key)


def get_settings() -> Settings:
    return Settings()

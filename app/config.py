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
    # Optional external LLM for *answer synthesis* over retrieved policy
    # passages. Retrieval itself is local; failure falls back to extractive.
    ai_provider: str = os.getenv("AI_PROVIDER", "local")
    ai_base_url: str = os.getenv("AI_BASE_URL", "https://api.openai.com/v1")
    ai_api_key: str = os.getenv("AI_API_KEY", "")
    ai_model: str = os.getenv("AI_MODEL", "gpt-4o-mini")

    @property
    def llm_enabled(self) -> bool:
        return self.ai_provider == "openai-compatible" and bool(self.ai_api_key)


def get_settings() -> Settings:
    return Settings()

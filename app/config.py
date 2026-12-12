"""Environment-driven settings. Defaults run fully offline with no API key.

Defaults are resolved against the project root (not the process CWD) so the
service behaves the same whether it is launched from the repo root, a
container WORKDIR, or an installed package. Every value can be overridden
via environment variables at instantiation time.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent


def _env(key: str, default: str) -> str:
    return os.getenv(key, default)


def _env_float(key: str, default: str) -> float:
    return float(os.getenv(key, default))


def _env_list(key: str, default: str) -> tuple[str, ...]:
    return tuple(v.strip() for v in os.getenv(key, default).split(",") if v.strip())


@dataclass(frozen=True)
class Settings:
    app_name: str = field(
        default_factory=lambda: _env("APP_NAME", "CredLens AI — Enterprise Credit Risk Intelligence")
    )
    lender_name: str = field(default_factory=lambda: _env("LENDER_NAME", "NorthPeak Financial (demo lender)"))
    model_path: str = field(default_factory=lambda: _env("MODEL_PATH", str(BASE_DIR / "models/model.joblib")))
    metrics_path: str = field(
        default_factory=lambda: _env("METRICS_PATH", str(BASE_DIR / "artifacts/metrics.json"))
    )
    policy_path: str = field(
        default_factory=lambda: _env("POLICY_PATH", str(BASE_DIR / "docs/credit_policy.md"))
    )
    model_card_path: str = field(
        default_factory=lambda: _env("MODEL_CARD_PATH", str(BASE_DIR / "reports/MODEL_CARD.md"))
    )
    genai_report_path: str = field(
        default_factory=lambda: _env("GENAI_REPORT_PATH", str(BASE_DIR / "reports/GENAI_EVAL.md"))
    )
    # Comma-separated CORS allow-list. Defaults to "*" for local demos —
    # restrict to your console origin in production (see docs/DEPLOYMENT.md).
    cors_origins: tuple[str, ...] = field(default_factory=lambda: _env_list("CORS_ORIGINS", "*"))
    # LLM provider for structured drafting: "local" (deterministic local
    # drafter, no key), "openai-compatible" (any chat-completions endpoint,
    # incl. Ollama/vLLM via AI_BASE_URL), or "fake" (deterministic test/demo
    # double with the same contract). Retrieval itself is always local.
    ai_provider: str = field(default_factory=lambda: _env("AI_PROVIDER", "local"))
    ai_base_url: str = field(default_factory=lambda: _env("AI_BASE_URL", "https://api.openai.com/v1"))
    ai_api_key: str = field(default_factory=lambda: _env("AI_API_KEY", ""))
    ai_model: str = field(default_factory=lambda: _env("AI_MODEL", "gpt-4o-mini"))
    ai_timeout_s: float = field(default_factory=lambda: _env_float("AI_TIMEOUT_S", "45"))
    # Cost accounting (estimates only — set to your contracted rates).
    ai_input_usd_per_1m: float = field(default_factory=lambda: _env_float("AI_INPUT_USD_PER_1M", "0.15"))
    ai_output_usd_per_1m: float = field(default_factory=lambda: _env_float("AI_OUTPUT_USD_PER_1M", "0.60"))
    genai_eval_path: str = field(
        default_factory=lambda: _env("GENAI_EVAL_PATH", str(BASE_DIR / "data/policy_eval_v1.jsonl"))
    )

    @property
    def llm_enabled(self) -> bool:
        if self.ai_provider == "fake":
            return True
        return self.ai_provider == "openai-compatible" and bool(self.ai_api_key)


def get_settings() -> Settings:
    return Settings()

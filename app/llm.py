"""LLM provider abstraction — one contract, three implementations.

Every client exposes ``complete_json(system, user) -> LLMResult`` where the
payload is expected to be a JSON object. The agent layer validates that
payload against its schema and falls back safely, so swapping providers
(local deterministic drafter / OpenAI-compatible endpoint / test fake)
never changes application behaviour — only phrasing quality and cost.

Cost & latency are first-class: each call reports estimated tokens, a
wall-clock latency, and a USD cost estimate from configured per-1M rates.
"""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from dataclasses import dataclass


def estimate_tokens(text: str) -> int:
    """Rough BPE proxy (~4 chars/token). Good enough for cost *accounting*
    when a provider doesn't return usage; real usage wins when present."""
    return max(1, len(text) // 4)


@dataclass
class LLMResult:
    data: dict
    model: str
    provider: str
    latency_ms: float
    prompt_tokens: int
    completion_tokens: int
    cost_usd: float


class LLMClientError(RuntimeError):
    pass


class OpenAICompatibleClient:
    """Any chat-completions API: OpenAI, Azure OpenAI, Ollama, vLLM, LM Studio."""

    provider_name = "openai-compatible"

    def __init__(self, settings):
        self.settings = settings
        self.model_name = settings.ai_model

    def _chat(self, messages: list[dict], response_format: dict | None = None) -> tuple[str, dict]:
        """One chat-completions call with a single retry on transient errors.

        Returns (content, usage) where usage carries token counts and the
        measured latency. The Request object is rebuilt per attempt — a
        consumed urllib Request must not be replayed.
        """
        settings = self.settings
        body_obj: dict = {"model": settings.ai_model, "messages": messages, "temperature": 0.1}
        if response_format is not None:
            body_obj["response_format"] = response_format
        body = json.dumps(body_obj).encode()
        start = time.perf_counter()
        last_error: Exception | None = None
        payload: dict | None = None
        for _attempt in range(2):
            req = urllib.request.Request(
                settings.ai_base_url.rstrip("/") + "/chat/completions",
                data=body,
                headers={
                    "Content-Type": "application/json",
                    "Authorization": f"Bearer {settings.ai_api_key}",
                },
            )
            try:
                with urllib.request.urlopen(req, timeout=settings.ai_timeout_s) as resp:  # noqa: S310
                    payload = json.loads(resp.read())
                break
            except urllib.error.HTTPError as exc:
                last_error = exc
                if exc.code not in (429, 500, 502, 503, 504):
                    raise LLMClientError(f"LLM HTTP {exc.code}") from exc
            except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
                last_error = exc
        if payload is None:
            raise LLMClientError(f"LLM call failed: {last_error.__class__.__name__}: {last_error}")
        try:
            content = payload["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            raise LLMClientError("LLM response missing choices[0].message.content") from exc
        usage = payload.get("usage") or {}
        prompt_text = "".join(m.get("content", "") for m in messages)
        return content, {
            "latency_ms": round((time.perf_counter() - start) * 1000, 1),
            "prompt_tokens": int(usage.get("prompt_tokens") or estimate_tokens(prompt_text)),
            "completion_tokens": int(usage.get("completion_tokens") or estimate_tokens(content)),
        }

    def _cost(self, prompt_tokens: int, completion_tokens: int) -> float:
        settings = self.settings
        return round(
            prompt_tokens / 1e6 * settings.ai_input_usd_per_1m
            + completion_tokens / 1e6 * settings.ai_output_usd_per_1m,
            6,
        )

    def complete_text(self, system: str, user: str) -> str:
        content, _usage = self._chat(
            [{"role": "system", "content": system}, {"role": "user", "content": user}]
        )
        return content

    def complete_json(self, system: str, user: str) -> LLMResult:
        content, usage = self._chat(
            [{"role": "system", "content": system}, {"role": "user", "content": user}],
            response_format={"type": "json_object"},
        )
        try:
            data = json.loads(content)
        except json.JSONDecodeError as exc:
            raise LLMClientError(f"LLM returned invalid JSON: {exc}") from exc
        if not isinstance(data, dict):
            raise LLMClientError("LLM returned non-object JSON")
        return LLMResult(
            data=data,
            model=self.settings.ai_model,
            provider=self.provider_name,
            latency_ms=usage["latency_ms"],
            prompt_tokens=usage["prompt_tokens"],
            completion_tokens=usage["completion_tokens"],
            cost_usd=self._cost(usage["prompt_tokens"], usage["completion_tokens"]),
        )


class FakeLLMClient:
    """Deterministic structured-output double for tests and offline demos.

    It honours the same contract — reads the citations offered in the prompt
    and returns a schema-shaped memo — without any network or key. The
    ``calls`` counter lets tests prove guardrails truly block LLM calls.
    """

    provider_name = "fake"
    model_name = "fake-structured-v1"

    def __init__(self, responder=None):
        self.calls = 0
        self._responder = responder  # optional callable(system, user) -> dict

    def complete_json(self, system: str, user: str) -> LLMResult:
        self.calls += 1
        start = time.perf_counter()
        if self._responder is not None:
            data = self._responder(system, user)
        else:
            import re

            m = re.search(r"Available citations:\s*(\[.*?\])", user, re.S)
            citations = json.loads(m.group(1)) if m else []
            rec = re.search(r'"decision":\s*"(approve|review|decline)"', user)
            data = {
                "recommendation": rec.group(1) if rec else "review",
                "summary": "Deterministic fake-LLM memo grounded in the tool outputs "
                "and cited policy passages.",
                "key_reasons": ["See the scored risk drivers in the tool output."],
                "policy_basis": ["Apply the retrieved credit policy sections cited below."],
                "risks": ["Probability estimate may not capture regime change; see drift monitoring."],
                "next_steps": ["Officer to verify income documents before any disbursement."],
                "citations": citations[:2],
            }
        return LLMResult(
            data=data,
            model=self.model_name,
            provider=self.provider_name,
            latency_ms=round((time.perf_counter() - start) * 1000, 1),
            prompt_tokens=estimate_tokens(system + user),
            completion_tokens=estimate_tokens(json.dumps(data)),
            cost_usd=0.0,
        )

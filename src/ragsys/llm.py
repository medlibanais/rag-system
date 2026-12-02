"""Anthropic Claude client implementing the ``LLM`` seam."""

from __future__ import annotations

import logging
from typing import Literal

import anthropic
from anthropic.types.beta import BetaTextBlockParam

log = logging.getLogger(__name__)

DEFAULT_MODEL = "claude-opus-5-5"
Effort = Literal["low", "medium", "high", "xhigh", "max"]


class LLMError(RuntimeError):
    pass


class AnthropicLLM:
    """Single-turn completion. The system prompt is cached (it is identical on every call).

    Opus 5.5 refusals are retried server-side on a fallback model (``fallbacks="default"``).
    Transient errors (429/5xx/connection) are retried by the SDK with backoff.
    """

    def __init__(
        self,
        model: str = DEFAULT_MODEL,
        *,
        effort: Effort = "medium",
        max_tokens: int = 4096,
        timeout: float = 120.0,
        max_retries: int = 3,
        api_key: str | None = None,
        client: anthropic.Anthropic | None = None,
    ) -> None:
        self.model = model
        self._effort = effort
        self._max_tokens = max_tokens
        self._client = client or anthropic.Anthropic(
            api_key=api_key, timeout=timeout, max_retries=max_retries
        )

    def complete(self, system: str, prompt: str) -> str:
        cached_system: list[BetaTextBlockParam] = [
            {"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}
        ]
        response = self._client.beta.messages.create(
            model=self.model,
            max_tokens=self._max_tokens,
            system=cached_system,
            messages=[{"role": "user", "content": prompt}],
            output_config={"effort": self._effort},
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",
        )
        if response.stop_reason == "refusal":
            raise LLMError(f"model declined the request (request id {response._request_id})")
        if response.stop_reason == "max_tokens":
            log.warning("answer truncated at max_tokens=%d", self._max_tokens)
        return "".join(b.text for b in response.content if b.type == "text")

from types import SimpleNamespace
from typing import Any

import pytest
from pydantic import ValidationError

from ragsys.config import Settings
from ragsys.llm import AnthropicLLM, LLMError


class FakeMessages:
    def __init__(self, response: Any) -> None:
        self.response = response
        self.kwargs: dict[str, Any] = {}

    def create(self, **kwargs: Any) -> Any:
        self.kwargs = kwargs
        return self.response


def _client(stop_reason: str, *texts: str) -> tuple[Any, FakeMessages]:
    content = [SimpleNamespace(type="thinking", thinking="")] + [
        SimpleNamespace(type="text", text=t) for t in texts
    ]
    messages = FakeMessages(
        SimpleNamespace(stop_reason=stop_reason, content=content, _request_id="req_1")
    )
    return SimpleNamespace(beta=SimpleNamespace(messages=messages)), messages


def test_returns_joined_text_and_caches_the_system_prompt() -> None:
    client, messages = _client("end_turn", "Hello ", "world")
    out = AnthropicLLM(client=client).complete("SYS", "PROMPT")

    assert out == "Hello world"
    assert messages.kwargs["model"] == "claude-opus-5-5"
    assert messages.kwargs["system"][0]["cache_control"] == {"type": "ephemeral"}
    assert messages.kwargs["messages"] == [{"role": "user", "content": "PROMPT"}]
    assert "temperature" not in messages.kwargs  # rejected by current models


def test_refusal_raises() -> None:
    client, _ = _client("refusal")
    with pytest.raises(LLMError, match="req_1"):
        AnthropicLLM(client=client).complete("s", "p")


def test_settings_read_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("RAG_STORE", "faiss")
    monkeypatch.setenv("RAG_TOP_K", "3")
    monkeypatch.setenv("RAG_RERANKER_MODEL", "")
    s = Settings(_env_file=None)  # type: ignore[call-arg]
    assert (s.store, s.top_k, s.reranker_model) == ("faiss", 3, None)


@pytest.mark.parametrize(
    "kwargs", [{"chunk_size": 100, "chunk_overlap": 100}, {"top_k": 30, "candidates": 20}]
)
def test_settings_reject_inconsistent_values(kwargs: dict[str, int]) -> None:
    with pytest.raises(ValidationError):
        Settings(_env_file=None, **kwargs)  # type: ignore[call-arg]

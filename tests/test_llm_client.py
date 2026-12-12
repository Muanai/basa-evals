"""Tests for the shared zero-dependency OpenAI-compatible HTTP client."""

import io
import json
import urllib.error
from email.message import Message
from unittest.mock import MagicMock

import pytest

from basa_evals.llm.client import LLMClientError, OpenAICompatibleClient, extract_json_object


def test_missing_api_key_raises_runtime_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("TEST_LLM_KEY", raising=False)
    with pytest.raises(RuntimeError, match="TEST_LLM_KEY"):
        OpenAICompatibleClient(model="gpt-4o-mini", api_key_env="TEST_LLM_KEY")


def test_allow_empty_key_for_local_endpoints(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("TEST_LLM_KEY", raising=False)
    client = OpenAICompatibleClient(
        model="llama3",
        base_url="http://localhost:11434/v1/",
        api_key_env="TEST_LLM_KEY",
        allow_empty_key=True,
    )
    assert client.endpoint_url == "http://localhost:11434/v1/chat/completions"


def test_chat_success_and_429_retry(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = 0

    class DummyResp:
        def __init__(self, body: bytes) -> None:
            self._body = body

        def read(self) -> bytes:
            return self._body

        def __enter__(self) -> "DummyResp":
            return self

        def __exit__(self, *args: object) -> None:
            return None

    def fake_urlopen(req: object, timeout: float = 30.0) -> DummyResp:
        nonlocal calls
        calls += 1
        if calls == 1:
            raise urllib.error.HTTPError(
                "https://api.openai.com/v1/chat/completions",
                429,
                "Rate limit",
                Message(),
                io.BytesIO(b"{}"),
            )
        payload = {"choices": [{"message": {"content": "  sudah bagus  "}}]}
        return DummyResp(json.dumps(payload).encode("utf-8"))

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    monkeypatch.setattr("time.sleep", MagicMock())
    client = OpenAICompatibleClient(model="gpt-4o-mini", api_key="sk-test", max_retries=2)
    out = client.chat([{"role": "user", "content": "udh bgus"}])
    assert out == "sudah bagus"
    assert calls == 2


def test_chat_401_fails_fast(monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_urlopen(req: object, timeout: float = 30.0) -> object:
        raise urllib.error.HTTPError(
            "https://api.openai.com/v1/chat/completions",
            401,
            "Unauthorized",
            Message(),
            io.BytesIO(b"bad key"),
        )

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    client = OpenAICompatibleClient(model="gpt-4o-mini", api_key="bad-key", max_retries=2)
    with pytest.raises(LLMClientError, match="401"):
        client.chat([{"role": "user", "content": "hi"}])


def test_extract_json_object_handles_fences_and_invalid_input() -> None:
    fenced = '```json\n{"winner": "B", "rationale": "Preserves entity."}\n```'
    assert extract_json_object(fenced) == {"winner": "B", "rationale": "Preserves entity."}
    with pytest.raises(LLMClientError):
        extract_json_object("not valid json")
    with pytest.raises(LLMClientError):
        extract_json_object('["not", "an", "object"]')

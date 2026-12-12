"""Tests for the zero-shot LLMAdapter SUT baseline."""

import pytest
from typer.testing import CliRunner

from basa_evals.adapters.base import BasePreprocessor
from basa_evals.adapters.llm import LLMAdapter
from basa_evals.cli import app
from basa_evals.core.registry import Registry


def test_llm_adapter_mock_conforms_to_protocol() -> None:
    adapter = LLMAdapter(mock=True)
    assert isinstance(adapter, BasePreprocessor)
    assert adapter.system_id == "llm-zero-shot"
    assert adapter.version == "mock:gpt-4o-mini"
    assert adapter.process("   ") == "   "
    assert adapter.process("aku gak tau") == "aku tidak tahu"
    assert adapter.process_batch(["halo", "yg bagus"]) == ["halo", "yang bagus"]


def test_llm_adapter_invalid_mode_raises() -> None:
    with pytest.raises(ValueError, match="mode"):
        LLMAdapter(mock=True, mode="creative")  # type: ignore[arg-type]


def test_llm_adapter_registry_and_injected_client() -> None:
    class StubClient:
        model = "stub-model"

        def __init__(self) -> None:
            self.calls: list[list[dict[str, str]]] = []

        def chat(self, messages: list[dict[str, str]], **kwargs: object) -> str:
            self.calls.append(messages)
            return '"saya tidak mau"'

    stub = StubClient()
    adapter = Registry.get("llm", client=stub, mode="concise")
    assert adapter.version == "stub-model"
    assert adapter.process("gw gamau") == "saya tidak mau"
    assert len(stub.calls) == 1
    assert "concise" in stub.calls[0][0]["content"].lower()


def test_list_systems_handles_missing_llm_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    res = CliRunner().invoke(app, ["list-systems"])
    assert res.exit_code == 0
    assert "llm" in res.output
    assert "Missing API Key" in res.output

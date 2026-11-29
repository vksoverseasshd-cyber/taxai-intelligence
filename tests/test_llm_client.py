"""Tests for the LLM client prompt building and configuration handling."""
import pytest

from core.llm_client import (
    LLMNotConfigured,
    build_messages,
    DeepSeekClient,
)
from core import llm_client


def test_build_messages_structure():
    msgs = build_messages("What is 80C?", "CTX [S1] 80C info.")
    assert msgs[0]["role"] == "system"
    assert "CONTEXT" in msgs[0]["content"]
    assert msgs[-1]["role"] == "user"
    assert "What is 80C?" in msgs[-1]["content"]
    assert "CTX [S1] 80C info." in msgs[-1]["content"]


def test_build_messages_includes_history():
    history = [
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": "hello"},
    ]
    msgs = build_messages("q", "ctx", history)
    roles = [m["role"] for m in msgs]
    assert roles == ["system", "user", "assistant", "user"]


def test_build_messages_ignores_bad_history():
    history = [{"role": "system", "content": "x"}, {"foo": "bar"}]
    msgs = build_messages("q", "ctx", history)
    assert [m["role"] for m in msgs] == ["system", "user"]


def test_client_raises_when_not_configured(monkeypatch):
    monkeypatch.setattr(llm_client.settings, "DEEPSEEK_API_KEY", "")
    monkeypatch.setattr(llm_client.settings, "llm_is_configured", lambda: False)
    client = DeepSeekClient()
    with pytest.raises(LLMNotConfigured):
        client.generate("q", "ctx")


def test_llm_is_configured_reads_key(monkeypatch):
    monkeypatch.setattr(llm_client.settings, "DEEPSEEK_API_KEY", "sk-test")
    assert llm_client.settings.llm_is_configured() is True
    monkeypatch.setattr(llm_client.settings, "DEEPSEEK_API_KEY", "  ")
    assert llm_client.settings.llm_is_configured() is False

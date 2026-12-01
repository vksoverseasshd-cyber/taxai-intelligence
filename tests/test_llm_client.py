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


class _FakeCompletions:
    """Mimics openai's client.chat.completions with a canned reply."""

    def __init__(self, fail=False):
        self.fail = fail
        self.calls = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        if self.fail:
            raise RuntimeError("503 Service Unavailable")
        from types import SimpleNamespace as NS

        return NS(
            choices=[NS(message=NS(content=" Limit is INR 1,50,000 [S1]. "), finish_reason="stop")],
            usage=NS(prompt_tokens=321, completion_tokens=12),
        )


def _client_with(monkeypatch, completions):
    from types import SimpleNamespace as NS

    monkeypatch.setattr(llm_client.settings, "llm_is_configured", lambda: True)
    client = DeepSeekClient()
    client._client = NS(chat=NS(completions=completions))
    return client


class TestTrace:
    def test_trace_records_exact_request_and_response(self, monkeypatch):
        fake = _FakeCompletions()
        client = _client_with(monkeypatch, fake)
        result = client.generate("What is 80C?", "[S1] 80C allows 1,50,000.")

        sent = fake.calls[0]
        assert result.trace["request"] == sent  # exactly what the API received
        assert sent["messages"][0]["role"] == "system"
        assert "What is 80C?" in sent["messages"][-1]["content"]
        assert result.trace["response"]["choices"][0]["finish_reason"] == "stop"
        assert result.trace["response"]["usage"]["prompt_tokens"] == 321
        assert result.trace["error"] is None
        assert result.answer == "Limit is INR 1,50,000 [S1]."

    def test_trace_never_contains_api_key(self, monkeypatch):
        monkeypatch.setattr(llm_client.settings, "DEEPSEEK_API_KEY", "sk-secret-123")
        client = _client_with(monkeypatch, _FakeCompletions())
        result = client.generate("q", "ctx")
        assert "sk-secret-123" not in repr(result.trace)

    def test_failed_call_keeps_request_in_error(self, monkeypatch):
        client = _client_with(monkeypatch, _FakeCompletions(fail=True))
        with pytest.raises(llm_client.LLMError) as info:
            client.generate("q", "ctx")
        trace = info.value.trace
        assert trace["request"]["messages"][-1]["role"] == "user"
        assert trace["response"] is None
        assert "503" in trace["error"]

    def test_general_mode_trace(self, monkeypatch):
        fake = _FakeCompletions()
        client = _client_with(monkeypatch, fake)
        result = client.generate_general("hello", [{"role": "user", "content": "hi"}])
        roles = [m["role"] for m in result.trace["request"]["messages"]]
        assert roles == ["system", "user", "user"]


class TestTerminalTrace:
    def test_request_and_response_printed(self, monkeypatch, capsys):
        monkeypatch.setattr(llm_client.settings, "LLM_TERMINAL_TRACE", True)
        client = _client_with(monkeypatch, _FakeCompletions())
        client.generate("What is 80C?", "[S1] 80C allows 1,50,000.")
        out = capsys.readouterr().out
        assert ">>> DeepSeek REQUEST" in out
        assert "[1] SYSTEM" in out and "[2] USER" in out
        assert "What is 80C?" in out                      # the question was sent
        assert "<<< DeepSeek RESPONSE" in out
        assert "finish_reason=stop" in out and "in=321 out=12" in out
        assert "Limit is INR 1,50,000 [S1]." in out       # the reply

    def test_failure_printed(self, monkeypatch, capsys):
        monkeypatch.setattr(llm_client.settings, "LLM_TERMINAL_TRACE", True)
        client = _client_with(monkeypatch, _FakeCompletions(fail=True))
        with pytest.raises(llm_client.LLMError):
            client.generate("q", "ctx")
        out = capsys.readouterr().out
        assert ">>> DeepSeek REQUEST" in out
        assert "FAILED" in out and "503" in out

    def test_nothing_printed_when_off(self, monkeypatch, capsys):
        monkeypatch.setattr(llm_client.settings, "LLM_TERMINAL_TRACE", False)
        client = _client_with(monkeypatch, _FakeCompletions())
        client.generate("q", "ctx")
        assert "DeepSeek" not in capsys.readouterr().out

    def test_api_key_never_printed(self, monkeypatch, capsys):
        monkeypatch.setattr(llm_client.settings, "LLM_TERMINAL_TRACE", True)
        monkeypatch.setattr(llm_client.settings, "DEEPSEEK_API_KEY", "sk-secret-123")
        client = _client_with(monkeypatch, _FakeCompletions())
        client.generate("q", "ctx")
        assert "sk-secret-123" not in capsys.readouterr().out

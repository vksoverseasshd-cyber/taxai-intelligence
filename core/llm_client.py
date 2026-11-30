"""DeepSeek LLM client and grounded prompt construction.

DeepSeek exposes an OpenAI-compatible chat API, so the official ``openai``
SDK is used with a custom ``base_url``.

The client degrades gracefully: if no API key is configured, ``generate``
raises ``LLMNotConfigured`` so the orchestration layer can present a clear,
grounded fallback (raw retrieved excerpts) instead of failing.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from config import settings
from utils.logger import logger


class LLMError(Exception):
    """Raised when the LLM call fails.

    ``trace`` holds the request that was attempted (see ``LLMResult.trace``),
    so a failed call can still be inspected.
    """

    def __init__(self, message: str, trace: Optional[Dict[str, Any]] = None) -> None:
        super().__init__(message)
        self.trace = trace


class LLMNotConfigured(LLMError):
    """Raised when no API key is available."""


SYSTEM_PROMPT = (
    "You are TAXAI INTELLIGENCE, a careful Indian Income Tax research "
    "assistant. Answer ONLY using the provided CONTEXT. "
    "Rules:\n"
    "1. If the context does not contain the answer, say you could not find "
    "it in the provided documents; do not invent figures, sections, or rules.\n"
    "2. Cite the sources you use inline using their tags, e.g. [S1], [S2].\n"
    "3. Be precise with section numbers, limits, and financial years; quote "
    "them exactly as they appear in the context.\n"
    "4. Keep answers concise and structured. Use bullet points for lists.\n"
    "5. Add a one-line note that this is informational and not professional "
    "tax advice."
)



# EXPERIMENT: used when GENERAL_MODE answers from the model's own knowledge.
GENERAL_SYSTEM_PROMPT = (
    "You are TAXAI INTELLIGENCE. The user asked a question that is not "
    "covered by the uploaded documents. Answer helpfully and concisely from "
    "your own general knowledge. If you are unsure or the question needs "
    "current/local information, say so. Do not fabricate citations."
)

@dataclass
class LLMResult:
    answer: str
    model: str
    prompt_tokens: Optional[int] = None
    completion_tokens: Optional[int] = None
    # Exactly what was sent to and received from the API:
    #   {"request": {model, temperature, max_tokens, messages},
    #    "response": <raw JSON from the API> | None,
    #    "error": str | None, "latency_s": float}
    # Never contains the API key (that travels in an HTTP header).
    trace: Dict[str, Any] = field(default_factory=dict)


def build_messages(question: str, context: str, history: Optional[List[dict]] = None):
    """Construct chat messages for a grounded RAG answer."""
    messages: List[dict] = [{"role": "system", "content": SYSTEM_PROMPT}]
    # Keep the last few turns for conversational continuity.
    messages.extend(_history_messages(history))

    user_content = (
        f"CONTEXT:\n{context}\n\n"
        f"QUESTION:\n{question}\n\n"
        "Answer using only the context above and cite sources with [S#] tags."
    )
    messages.append({"role": "user", "content": user_content})
    return messages


class DeepSeekClient:
    def __init__(self) -> None:
        self._client = None

    def _ensure(self):
        if not settings.llm_is_configured():
            raise LLMNotConfigured(
                "DEEPSEEK_API_KEY is not set. Add it to your .env file."
            )
        if self._client is None:
            from openai import OpenAI

            self._client = OpenAI(
                api_key=settings.DEEPSEEK_API_KEY,
                base_url=settings.DEEPSEEK_BASE_URL,
                timeout=settings.LLM_TIMEOUT,
            )
        return self._client

    def _chat(self, messages: List[dict]) -> LLMResult:
        """Send one chat completion and record the full request/response."""
        client = self._ensure()
        request = {
            "model": settings.DEEPSEEK_MODEL,
            "temperature": settings.LLM_TEMPERATURE,
            "max_tokens": settings.LLM_MAX_TOKENS,
            "messages": messages,
        }
        trace: Dict[str, Any] = {"request": request, "response": None, "error": None}
        started = time.perf_counter()
        try:
            resp = client.chat.completions.create(**request)
        except Exception as exc:  # noqa: BLE001
            trace["error"] = str(exc)
            trace["latency_s"] = round(time.perf_counter() - started, 2)
            logger.error("DeepSeek call failed: %s", exc)
            raise LLMError(f"LLM request failed: {exc}", trace=trace) from exc
        trace["latency_s"] = round(time.perf_counter() - started, 2)
        trace["response"] = _raw_response(resp)

        choice = resp.choices[0]
        answer = (choice.message.content or "").strip()
        usage = getattr(resp, "usage", None)
        return LLMResult(
            answer=answer,
            model=settings.DEEPSEEK_MODEL,
            prompt_tokens=getattr(usage, "prompt_tokens", None),
            completion_tokens=getattr(usage, "completion_tokens", None),
            trace=trace,
        )

    def generate(
        self,
        question: str,
        context: str,
        history: Optional[List[dict]] = None,
    ) -> LLMResult:
        """Grounded RAG answer from the retrieved context."""
        return self._chat(build_messages(question, context, history))

    def generate_general(
        self,
        question: str,
        history: Optional[List[dict]] = None,
    ) -> LLMResult:
        """Answer from the model's own knowledge (no document grounding)."""
        messages: List[dict] = [{"role": "system", "content": GENERAL_SYSTEM_PROMPT}]
        messages.extend(_history_messages(history))
        messages.append({"role": "user", "content": question})
        return self._chat(messages)


def _history_messages(history: Optional[List[dict]]) -> List[dict]:
    """Last few user/assistant turns, dropping anything malformed."""
    out: List[dict] = []
    for turn in (history or [])[-4:]:
        role = turn.get("role")
        content = turn.get("content")
        if role in ("user", "assistant") and content:
            out.append({"role": role, "content": content})
    return out


def _raw_response(resp: Any) -> Any:
    """The API response as plain JSON-able data (falls back to a summary)."""
    dump = getattr(resp, "model_dump", None)
    if callable(dump):
        try:
            return dump()
        except Exception:  # noqa: BLE001
            pass
    choice = resp.choices[0]
    usage = getattr(resp, "usage", None)
    return {
        "choices": [{
            "message": {"role": "assistant", "content": choice.message.content},
            "finish_reason": getattr(choice, "finish_reason", None),
        }],
        "usage": {
            "prompt_tokens": getattr(usage, "prompt_tokens", None),
            "completion_tokens": getattr(usage, "completion_tokens", None),
        },
    }


_client: DeepSeekClient | None = None


def get_llm_client() -> DeepSeekClient:
    global _client
    if _client is None:
        _client = DeepSeekClient()
    return _client

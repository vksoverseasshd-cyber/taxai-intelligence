"""DeepSeek LLM client and grounded prompt construction.

DeepSeek exposes an OpenAI-compatible chat API, so the official ``openai``
SDK is used with a custom ``base_url``.

The client degrades gracefully: if no API key is configured, ``generate``
raises ``LLMNotConfigured`` so the orchestration layer can present a clear,
grounded fallback (raw retrieved excerpts) instead of failing.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

from config import settings
from utils.logger import logger


class LLMError(Exception):
    """Raised when the LLM call fails."""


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


def build_messages(question: str, context: str, history: Optional[List[dict]] = None):
    """Construct chat messages for a grounded RAG answer."""
    messages: List[dict] = [{"role": "system", "content": SYSTEM_PROMPT}]

    if history:
        # Keep the last few turns for conversational continuity.
        for turn in history[-4:]:
            role = turn.get("role")
            content = turn.get("content")
            if role in ("user", "assistant") and content:
                messages.append({"role": role, "content": content})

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

    def generate(
        self,
        question: str,
        context: str,
        history: Optional[List[dict]] = None,
    ) -> LLMResult:
        client = self._ensure()
        messages = build_messages(question, context, history)
        try:
            resp = client.chat.completions.create(
                model=settings.DEEPSEEK_MODEL,
                messages=messages,
                temperature=settings.LLM_TEMPERATURE,
                max_tokens=settings.LLM_MAX_TOKENS,
            )
        except Exception as exc:  # noqa: BLE001
            logger.error("DeepSeek call failed: %s", exc)
            raise LLMError(f"LLM request failed: {exc}") from exc

        choice = resp.choices[0]
        answer = (choice.message.content or "").strip()
        usage = getattr(resp, "usage", None)
        return LLMResult(
            answer=answer,
            model=settings.DEEPSEEK_MODEL,
            prompt_tokens=getattr(usage, "prompt_tokens", None),
            completion_tokens=getattr(usage, "completion_tokens", None),
        )



    def generate_general(
        self,
        question: str,
        history: Optional[List[dict]] = None,
    ) -> LLMResult:
        """Answer from the model's own knowledge (no document grounding)."""
        from core.llm_client import GENERAL_SYSTEM_PROMPT as _GP
        client = self._ensure()
        messages: List[dict] = [{"role": "system", "content": _GP}]
        if history:
            for turn in history[-4:]:
                role = turn.get("role")
                content = turn.get("content")
                if role in ("user", "assistant") and content:
                    messages.append({"role": role, "content": content})
        messages.append({"role": "user", "content": question})
        try:
            resp = client.chat.completions.create(
                model=settings.DEEPSEEK_MODEL,
                messages=messages,
                temperature=settings.LLM_TEMPERATURE,
                max_tokens=settings.LLM_MAX_TOKENS,
            )
        except Exception as exc:  # noqa: BLE001
            logger.error("DeepSeek general call failed: %s", exc)
            raise LLMError(f"LLM request failed: {exc}") from exc
        choice = resp.choices[0]
        answer = (choice.message.content or "").strip()
        usage = getattr(resp, "usage", None)
        return LLMResult(
            answer=answer,
            model=settings.DEEPSEEK_MODEL,
            prompt_tokens=getattr(usage, "prompt_tokens", None),
            completion_tokens=getattr(usage, "completion_tokens", None),
        )

_client: DeepSeekClient | None = None


def get_llm_client() -> DeepSeekClient:
    global _client
    if _client is None:
        _client = DeepSeekClient()
    return _client

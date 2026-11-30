"""End-to-end RAG orchestration for TAXAI INTELLIGENCE.

Two public workflows, mirroring architecture.md:
  * ``ingest_pdf``         -> document ingestion pipeline
  * ``answer_question``    -> query processing pipeline

The pipeline is UI-agnostic so it can be driven by Streamlit, a CLI, or tests.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional

from config import settings
from core import guardrails
from core.context_builder import BuiltContext, build_context
from core.embeddings import get_embedder
from core.llm_client import (
    LLMError,
    LLMNotConfigured,
    get_llm_client,
)
from core.pdf_loader import PDFLoadError, extract_pages, pdf_name
from core.response_validator import ValidationResult, validate_answer
from core.retriever import Retriever
from core.text_utils import build_chunks
from core.vector_store import RetrievedChunk, VectorStore, get_vector_store
from utils.logger import logger


@dataclass
class IngestResult:
    source: str
    pages: int
    chunks: int
    vector_count: int
    replaced: int = 0  # chunks of an earlier version of this file that were removed


@dataclass
class AnswerResult:
    answer: str
    sources: List[dict]
    retrieved: List[RetrievedChunk]
    validation: Optional[ValidationResult] = None
    grounded: bool = True
    mode: str = "llm"  # "llm" | "extractive" | "no_context" | "blocked"
    error: Optional[str] = None
    usage: dict = field(default_factory=dict)
    guardrail: Optional[dict] = field(default_factory=dict)
    # The DeepSeek request/response for this answer (see LLMResult.trace);
    # None when no LLM call was attempted.
    llm_trace: Optional[dict] = None


class RAGPipeline:
    def __init__(self, store: Optional[VectorStore] = None) -> None:
        self.store = store or get_vector_store()
        self.embedder = get_embedder()
        self.retriever = Retriever(self.store)

    # ------------------------------------------------------------------ #
    # Ingestion
    # ------------------------------------------------------------------ #
    def ingest_pdf(self, file_obj) -> IngestResult:
        """Extract, chunk, embed, and store a single PDF."""
        source = pdf_name(file_obj)
        logger.info("Ingesting PDF: %s", source)

        pages = extract_pages(file_obj)
        chunks = build_chunks(
            pages,
            source=source,
            chunk_size=settings.CHUNK_SIZE,
            overlap=settings.CHUNK_OVERLAP,
        )
        if not chunks:
            raise PDFLoadError("Document produced no usable text chunks.")

        previous = self.store.source_count(source)
        written = self.store.add_chunks(chunks, self.embedder)  # replaces old
        total = self.store.count()
        logger.info(
            "Ingest complete: %s (%d pages, %d chunks, %d in store)",
            source, len(pages), written, total,
        )
        return IngestResult(
            source=source,
            pages=len(pages),
            chunks=written,
            vector_count=total,
            replaced=previous,
        )

    # ------------------------------------------------------------------ #
    # Query
    # ------------------------------------------------------------------ #
    def answer_question(
        self,
        question: str,
        top_k: Optional[int] = None,
        history: Optional[List[dict]] = None,
    ) -> AnswerResult:
        raw_question = (question or "").strip()

        # ---- INPUT GUARDRAILS ----------------------------------------- #
        input_decision = guardrails.check_input(raw_question)
        guardrail_meta = {
            "input_category": input_decision.category,
            "input_flags": input_decision.flags,
            "output_decision": "allow",
            "trust_score": 1.0,
        }
        if not input_decision.allowed:
            guardrails.audit(
                {
                    "event": "input_blocked",
                    "question": raw_question,
                    "category": input_decision.category,
                    "flags": input_decision.flags,
                }
            )
            return AnswerResult(
                answer=input_decision.message(),
                sources=[], retrieved=[], mode="blocked",
                grounded=False, guardrail=guardrail_meta,
            )

        question = raw_question
        if not question:
            return AnswerResult(
                answer="Please enter a question.",
                sources=[], retrieved=[], mode="no_context",
                grounded=False, guardrail=guardrail_meta,
            )

        if self.store.count() == 0:
            return AnswerResult(
                answer=(
                    "The knowledge base is empty. Please upload one or more "
                    "Income Tax PDF documents first."
                ),
                sources=[], retrieved=[], mode="no_context", grounded=False,
            )

        # EXPERIMENT: in GENERAL_MODE, non-tax questions are answered from the
        # model's own knowledge instead of being force-grounded to documents.
        if getattr(settings, "GENERAL_MODE", False) and not guardrails.is_tax_question(question):
            return self._general_answer(question, history, guardrail_meta)

        retrieved = self.retriever.retrieve(question, top_k=top_k)
        built = build_context(retrieved)

        if built.is_empty:
            # EXPERIMENT: in GENERAL_MODE, answer from the LLM's own knowledge
            # instead of refusing when no document context is relevant.
            if getattr(settings, "GENERAL_MODE", False):
                return self._general_answer(question, history, guardrail_meta)
            return AnswerResult(
                answer=(
                    "I could not find relevant information in the uploaded "
                    "documents for this question. Try rephrasing or uploading "
                    "the relevant source document."
                ),
                sources=[], retrieved=retrieved, mode="no_context",
                grounded=False,
            )

        try:
            llm = get_llm_client()
            result = llm.generate(question, built.text, history)
            validation = validate_answer(result.answer, built)
            grounded = validation.is_grounded or bool(validation.cited_tags)

            # ---- OUTPUT GUARDRAILS -------------------------------- #
            output = guardrails.grade_output(validation, result.answer)
            guardrail_meta.update(
                {
                    "output_decision": output.decision,
                    "trust_score": output.trust_score,
                    "output_reasons": output.reasons,
                }
            )
            guardrails.audit(
                {
                    "event": "answer",
                    "question": question,
                    "mode": "llm",
                    "decision": output.decision,
                    "trust_score": output.trust_score,
                    "sources": [c["tag"] for c in built.citations],
                }
            )

            if output.decision == "block":
                return AnswerResult(
                    answer=guardrails.blocked_answer(
                        "; ".join(output.reasons)
                    ),
                    sources=[], retrieved=built.used_chunks,
                    validation=validation, grounded=False,
                    mode="blocked", guardrail=guardrail_meta,
                    llm_trace=result.trace or None,
                )

            return AnswerResult(
                answer=result.answer,
                sources=built.citations,
                retrieved=built.used_chunks,
                validation=validation,
                grounded=grounded,
                mode="llm",
                usage={
                    "model": result.model,
                    "prompt_tokens": result.prompt_tokens,
                    "completion_tokens": result.completion_tokens,
                },
                guardrail=guardrail_meta,
                llm_trace=result.trace or None,
            )
        except LLMNotConfigured as exc:
            return self._extractive_fallback(
                built, reason=str(exc), retrieved=retrieved,
                guardrail=guardrail_meta,
            )
        except LLMError as exc:
            logger.error("LLM error, using extractive fallback: %s", exc)
            fallback = self._extractive_fallback(
                built, reason=str(exc), retrieved=retrieved,
                guardrail=guardrail_meta,
            )
            fallback.llm_trace = exc.trace  # the request that failed
            return fallback


    def _general_answer(
        self,
        question: str,
        history: Optional[List[dict]],
        guardrail_meta: dict,
    ) -> AnswerResult:
        """EXPERIMENT: answer from the LLM's own knowledge (GENERAL_MODE)."""
        try:
            llm = get_llm_client()
            result = llm.generate_general(question, history)
            return AnswerResult(
                answer=result.answer,
                sources=[],
                retrieved=[],
                grounded=False,
                mode="general",
                usage={
                    "model": result.model,
                    "prompt_tokens": result.prompt_tokens,
                    "completion_tokens": result.completion_tokens,
                },
                guardrail=guardrail_meta,
                llm_trace=result.trace or None,
            )
        except LLMNotConfigured as exc:
            return AnswerResult(
                answer=(
                    "I could not find relevant information in the uploaded "
                    "documents, and no LLM is configured to answer generally. "
                    f"({exc})"
                ),
                sources=[], retrieved=[], mode="no_context", grounded=False,
                guardrail=guardrail_meta,
            )
        except LLMError as exc:
            logger.error("General LLM error: %s", exc)
            return AnswerResult(
                answer=f"I could not answer that ({exc}).",
                sources=[], retrieved=[], mode="no_context", grounded=False,
                guardrail=guardrail_meta, llm_trace=exc.trace,
            )

    def _extractive_fallback(
        self,
        built: BuiltContext,
        reason: str,
        retrieved: List[RetrievedChunk],
        guardrail: Optional[dict] = None,
    ) -> AnswerResult:
        """Return grounded excerpts when the LLM is unavailable."""
        lines = [
            "> ⚠️ LLM is not available (" + reason + "). "
            "Showing the most relevant excerpts from the documents instead.\n"
        ]
        for cit, chunk in zip(built.citations, built.used_chunks):
            loc = []
            if chunk.page is not None:
                loc.append(f"p.{chunk.page}")
            if chunk.section:
                loc.append(f"Sec {chunk.section}")
            where = f" — {', '.join(loc)}" if loc else ""
            lines.append(
                f"**[{cit['tag']}] {chunk.source}{where}** "
                f"(score {chunk.score:.2f})\n\n{chunk.text.strip()}"
            )
        return AnswerResult(
            answer="\n\n".join(lines),
            sources=built.citations,
            retrieved=built.used_chunks,
            mode="extractive",
            grounded=True,
            error=reason,
            guardrail=guardrail or {},
        )


_pipeline: RAGPipeline | None = None


def get_pipeline() -> RAGPipeline:
    global _pipeline
    if _pipeline is None:
        _pipeline = RAGPipeline()
    return _pipeline

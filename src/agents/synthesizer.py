"""
Synthesizer — Final response generation from retrieved context.

Dedicated purely to producing the final, polished response for the
user. Integrates prompt compression and re-reading strategies.
"""

from __future__ import annotations

from typing import Any, Sequence

import dspy


# ── DSPy Signatures ────────────────────────────────────────────────────────


class GenerateAnswer(dspy.Signature):
    """Generate a comprehensive answer from retrieved context."""

    context: str = dspy.InputField(desc="Retrieved context passages")
    question: str = dspy.InputField(desc="The user's question")
    answer: str = dspy.OutputField(
        desc="A comprehensive, accurate answer based strictly on the context"
    )


class GenerateAnswerWithCitations(dspy.Signature):
    """Generate an answer with inline citations."""

    context: str = dspy.InputField(desc="Retrieved context passages with source labels")
    question: str = dspy.InputField(desc="The user's question")
    answer: str = dspy.OutputField(desc="Answer with inline [Source N] citations")
    confidence: str = dspy.OutputField(desc="Confidence level: high, medium, or low")


# ── Synthesizer ────────────────────────────────────────────────────────────


class Synthesizer:
    """Generates the final response from retrieved context and query.

    Supports basic and citation-aware answer generation using DSPy
    modules, with optional prompt compression and re-reading.
    """

    def __init__(self, use_citations: bool = True):
        self.use_citations = use_citations
        self._basic_gen = dspy.ChainOfThought(GenerateAnswer)
        self._cited_gen = dspy.ChainOfThought(GenerateAnswerWithCitations)

    def synthesize(
        self,
        query: str,
        context_passages: Sequence[str],
        sources: Sequence[str] | None = None,
        compress_fn: Any = None,
    ) -> dict[str, str]:
        """Generate a final answer from context.

        Args:
            query: User's question.
            context_passages: Retrieved text passages.
            sources: Optional source labels for citations.
            compress_fn: Optional callable for prompt compression
                (e.g. ``compress_prompt`` from ``prompt_utils``).

        Returns:
            Dict with ``answer`` and optionally ``confidence``.
        """
        # Build context string
        if sources and self.use_citations:
            context_parts = [
                f"[Source {i + 1}: {src}]\n{passage}"
                for i, (passage, src) in enumerate(zip(context_passages, sources))
            ]
        else:
            context_parts = list(context_passages)

        context = "\n\n---\n\n".join(context_parts)

        # Optional prompt compression
        if compress_fn:
            context = compress_fn(context)

        # Generate
        if self.use_citations and sources:
            result = self._cited_gen(context=context, question=query)
            return {
                "answer": result.answer,
                "confidence": result.confidence,
            }
        else:
            result = self._basic_gen(context=context, question=query)
            return {"answer": result.answer}

    def synthesize_with_rereading(
        self,
        query: str,
        context_passages: Sequence[str],
    ) -> dict[str, str]:
        """Generate using the Re-Reading strategy: interleave context
        with the question to keep the LLM focused.

        Args:
            query: User's question.
            context_passages: Retrieved passages.

        Returns:
            Dict with ``answer``.
        """
        # Interleave: context → question → context → question
        interleaved_parts = []
        for passage in context_passages:
            interleaved_parts.append(passage)
            interleaved_parts.append(f"[Reminder — Question: {query}]")

        context = "\n\n".join(interleaved_parts)
        result = self._basic_gen(context=context, question=query)
        return {"answer": result.answer}

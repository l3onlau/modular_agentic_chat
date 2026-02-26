"""
Prompt Engineer — On-the-fly prompt optimization using nano-models.

Uses lightweight models (e.g. SmolLM2) for micro-tasks like
prompt rewriting, query expansion, and instruction refinement.
"""

from __future__ import annotations

from typing import Any

import dspy


# ── DSPy Signatures ────────────────────────────────────────────────────────


class OptimizePrompt(dspy.Signature):
    """Rewrite a prompt to be clearer and more effective for a small LLM."""

    original_prompt: str = dspy.InputField(desc="The original prompt to optimize")
    task_context: str = dspy.InputField(
        desc="Brief description of what the prompt should accomplish"
    )
    optimized_prompt: str = dspy.OutputField(
        desc="A clearer, more concise version of the prompt"
    )


class ExpandQuery(dspy.Signature):
    """Expand a user query into multiple search-friendly reformulations."""

    query: str = dspy.InputField(desc="The original user query")
    expanded_queries: str = dspy.OutputField(
        desc="3 reformulated queries, one per line"
    )


# ── Prompt Engineer ────────────────────────────────────────────────────────


class PromptEngineer:
    """Uses a nano-model for on-the-fly prompt optimization.

    Can run on a dedicated lightweight LLM (SmolLM2, Phi, etc.)
    separate from the main generation model — or fall back to the
    primary LLM if no nano-model is available.

    When using a dedicated model, configure it via ``nano_lm``.
    """

    def __init__(self, nano_lm: Any = None):
        """
        Args:
            nano_lm: Optional ``dspy.LM`` instance for the nano-model.
                If ``None``, uses the default DSPy-configured LM.
        """
        self.nano_lm = nano_lm
        self._optimizer = dspy.Predict(OptimizePrompt)
        self._expander = dspy.Predict(ExpandQuery)

    def optimize_prompt(
        self,
        prompt: str,
        task_context: str = "RAG question answering",
    ) -> str:
        """Rewrite a prompt to be clearer and more effective.

        Args:
            prompt: The original prompt text.
            task_context: What the prompt should accomplish.

        Returns:
            Optimized prompt string.
        """
        ctx = dspy.context(lm=self.nano_lm) if self.nano_lm else _noop_context()
        with ctx:
            result = self._optimizer(
                original_prompt=prompt,
                task_context=task_context,
            )
        return result.optimized_prompt

    def expand_query(self, query: str) -> list[str]:
        """Generate multiple reformulations of a query for broader retrieval.

        Args:
            query: The original user query.

        Returns:
            List of expanded/reformulated queries.
        """
        ctx = dspy.context(lm=self.nano_lm) if self.nano_lm else _noop_context()
        with ctx:
            result = self._expander(query=query)
        return [
            q.strip() for q in result.expanded_queries.strip().split("\n") if q.strip()
        ]


class _noop_context:
    """No-op context manager when no nano LM is configured."""

    def __enter__(self):
        return self

    def __exit__(self, *args):
        pass

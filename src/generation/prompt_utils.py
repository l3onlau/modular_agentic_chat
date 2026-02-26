"""
Prompt Utilities — Compression, re-reading, and few-shot injection.

Implements LLMLingua-style prompt compression, re-reading context
interleaving, and dynamic few-shot example injection from the
evaluation dataset.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Sequence

from config import settings


# ── Prompt Compression ─────────────────────────────────────────────────────


def compress_prompt(
    text: str,
    target_ratio: float = 0.5,
) -> str:
    """Compress a prompt to reduce context window usage.

    Uses a heuristic sentence-importance scoring approach.
    For production, integrate LLMLingua or a similar compression
    model for better quality.

    Args:
        text: The full prompt text to compress.
        target_ratio: Target compression ratio (0.0–1.0).

    Returns:
        Compressed text.
    """
    sentences = text.split(". ")
    if len(sentences) <= 2:
        return text

    # Heuristic: score sentences by length + position importance
    scored = []
    for i, sent in enumerate(sentences):
        # Favour beginning and end; penalise very short filler
        position_weight = 1.0
        if i < 2 or i >= len(sentences) - 2:
            position_weight = 1.5
        length_weight = min(len(sent) / 50.0, 2.0)
        scored.append((position_weight * length_weight, i, sent))

    scored.sort(reverse=True)
    target_count = max(2, int(len(sentences) * target_ratio))
    kept_indices = sorted([s[1] for s in scored[:target_count]])
    return ". ".join(sentences[i] for i in kept_indices)


# ── Re-Reading ─────────────────────────────────────────────────────────────


def apply_rereading(
    context_passages: Sequence[str],
    question: str,
) -> str:
    """Interleave context with the question using the Re-Reading strategy.

    This keeps the LLM focused on the question by periodically
    reminding it what it needs to answer.

    Args:
        context_passages: Retrieved context passages.
        question: The user's question.

    Returns:
        Interleaved prompt string.
    """
    parts: list[str] = []
    reminder = f"[Question to answer: {question}]"

    for i, passage in enumerate(context_passages):
        parts.append(f"--- Context {i + 1} ---\n{passage}")
        parts.append(reminder)

    parts.append(f"\nBased on the above context, answer: {question}")
    return "\n\n".join(parts)


# ── Dynamic Few-Shot Injection ─────────────────────────────────────────────


def load_few_shot_examples(
    dataset_path: str | Path | None = None,
    max_examples: int = 3,
) -> list[dict[str, str]]:
    """Load few-shot examples from the evaluation dataset.

    Expects a JSONL file with ``question``, ``reference_answer`` fields.

    Args:
        dataset_path: Path to evaluation JSONL.
        max_examples: Maximum number of examples to include.

    Returns:
        List of ``{"question": ..., "answer": ...}`` dicts.
    """
    if dataset_path is None:
        dataset_path = Path(settings.DATA_PATH) / "evaluation" / "few_shot.jsonl"
    path = Path(dataset_path)
    if not path.exists():
        return []

    examples: list[dict[str, str]] = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            examples.append(
                {
                    "question": obj.get("question", ""),
                    "answer": obj.get("reference_answer", ""),
                }
            )
            if len(examples) >= max_examples:
                break

    return examples


def build_few_shot_prompt(
    question: str,
    examples: list[dict[str, str]] | None = None,
    preamble: str = "Answer the following question based on the provided context.",
) -> str:
    """Build a prompt with dynamic few-shot examples prepended.

    Args:
        question: The current question.
        examples: Few-shot examples (loaded separately or auto-loaded).
        preamble: Instruction preamble.

    Returns:
        Formatted prompt with examples.
    """
    if examples is None:
        examples = load_few_shot_examples()

    parts = [preamble, ""]

    for i, ex in enumerate(examples, 1):
        parts.append(f"Example {i}:")
        parts.append(f"Q: {ex['question']}")
        parts.append(f"A: {ex['answer']}")
        parts.append("")

    parts.append("Now answer:")
    parts.append(f"Q: {question}")
    parts.append("A:")
    return "\n".join(parts)

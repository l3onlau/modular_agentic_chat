"""
DSPy Optimizer — Automated prompt optimization and few-shot injection.

Wraps DSPy's optimization capabilities (BootstrapFewShot, MIPROv2)
to improve RAG pipeline accuracy over time using the evaluation dataset.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import dspy

from config import settings

logger = logging.getLogger(__name__)


# ── Evaluation Metric ──────────────────────────────────────────────────────


def answer_correctness_metric(
    example: dspy.Example, prediction: Any, trace=None
) -> float:
    """Simple overlap-based metric for evaluating answer quality.

    Computes token-level F1 between the predicted answer and the
    reference answer. Replace with a more sophisticated metric
    (e.g. NLI-based) for production use.
    """
    ref_answer = example.get("reference_answer", "").lower().split()
    pred_answer = getattr(prediction, "answer", "").lower().split()

    if not ref_answer or not pred_answer:
        return 0.0

    common = set(ref_answer) & set(pred_answer)
    precision = len(common) / len(pred_answer) if pred_answer else 0.0
    recall = len(common) / len(ref_answer) if ref_answer else 0.0

    if precision + recall == 0:
        return 0.0
    return 2 * (precision * recall) / (precision + recall)


# ── Dataset Loading ────────────────────────────────────────────────────────


def load_evaluation_dataset(
    path: str | Path | None = None,
) -> list[dspy.Example]:
    """Load evaluation examples from a JSONL file.

    Expected format per line::

        {"question": "...", "reference_answer": "...", "expected_state": "..."}

    Args:
        path: Path to the JSONL file. Defaults to
            ``data/evaluation/eval_dataset.jsonl``.

    Returns:
        List of ``dspy.Example`` instances.
    """
    if path is None:
        path = Path(settings.DATA_PATH) / "evaluation" / "eval_dataset.jsonl"
    path = Path(path)

    if not path.exists():
        logger.warning(f"Evaluation dataset not found: {path}")
        return []

    examples: list[dspy.Example] = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            examples.append(
                dspy.Example(
                    question=obj["question"],
                    reference_answer=obj.get("reference_answer", ""),
                ).with_inputs("question")
            )

    logger.info(f"Loaded {len(examples)} evaluation examples from {path}")
    return examples


# ── DSPy Optimizer ─────────────────────────────────────────────────────────


class DSPyOptimizer:
    """Wraps DSPy optimization to improve pipeline modules.

    Supports BootstrapFewShot for automatic few-shot example
    selection and can be extended to MIPROv2 for more advanced
    optimization.
    """

    def __init__(
        self,
        metric: Any = None,
        max_bootstrapped_demos: int = 3,
        max_labeled_demos: int = 5,
    ):
        self.metric = metric or answer_correctness_metric
        self.max_bootstrapped_demos = max_bootstrapped_demos
        self.max_labeled_demos = max_labeled_demos

    def optimize(
        self,
        program: dspy.Module,
        dataset: list[dspy.Example] | None = None,
        dataset_path: str | Path | None = None,
    ) -> dspy.Module:
        """Optimize a DSPy program using BootstrapFewShot.

        Args:
            program: The DSPy module to optimize.
            dataset: Evaluation examples (or auto-loaded from path).
            dataset_path: Path to evaluation JSONL.

        Returns:
            Optimized DSPy module with injected few-shot demos.
        """
        if dataset is None:
            dataset = load_evaluation_dataset(dataset_path)

        if not dataset:
            logger.warning("No evaluation data available — skipping optimization")
            return program

        # Split into train/dev
        split = max(1, int(len(dataset) * 0.7))
        trainset = dataset[:split]
        devset = dataset[split:]

        logger.info(
            f"Optimizing with {len(trainset)} train / {len(devset)} dev examples"
        )

        optimizer = dspy.BootstrapFewShot(
            metric=self.metric,
            max_bootstrapped_demos=self.max_bootstrapped_demos,
            max_labeled_demos=self.max_labeled_demos,
        )

        optimized = optimizer.compile(program, trainset=trainset)
        logger.info("Optimization complete")
        return optimized

    def evaluate(
        self,
        program: dspy.Module,
        dataset: list[dspy.Example] | None = None,
        dataset_path: str | Path | None = None,
    ) -> dict[str, float]:
        """Evaluate a DSPy program on the evaluation dataset.

        Args:
            program: The DSPy module to evaluate.
            dataset: Evaluation examples.
            dataset_path: Path to evaluation JSONL.

        Returns:
            Dict with ``score`` and ``num_examples``.
        """
        if dataset is None:
            dataset = load_evaluation_dataset(dataset_path)

        if not dataset:
            return {"score": 0.0, "num_examples": 0}

        evaluator = dspy.Evaluate(
            devset=dataset,
            metric=self.metric,
            display_progress=True,
        )
        score = evaluator(program)

        return {
            "score": score,
            "num_examples": len(dataset),
        }

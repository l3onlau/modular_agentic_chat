"""
NLI Judge — Hallucination detection via Natural Language Inference.

Uses a lightweight NLI model (e.g. ModernBERT-base-nli, DeBERTa-v3-xsmall, DeBERTa-v3-large-mnli-fever-anli-ling-wanli)
on CPU to check entailment/contradiction between generated answers and
retrieved evidence.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Sequence

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from config import settings

logger = logging.getLogger(__name__)


@dataclass
class JudgmentResult:
    """Result of an NLI judgment."""

    label: str  # "entailment", "contradiction", or "neutral"
    score: float  # Confidence score for the predicted label
    scores: dict[str, float]  # Full score distribution
    passed: bool  # Whether the entailment score meets the threshold


class NLIJudge:
    """NLI-based judge for hallucination detection.

    Checks whether a generated claim is entailed by, contradicts,
    or is neutral to the source evidence. If the entailment score
    falls below the threshold, the output is flagged.

    Runs entirely on CPU for zero-VRAM overhead.
    """

    # Standard NLI label mapping (may vary by model)
    LABEL_MAP = {0: "entailment", 1: "neutral", 2: "contradiction"}

    def __init__(
        self,
        model_name: str | None = None,
        threshold: float | None = None,
        device: str = "cpu",
    ):
        self.model_name = model_name or settings.HF_NLI_MODEL
        self.threshold = threshold if threshold is not None else settings.NLI_THRESHOLD
        self.device = device
        self._tokenizer: AutoTokenizer | None = None
        self._model: AutoModelForSequenceClassification | None = None

    def _load(self) -> None:
        """Lazy-load model and tokenizer."""
        if self._model is not None:
            return
        logger.info(f"Loading NLI model: {self.model_name}")
        self._tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        self._model = AutoModelForSequenceClassification.from_pretrained(
            self.model_name,
        ).to(self.device)
        self._model.eval()

        # Detect label mapping from model config
        if hasattr(self._model.config, "id2label"):
            self.LABEL_MAP = {
                int(k): v.lower() for k, v in self._model.config.id2label.items()
            }

    def judge(self, claim: str, evidence: str) -> JudgmentResult:
        """Judge whether a claim is entailed by the evidence.

        Args:
            claim: The generated answer/claim to verify.
            evidence: The source evidence (retrieved context).

        Returns:
            ``JudgmentResult`` with labels and scores.
        """
        self._load()
        assert self._tokenizer is not None and self._model is not None

        inputs = self._tokenizer(
            evidence,
            claim,
            return_tensors="pt",
            truncation=True,
            max_length=512,
            padding=True,
        ).to(self.device)

        with torch.no_grad():
            logits = self._model(**inputs).logits
            probs = torch.softmax(logits, dim=-1)[0]

        scores = {
            self.LABEL_MAP.get(i, f"label_{i}"): probs[i].item()
            for i in range(len(probs))
        }

        predicted_idx = probs.argmax().item()
        predicted_label = self.LABEL_MAP.get(predicted_idx, "unknown")
        entailment_score = scores.get("entailment", 0.0)

        return JudgmentResult(
            label=predicted_label,
            score=probs[predicted_idx].item(),
            scores=scores,
            passed=entailment_score >= self.threshold,
        )

    def judge_multi(
        self,
        claim: str,
        evidence_passages: Sequence[str],
    ) -> JudgmentResult:
        """Judge a claim against multiple evidence passages.

        Returns the result with the highest entailment score.

        Args:
            claim: The generated claim.
            evidence_passages: Multiple evidence passages.

        Returns:
            Best ``JudgmentResult`` across all passages.
        """
        results = [self.judge(claim, evidence) for evidence in evidence_passages]
        return max(results, key=lambda r: r.scores.get("entailment", 0.0))

    def unload(self) -> None:
        """Free model from memory (for FSM-based management)."""
        self._model = None
        self._tokenizer = None
        torch.cuda.empty_cache()

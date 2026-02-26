"""
Cross-Encoder Reranker — CPU-based reranking for zero-VRAM overhead.

Loads a cross-encoder (e.g. Qwen3-Reranker-0.6B-seq-cls, bge-reranker-v2-m3) on
the CPU and scores query-document pairs for high-accuracy reranking.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from config import settings


@dataclass
class RankedDocument:
    """A document with its reranking score."""

    text: str
    score: float
    original_index: int


class CrossEncoderReranker:
    """Cross-encoder reranker that runs entirely on CPU.

    Scores (query, document) pairs and returns documents sorted by
    relevance. Designed for zero-VRAM overhead reranking.
    """

    def __init__(
        self,
        model_name: str | None = None,
        device: str = "cpu",
    ):
        self.model_name = model_name or settings.HF_RERANKER
        self.device = device
        self._tokenizer: AutoTokenizer | None = None
        self._model: AutoModelForSequenceClassification | None = None

    def _load(self) -> None:
        """Lazy-load model and tokenizer on first use."""
        if self._model is not None:
            return
        self._tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        self._model = AutoModelForSequenceClassification.from_pretrained(
            self.model_name,
        ).to(self.device)
        self._model.eval()

    def score_pairs(
        self,
        query: str,
        documents: Sequence[str],
    ) -> list[float]:
        """Score each (query, document) pair.

        Args:
            query: The search query.
            documents: Candidate documents to score.

        Returns:
            List of relevance scores (higher = more relevant).
        """
        self._load()
        assert self._tokenizer is not None and self._model is not None

        scores: list[float] = []
        for doc in documents:
            inputs = self._tokenizer(
                query,
                doc,
                return_tensors="pt",
                truncation=True,
                max_length=512,
                padding=True,
            ).to(self.device)

            with torch.no_grad():
                logits = self._model(**inputs).logits
                # For models with single logit output
                score = (
                    logits.squeeze().item()
                    if logits.numel() == 1
                    else logits[0, 0].item()
                )
                scores.append(score)

        return scores

    def rerank(
        self,
        query: str,
        documents: Sequence[str],
        top_n: int | None = None,
    ) -> list[RankedDocument]:
        """Rerank documents by relevance to query.

        Args:
            query: The search query.
            documents: Candidate documents.
            top_n: Number of top documents to return (default from config).

        Returns:
            Sorted list of ``RankedDocument`` instances.
        """
        top_n = top_n or settings.RERANK_TOP_N
        scores = self.score_pairs(query, documents)

        ranked = [
            RankedDocument(text=doc, score=score, original_index=i)
            for i, (doc, score) in enumerate(zip(documents, scores))
        ]
        ranked.sort(key=lambda r: r.score, reverse=True)
        return ranked[:top_n]

    def unload(self) -> None:
        """Free model from memory (for FSM-based resource management)."""
        self._model = None
        self._tokenizer = None
        torch.cuda.empty_cache()

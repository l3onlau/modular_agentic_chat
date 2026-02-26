"""
Bi-Encoder — Dense vector embedding interface for retrieval.

Wraps the Ollama embedding model (qwen3-embedding) and provides
utility methods for encoding queries and documents.
"""

from __future__ import annotations

from typing import Sequence

import ollama as ollama_lib

from config import settings


class BiEncoder:
    """Bi-encoder embedding interface backed by Ollama.

    Uses the model specified in ``settings.OLLAMA_EMBEDDER`` to produce
    dense vector representations for both queries and documents.
    """

    def __init__(
        self,
        model: str | None = None,
        base_url: str | None = None,
    ):
        self.model = model or settings.OLLAMA_EMBEDDER
        self.base_url = base_url or settings.OLLAMA_API_BASE
        self._client = ollama_lib.Client(host=self.base_url)

    def encode(self, texts: str | Sequence[str]) -> list[list[float]]:
        """Encode one or more texts into dense vectors.

        Args:
            texts: A single string or a sequence of strings.

        Returns:
            List of embedding vectors (one per input text).
        """
        if isinstance(texts, str):
            texts = [texts]
        response = self._client.embed(model=self.model, input=list(texts))
        return response["embeddings"]

    def encode_query(self, query: str) -> list[float]:
        """Encode a single query string.

        Args:
            query: The search query.

        Returns:
            A single embedding vector.
        """
        return self.encode(query)[0]

    def encode_documents(self, documents: Sequence[str]) -> list[list[float]]:
        """Encode a batch of documents.

        Args:
            documents: Sequence of document texts.

        Returns:
            List of embedding vectors.
        """
        return self.encode(documents)

    @property
    def dimension(self) -> int | None:
        """Return embedding dimension by running a test encode.

        Returns ``None`` if the model is unavailable.
        """
        try:
            vec = self.encode_query("dimension probe")
            return len(vec)
        except Exception:
            return None

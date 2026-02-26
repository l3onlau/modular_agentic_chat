"""
Search Strategies — Hybrid Search, Small-to-Big Retrieval, Step-Back Prompting.

Implements the core retrieval patterns from the Edge-Optimized RAG recipe.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Any, Sequence

import bm25s
import dspy
import chromadb

from config import settings
from src.retrieval.cross_encoder import CrossEncoderReranker


# ── Data Models ────────────────────────────────────────────────────────────


@dataclass
class RetrievedDocument:
    """Unified result from any retrieval strategy."""

    text: str
    score: float = 0.0
    source: str = ""
    metadata: dict = field(default_factory=dict)


# ── Hybrid Search ──────────────────────────────────────────────────────────


class HybridSearcher:
    """Combine dense (ChromaDB vector) and sparse (BM25S) retrieval.

    Results are merged using Reciprocal Rank Fusion (RRF) with
    configurable weights for each signal.
    """

    def __init__(
        self,
        collection: chromadb.Collection | None = None,
        bm25_path: str | None = None,
        vector_weight: float | None = None,
        bm25_weight: float | None = None,
    ):
        self.collection = collection
        self.bm25_path = bm25_path or os.path.join(settings.DB_PATH, "bm25_index")
        self.vector_weight = vector_weight or settings.VECTOR_WEIGHT
        self.bm25_weight = bm25_weight or settings.BM25_WEIGHT

    # -- Indexing -----------------------------------------------------------

    def index(self, documents: Sequence[str], ids: Sequence[str]) -> None:
        """Index documents into both ChromaDB and BM25S.

        Args:
            documents: List of document texts.
            ids: Corresponding document IDs.
        """
        if self.collection is not None:
            self.collection.add(documents=list(documents), ids=list(ids))

        tokenized = bm25s.tokenize(list(documents), stopwords="en")
        retriever = bm25s.BM25()
        retriever.index(tokenized)
        retriever.save(self.bm25_path, corpus=list(documents))

    # -- Querying -----------------------------------------------------------

    def search(
        self,
        query: str,
        top_k: int | None = None,
    ) -> list[RetrievedDocument]:
        """Perform hybrid search merging vector and keyword results.

        Args:
            query: The search query.
            top_k: Number of results to return (default from config).

        Returns:
            Merged and scored list of retrieved documents.
        """
        top_k = top_k or settings.TOP_K

        # 1. Vector search via ChromaDB
        vector_results: list[RetrievedDocument] = []
        if self.collection is not None:
            vr = self.collection.query(query_texts=[query], n_results=top_k)
            for doc, meta, dist in zip(
                vr.get("documents", [[]])[0],
                vr.get("metadatas", [[]])[0],
                vr.get("distances", [[]])[0],
            ):
                vector_results.append(
                    RetrievedDocument(text=doc, score=1.0 / (1.0 + dist), metadata=meta)
                )

        # 2. Keyword search via BM25S
        bm25_results: list[RetrievedDocument] = []
        if os.path.exists(self.bm25_path):
            retriever = bm25s.BM25.load(self.bm25_path, load_corpus=True)
            tokens = bm25s.tokenize(query)
            docs_out, scores_out = retriever.retrieve(tokens, k=top_k)
            for doc, score in zip(docs_out[0], scores_out[0]):
                text = doc if isinstance(doc, str) else str(doc)
                bm25_results.append(RetrievedDocument(text=text, score=float(score)))

        # 3. Merge using Reciprocal Rank Fusion
        return self._rrf_merge(vector_results, bm25_results, top_k)

    def _rrf_merge(
        self,
        vector_results: list[RetrievedDocument],
        bm25_results: list[RetrievedDocument],
        top_k: int,
        rrf_k: int = 60,
    ) -> list[RetrievedDocument]:
        """Reciprocal Rank Fusion to combine two ranked lists."""
        score_map: dict[str, float] = {}
        doc_map: dict[str, RetrievedDocument] = {}

        for rank, doc in enumerate(vector_results):
            key = doc.text[:200]  # Use text prefix as dedup key
            rrf_score = self.vector_weight / (rrf_k + rank + 1)
            score_map[key] = score_map.get(key, 0.0) + rrf_score
            doc_map[key] = doc

        for rank, doc in enumerate(bm25_results):
            key = doc.text[:200]
            rrf_score = self.bm25_weight / (rrf_k + rank + 1)
            score_map[key] = score_map.get(key, 0.0) + rrf_score
            if key not in doc_map:
                doc_map[key] = doc

        # Sort by fused score
        sorted_keys = sorted(score_map, key=score_map.get, reverse=True)  # type: ignore[arg-type]
        results = []
        for key in sorted_keys[:top_k]:
            doc = doc_map[key]
            doc.score = score_map[key]
            results.append(doc)
        return results


# ── Small-to-Big Retrieval ─────────────────────────────────────────────────


class SmallToBigRetriever:
    """Sentence-window retrieval: match on small chunks, expand context.

    Fetches narrow chunks for precision matching, then retrieves
    surrounding context (parent / sibling chunks) to feed a richer
    window to the LLM.
    """

    def __init__(
        self,
        searcher: HybridSearcher,
        reranker: CrossEncoderReranker | None = None,
        window_size: int = 1,
    ):
        self.searcher = searcher
        self.reranker = reranker
        self.window_size = window_size
        self._chunk_store: dict[str, str] = {}

    def register_chunks(self, chunks: dict[str, str]) -> None:
        """Register chunk_id → text mapping for window expansion.

        Args:
            chunks: Mapping of ``chunk_id`` to full text.
        """
        self._chunk_store.update(chunks)

    def retrieve(
        self,
        query: str,
        top_k: int | None = None,
    ) -> list[RetrievedDocument]:
        """Retrieve with expanded context windows.

        Args:
            query: Search query.
            top_k: Number of final results.

        Returns:
            Documents with expanded context.
        """
        top_k = top_k or settings.TOP_K
        base_results = self.searcher.search(query, top_k=top_k * 2)

        # Optionally rerank
        if self.reranker:
            ranked = self.reranker.rerank(
                query,
                [r.text for r in base_results],
                top_n=top_k,
            )
            base_results = [
                RetrievedDocument(text=r.text, score=r.score) for r in ranked
            ]

        # Expand context windows using the chunk store
        expanded: list[RetrievedDocument] = []
        for doc in base_results[:top_k]:
            expanded_text = self._expand_window(doc.text)
            expanded.append(
                RetrievedDocument(
                    text=expanded_text,
                    score=doc.score,
                    source=doc.source,
                    metadata=doc.metadata,
                )
            )

        return expanded

    def _expand_window(self, matched_text: str) -> str:
        """Expand a matched chunk by concatenating neighbouring chunks.

        Looks up the chunk in the store by matching its text content,
        then concatenates ``window_size`` chunks before and after it.

        Args:
            matched_text: The text of the matched chunk.

        Returns:
            Expanded text with surrounding context.
        """
        if not self._chunk_store:
            return matched_text

        # Build an ordered list of (chunk_id, text) for positional lookup
        ordered = list(self._chunk_store.items())
        matched_idx: int | None = None

        # Find the chunk by text prefix match (metadata-prepended chunks
        # may not match exactly, so use a substring check)
        for idx, (cid, text) in enumerate(ordered):
            if text in matched_text or matched_text in text:
                matched_idx = idx
                break

        if matched_idx is None:
            return matched_text

        # Gather the window: [matched_idx - window_size, matched_idx + window_size]
        start = max(0, matched_idx - self.window_size)
        end = min(len(ordered), matched_idx + self.window_size + 1)

        window_texts = [ordered[i][1] for i in range(start, end)]
        return "\n\n".join(window_texts)


# ── Step-Back Prompting ────────────────────────────────────────────────────


class StepBackPrompter:
    """Generate abstracted, higher-level queries before retrieval.

    Instead of HyDE (which struggles with smaller models), this
    approach extracts the core concept from a query and uses it to
    broaden retrieval — highly effective for 4B-class models.
    """

    STEP_BACK_TEMPLATE = (
        "Given the following specific question, generate a more general, "
        "abstract question that captures the underlying concept.\n\n"
        "Original question: {query}\n\n"
        "Step-back question:"
    )

    def __init__(self, llm_generate: Any = None):
        """
        Args:
            llm_generate: A callable ``(prompt: str) -> str`` that
                calls the LLM. If ``None``, you must supply it via
                ``generate()``.
        """
        self._llm_generate = llm_generate

    def generate_step_back_query(
        self,
        query: str,
        llm_generate: Any = None,
    ) -> str:
        """Produce a step-back abstraction of the given query.

        Args:
            query: The user's original query.
            llm_generate: Override LLM callable.

        Returns:
            A higher-level, abstractified query string.
        """
        gen_fn = llm_generate or self._llm_generate
        if gen_fn is None:
            raise ValueError("No LLM generate function provided.")

        prompt = self.STEP_BACK_TEMPLATE.format(query=query)
        return gen_fn(prompt).strip()

    def retrieve_with_step_back(
        self,
        query: str,
        searcher: HybridSearcher,
        llm_generate: Any = None,
        top_k: int | None = None,
    ) -> list[RetrievedDocument]:
        """Retrieve using both the original and step-back query.

        Args:
            query: User's original query.
            searcher: The hybrid searcher to use.
            llm_generate: LLM callable.
            top_k: Number of results per query branch.

        Returns:
            Combined, deduplicated results from both queries.
        """
        top_k = top_k or settings.TOP_K

        # Original query results
        original_results = searcher.search(query, top_k=top_k)

        # Step-back query results
        step_back_q = self.generate_step_back_query(query, llm_generate)
        step_back_results = searcher.search(step_back_q, top_k=top_k)

        # Deduplicate by text prefix
        seen: set[str] = set()
        merged: list[RetrievedDocument] = []
        for doc in original_results + step_back_results:
            key = doc.text[:200]
            if key not in seen:
                seen.add(key)
                merged.append(doc)

        return merged[:top_k]


# ── Self-Querying (Metadata Extraction) ────────────────────────────────────


class ExtractMetadataFilters(dspy.Signature):
    """Extract metadata filters from a user query for self-querying retrieval."""

    query: str = dspy.InputField(desc="The user's natural-language query")
    source_filter: str = dspy.OutputField(
        desc="Source/document name to filter on, or 'none' if not specified"
    )
    section_filter: str = dspy.OutputField(
        desc="Section/topic to filter on, or 'none' if not specified"
    )


class SelfQueryExtractor:
    """Extract metadata filters from queries for pre-retrieval filtering.

    Uses the LLM to parse user queries for implicit metadata constraints
    (e.g. 'from the installation guide' → source filter) and applies
    them as ChromaDB where-clauses before vector search.
    """

    def __init__(self):
        self._extractor = dspy.Predict(ExtractMetadataFilters)

    def extract_filters(self, query: str) -> dict[str, Any]:
        """Extract metadata filters from a query.

        Args:
            query: The user's natural-language query.

        Returns:
            Dict of ``{"where": ...}`` filters for ChromaDB, or
            empty dict if no filters were extracted.
        """
        result = self._extractor(query=query)

        where_clauses: list[dict[str, Any]] = []

        source = result.source_filter.strip().lower()
        if source and source != "none":
            where_clauses.append({"source": {"$eq": source}})

        section = result.section_filter.strip().lower()
        if section and section != "none":
            where_clauses.append({"section": {"$contains": section}})

        if not where_clauses:
            return {}
        if len(where_clauses) == 1:
            return {"where": where_clauses[0]}
        return {"where": {"$and": where_clauses}}

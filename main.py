"""
Edge-Optimized Agentic RAG — Main Entry Point

Orchestrates the full pipeline:
  Ingestion → Retrieval → Routing → Generation → Evaluation

Targets a 4.8GB VRAM / 12GB RAM budget with dynamic model management.
"""

from __future__ import annotations

import logging
import os

import chromadb
import dspy
from chromadb.utils.embedding_functions.ollama_embedding_function import (
    OllamaEmbeddingFunction,
)

from config import settings

# ── Logging ────────────────────────────────────────────────────────────────

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(name)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger(__name__)


# ── Core Infrastructure ───────────────────────────────────────────────────


def init_embedding_function() -> OllamaEmbeddingFunction:
    """Initialize the Ollama embedding function."""
    return OllamaEmbeddingFunction(
        url=settings.OLLAMA_API_BASE,
        model_name=settings.OLLAMA_EMBEDDER,
    )


def init_chromadb(ef: OllamaEmbeddingFunction) -> chromadb.Collection:
    """Initialize ChromaDB persistent client and collection."""
    db_path = os.path.join(settings.DB_PATH, "chroma")
    os.makedirs(db_path, exist_ok=True)
    client = chromadb.PersistentClient(path=db_path)
    return client.get_or_create_collection(
        name="rag_collection",
        embedding_function=ef,
    )


def init_dspy(ef: OllamaEmbeddingFunction) -> None:
    """Configure DSPy with the Ollama LLM and embedding function."""
    dspy.configure(
        lm=dspy.LM(
            "ollama_chat/" + settings.OLLAMA_LLM,
            api_base=settings.OLLAMA_API_BASE,
        ),
        embedding=ef,
    )


# ── Pipeline Components ───────────────────────────────────────────────────


def build_pipeline() -> dict:
    """Wire up all pipeline components and return them as a dict.

    Returns:
        Dictionary of initialized pipeline components.
    """
    from src.agents.fsm_manager import FSMManager, ModelState
    from src.agents.prompt_engineer import PromptEngineer
    from src.agents.router import Router
    from src.agents.synthesizer import Synthesizer
    from src.agents.tool_caller import create_default_tool_caller
    from src.evaluation.dspy_optimizer import DSPyOptimizer
    from src.evaluation.nli_judge import NLIJudge
    from src.generation.format_enforcer import FormatEnforcer
    from src.generation.llm_client import LLMClient
    from src.ingestion.document_processor import DocumentProcessor
    from src.retrieval.bi_encoder import BiEncoder
    from src.retrieval.cross_encoder import CrossEncoderReranker
    from src.retrieval.search_strategies import (
        HybridSearcher,
        SmallToBigRetriever,
        StepBackPrompter,
    )

    # 1. Core infra
    ef = init_embedding_function()
    collection = init_chromadb(ef)
    init_dspy(ef)

    # 2. Ingestion
    doc_processor = DocumentProcessor()

    # 3. Retrieval
    bi_encoder = BiEncoder()
    reranker = CrossEncoderReranker(device="cpu")

    bm25_path = os.path.join(settings.DB_PATH, "bm25_index")
    hybrid_searcher = HybridSearcher(
        collection=collection,
        bm25_path=bm25_path,
    )
    s2b_retriever = SmallToBigRetriever(
        searcher=hybrid_searcher,
        reranker=reranker,
    )
    step_back = StepBackPrompter()

    # 4. Generation
    llm_client = LLMClient()
    format_enforcer = FormatEnforcer(llm_client=llm_client)

    # 5. Agents
    router = Router()
    tool_caller = create_default_tool_caller()
    synthesizer = Synthesizer()
    prompt_engineer = PromptEngineer()

    # 6. Evaluation
    nli_judge = NLIJudge(device="cpu")
    dspy_optimizer = DSPyOptimizer()

    # 7. FSM — register model loaders for dynamic management
    fsm = FSMManager()
    fsm.register_loader(
        ModelState.RERANKER_LOADED,
        loader=lambda: reranker._load() or reranker,
        unloader=reranker.unload,
    )
    fsm.register_loader(
        ModelState.NLI_LOADED,
        loader=lambda: nli_judge._load() or nli_judge,
        unloader=nli_judge.unload,
    )

    logger.info("Pipeline initialized successfully")

    return {
        "doc_processor": doc_processor,
        "bi_encoder": bi_encoder,
        "reranker": reranker,
        "hybrid_searcher": hybrid_searcher,
        "s2b_retriever": s2b_retriever,
        "step_back": step_back,
        "llm_client": llm_client,
        "format_enforcer": format_enforcer,
        "router": router,
        "tool_caller": tool_caller,
        "synthesizer": synthesizer,
        "prompt_engineer": prompt_engineer,
        "nli_judge": nli_judge,
        "dspy_optimizer": dspy_optimizer,
        "fsm": fsm,
        "collection": collection,
    }


# ── Query Pipeline ─────────────────────────────────────────────────────────


def query(pipeline: dict, user_query: str) -> dict:
    """Run a full RAG query through the pipeline.

    Steps:
      1. Route the query
      2. Dispatch based on route (retrieval, web_search, direct, clarify)
      3. Generate answer
      4. Judge for hallucinations (NLI)
      5. Retry with re-reading if NLI fails (corrective RAG)

    Args:
        pipeline: The initialized pipeline dict from ``build_pipeline()``.
        user_query: The user's natural-language question.

    Returns:
        Dict with ``answer``, ``route``, ``judgment``, and metadata.
    """
    from src.agents.router import RouteType

    # Step 1: Route
    route_type, reasoning = pipeline["router"].route(user_query)
    logger.info(f"Route: {route_type.value} — {reasoning}")

    # Step 2: Dispatch based on route
    if route_type == RouteType.CLARIFY:
        return {
            "answer": f"I need more information to answer your question. {reasoning}",
            "route": route_type.value,
            "route_reasoning": reasoning,
            "judgment": None,
            "context_count": 0,
        }

    if route_type == RouteType.DIRECT:
        # Direct LLM answer without retrieval
        answer_text = pipeline["llm_client"].generate(
            f"Answer the following question concisely:\n\n{user_query}"
        )
        return {
            "answer": answer_text,
            "route": route_type.value,
            "route_reasoning": reasoning,
            "judgment": None,
            "context_count": 0,
        }

    if route_type == RouteType.WEB_SEARCH:
        # Use tool caller for web search
        tool_result = pipeline["tool_caller"].call("web_search", query=user_query)
        if tool_result.success and tool_result.data:
            context_texts = [
                r.get("snippet", "") for r in tool_result.data if r.get("snippet")
            ]
        else:
            # Fallback to local retrieval if web search fails
            logger.warning("Web search failed, falling back to local retrieval")
            context_texts = _retrieve_context(pipeline, user_query)
    else:
        # RETRIEVAL (default)
        context_texts = _retrieve_context(pipeline, user_query)

    # Step 3: Synthesize answer
    answer_result = pipeline["synthesizer"].synthesize(
        query=user_query,
        context_passages=context_texts,
    )

    # Step 4: NLI Judge
    answer_text = answer_result.get("answer", "")
    judgment = None
    nli_disclaimer = ""
    if context_texts and answer_text:
        judgment = pipeline["nli_judge"].judge_multi(answer_text, context_texts)
        logger.info(f"NLI judgment: {judgment.label} (passed={judgment.passed})")

        # Step 5: Corrective retry loop (configurable limit)
        max_retries = settings.MAX_NLI_RETRIES
        best_answer = answer_text
        best_judgment = judgment
        attempt = 0

        while not best_judgment.passed and attempt < max_retries:
            attempt += 1
            logger.info(
                f"NLI check failed — retry {attempt}/{max_retries} "
                f"(strategy: {'re-reading' if attempt % 2 == 1 else 'compressed'})"
            )

            if attempt % 2 == 1:
                # Odd attempts: re-reading strategy
                retry_result = pipeline["synthesizer"].synthesize_with_rereading(
                    query=user_query,
                    context_passages=context_texts,
                )
            else:
                # Even attempts: compressed prompt strategy
                from src.generation.prompt_utils import compress_prompt

                retry_result = pipeline["synthesizer"].synthesize(
                    query=user_query,
                    context_passages=context_texts,
                    compress_fn=compress_prompt,
                )

            retry_text = retry_result.get("answer", "")
            if not retry_text:
                continue

            retry_judgment = pipeline["nli_judge"].judge_multi(
                retry_text, context_texts
            )
            logger.info(
                f"Retry {attempt} NLI: {retry_judgment.label} "
                f"(passed={retry_judgment.passed})"
            )

            # Keep whichever scores highest on entailment
            if retry_judgment.passed or retry_judgment.scores.get(
                "entailment", 0
            ) > best_judgment.scores.get("entailment", 0):
                best_answer = retry_text
                best_judgment = retry_judgment

        answer_text = best_answer
        judgment = best_judgment

        # Graceful fallback: add disclaimer if all retries exhausted
        if not judgment.passed:
            nli_disclaimer = (
                "\n\n⚠️ Note: This answer could not be fully verified against "
                "the source material. Please verify the information independently."
            )
            logger.warning(
                f"All {max_retries} NLI retries exhausted — "
                f"returning best answer with disclaimer"
            )

    return {
        "answer": answer_text + nli_disclaimer,
        "route": route_type.value,
        "route_reasoning": reasoning,
        "judgment": (
            {
                "label": judgment.label,
                "passed": judgment.passed,
                "scores": judgment.scores,
            }
            if judgment
            else None
        ),
        "context_count": len(context_texts),
        "verified": judgment.passed if judgment else None,
    }


def _retrieve_context(pipeline: dict, user_query: str) -> list[str]:
    """Retrieve and rerank context passages.

    Args:
        pipeline: The initialized pipeline dict.
        user_query: The search query.

    Returns:
        List of context text strings.
    """
    results = pipeline["hybrid_searcher"].search(user_query, top_k=settings.TOP_K)
    context_texts = [r.text for r in results]

    if context_texts and pipeline.get("reranker"):
        ranked = pipeline["reranker"].rerank(
            user_query,
            context_texts,
            top_n=settings.RERANK_TOP_N,
        )
        context_texts = [r.text for r in ranked]

    return context_texts


# ── Entry Point ────────────────────────────────────────────────────────────


def main():
    from prompt_toolkit import PromptSession
    from prompt_toolkit.completion import NestedCompleter, PathCompleter
    from prompt_toolkit.history import InMemoryHistory

    """Main entry point — build pipeline and run interactive loop."""
    logger.info("Initializing Edge-Optimized Agentic RAG pipeline...")
    pipeline = build_pipeline()

    # Initialize the completer, session and history
    completer = NestedCompleter.from_nested_dict(
        {
            "index": PathCompleter(expanduser=True),
            "quit": None,
        }
    )

    # Initialize the session with the completer
    session = PromptSession(
        completer=completer,
        complete_style="COMPLETION_MENU",
        complete_while_typing=True,
        history=InMemoryHistory(),
    )

    print("\n" + "=" * 60)
    print("  Edge-Optimized Agentic RAG")
    print("  Type 'quit' or press Ctrl-D to exit")
    print("  Type 'index <filepath>' to ingest a file")
    print("=" * 60 + "\n")

    while True:
        try:
            user_input = session.prompt("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            break

        if not user_input:
            continue

        if user_input.lower() == "quit":
            print("Goodbye!")
            break

        # Ingest command
        if user_input.lower().startswith("index "):
            filepath = user_input[6:].strip()
            try:
                doc = pipeline["doc_processor"].process_file(filepath)
                texts = [c.text for c in doc.chunks]
                ids = [c.chunk_id for c in doc.chunks]
                pipeline["hybrid_searcher"].index(texts, ids)
                print(f"Indexed {len(doc.chunks)} chunks from {filepath}")
            except Exception as e:
                print(f"Error indexing: {e}")
            continue

        # Query
        try:
            result = query(pipeline, user_input)
            print(f"\nAssistant: {result['answer']}")
            if result.get("judgment"):
                j = result["judgment"]
                status = "✓ Passed" if j["passed"] else "✗ Failed"
                print(f"  [NLI: {j['label']} | {status}]")
            print()
        except Exception as e:
            logger.error(f"Query error: {e}", exc_info=True)
            print(f"Error: {e}\n")


if __name__ == "__main__":
    main()

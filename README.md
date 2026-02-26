# Modular Agentic Chat

> [!CAUTION]
> **Project Status: Work in Progress (WIP).** This project is currently under active development and is **not feature-complete.** Because many components are experimental, certain integrated tools and scripts are **not safe for general or production use.** Use with extreme caution in a isolated environment.

A complete agentic RAG pipeline designed to run on edge hardware with a **4.8GB VRAM / 8GB RAM** budget. Minimizes hallucinations through strict routing, NLI-based judging, and structured output enforcement.

## Architecture

This project is built based on the architecture and implementation logic detailed in the following recipe:
**[Edge-Optimized Agentic RAG Recipe](https://github.com/l3onlau/cookbooks/blob/main/edge-optimized-agentic-rag.md)**

```
User Query
    │
    ▼
┌─────────┐
│  Router  │──┬── retrieval ──→ Hybrid Search → Reranker → Synthesizer ─┐
│  (DSPy)  │  ├── web_search ─→ Trafilatura Fetch → Synthesizer ────────┤
└─────────┘  ├── direct ──────→ LLM (no retrieval) ────────────────────┤
              └── clarify ─────→ "Please clarify…" ────────────────────┤
                                                                        ▼
                                                                ┌─────────────┐
                                                                │  NLI Judge  │
                                                                │   (CPU)     │
                                                                └──────┬──────┘
                                                                       │
                                                           ┌───────────┴───────────┐
                                                           │  Pass?                │
                                                           ├── Yes → Return answer │
                                                           └── No  → Retry (up to │
                                                                     MAX_NLI_RETRIES)
                                                                     then disclaimer
```

All heavyweight models are managed by an **FSM (Finite State Machine)** that dynamically loads and unloads models to stay within the VRAM/RAM budget.

## Models

| Role | Model | Device |
|---|---|---|
| Primary LLM | `qwen3:4b-instruct-2507-q4_K_M` | GPU |
| Bi-Encoder | `qwen3-embedding:0.6b-q8_0` | GPU |
| Cross-Encoder | `tomaarsen/Qwen3-Reranker-0.6B-seq-cls` | CPU |
| NLI Judge | `MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli` | CPU |

## Project Structure

```
edge_rag_project/
├── config.py                     # Centralized settings (Pydantic)
├── main.py                       # Entry point & interactive CLI
├── requirements.txt
├── data/
│   ├── raw/                      # Cleaned web data (Trafilatura)
│   ├── synthetic/                # Generated datasets
│   └── evaluation/               # QA evaluation datasets (JSONL)
│       ├── eval_dataset.jsonl    # DSPy optimization & evaluation
│       └── few_shot.jsonl        # Dynamic few-shot injection
├── db/                           # ChromaDB + BM25S persistent storage
└── src/
    ├── ingestion/
    │   └── document_processor.py # HTML cleaning, markdown chunking, metadata injection
    ├── retrieval/
    │   ├── bi_encoder.py         # Ollama embedding interface
    │   ├── cross_encoder.py      # CPU reranker (lazy-loaded)
    │   └── search_strategies.py  # Hybrid RRF, small-to-big, step-back, self-querying
    ├── agents/
    │   ├── router.py             # DSPy intent classification & routing
    │   ├── tool_caller.py        # Registry-based tool dispatch (web_search, fetch_url, etc.)
    │   ├── synthesizer.py        # Answer generation with citations & re-reading
    │   ├── prompt_engineer.py    # Nano-model prompt optimization
    │   └── fsm_manager.py        # Model lifecycle FSM (VRAM/RAM budget)
    ├── generation/
    │   ├── llm_client.py         # Ollama chat/generate with streaming
    │   ├── format_enforcer.py    # Pydantic validation, retry loops, GBNF grammar
    │   └── prompt_utils.py       # Prompt compression, re-reading, few-shot
    ├── evaluation/
    │   ├── nli_judge.py          # Entailment/contradiction hallucination detection
    │   └── dspy_optimizer.py     # BootstrapFewShot optimization
    └── tools/
        └── mcp_plugins.py        # MCP-compatible tool registry (web_search, fetch_url, document_lookup)
```

## Quickstart

### 1. Install Dependencies

```bash
uv venv && source .venv/bin/activate
uv pip install -r requirements.txt
```

### 2. Pull Ollama Models

```bash
ollama pull qwen3:4b-instruct-2507-q4_K_M
ollama pull qwen3-embedding:0.6b-q8_0
```

### 3. Run

```bash
python main.py
```

The interactive CLI supports two commands:

- **`index <filepath>`** — Ingest and index a document (HTML, Markdown, or plain text)
- **Any other input** — Runs a full RAG query (route → retrieve → generate → judge)

## Configuration

All settings are centralized in [`config.py`](config.py) and can be overridden via environment variables or a `.env` file:

| Setting | Default | Description |
|---|---|---|
| `OLLAMA_LLM` | `qwen3:4b-instruct-2507-q4_K_M` | Primary generation model |
| `OLLAMA_EMBEDDER` | `qwen3-embedding:0.6b-q8_0` | Embedding model |
| `RERANKER` | `tomaarsen/Qwen3-Reranker-0.6B-seq-cls` | Cross-encoder reranker |
| `NLI_MODEL` | `MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli` | Hallucination, Faithfulness, Response Relevancy judge |
| `CHUNK_SIZE` | `512` | Target chunk size (chars) |
| `TOP_K` | `5` | Documents to retrieve |
| `RERANK_TOP_N` | `3` | Documents after reranking |
| `BM25_WEIGHT` | `0.3` | BM25 weight in hybrid search |
| `VECTOR_WEIGHT` | `0.7` | Vector weight in hybrid search |
| `TEMPERATURE` | `0.3` | LLM sampling temperature |
| `MAX_VRAM_MB` | `4800` | VRAM budget |
| `NLI_THRESHOLD` | `0.5` | Minimum entailment score |
| `MAX_NLI_RETRIES` | `2` | Retry attempts before fallback disclaimer |

## Key Features

- **Route-Aware Dispatch** — Queries are classified (retrieval / web_search / direct / clarify) and dispatched to the appropriate handler
- **Hybrid Search** — Reciprocal Rank Fusion merging ChromaDB vectors + BM25S keywords
- **Zero-VRAM Reranking** — Cross-encoder runs entirely on CPU
- **Small-to-Big Retrieval** — Match on small chunks, expand context window from neighbouring chunks for generation
- **Step-Back Prompting** — Abstractified queries for broader retrieval (better than HyDE for small models)
- **Self-Querying** — LLM-based metadata filter extraction before vector search
- **NLI Hallucination Detection** — Dedicated entailment/contradiction judge on every response
- **Corrective Retry** — Configurable NLI retry loop with alternating strategies (re-reading, prompt compression) and graceful fallback with disclaimer
- **FSM Model Management** — Dynamic load/unload to stay within hardware budget
- **DSPy Optimization** — BootstrapFewShot for automatic prompt tuning
- **Structured Output** — Pydantic validation with retry loops + GBNF grammar generation for llama.cpp
- **Re-Reading** — Context interleaving to keep the LLM focused
- **MCP Tools** — Reusable tool definitions (web_search, fetch_url, document_lookup) following the Model Context Protocol
- **Dynamic Few-Shot** — Automatic example injection from evaluation dataset

## Query Response Format

Each query returns a structured response:

```json
{
  "answer": "The generated answer text...",
  "route": "retrieval",
  "route_reasoning": "Query requires knowledge base lookup",
  "judgment": {
    "label": "entailment",
    "passed": true,
    "scores": {"entailment": 0.85, "neutral": 0.10, "contradiction": 0.05}
  },
  "context_count": 3,
  "verified": true
}
```

If NLI verification fails after all retries, the answer includes a disclaimer and `"verified": false`.

## Evaluation Dataset Format

Place JSONL files in `data/evaluation/` with the following schema:

```json
{"question": "...", "reference_answer": "...", "expected_state": "retrieval"}
```

Used for DSPy optimization, few-shot injection, and local RAG evaluation.
from pydantic import Field
from typing import Optional

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8")

    # ── Ollama ──────────────────────────────────────────────────────────
    OLLAMA_API_BASE: Optional[str] = "http://localhost:11434"
    OLLAMA_API_KEY: Optional[str] = None
    OLLAMA_EMBEDDER: str = Field("qwen3-embedding:0.6b-q8_0")
    OLLAMA_LLM: str = Field("qwen3:4b-instruct-2507-q4_K_M")

    # ── HuggingFace Models ──────────────────────────────────────────────
    HF_RERANKER: str = Field("tomaarsen/Qwen3-Reranker-0.6B-seq-cls")
    HF_NLI_MODEL: str = Field(
        "MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli"
    )

    # ── Paths ───────────────────────────────────────────────────────────
    DB_PATH: str = Field("./db")
    DATA_PATH: str = Field("./data")

    # ── Chunking ────────────────────────────────────────────────────────
    CHUNK_SIZE: int = Field(
        512,
        description="Target chunk size in tokens (used by Docling HybridChunker)",
    )
    CHUNK_OVERLAP: int = Field(64, description="Overlap between chunks in tokens")
    METADATA_TEMPLATE: str = Field(
        "Source: {source} | Section: {section}",
        description="Template prepended to each chunk for context",
    )

    # ── Docling ─────────────────────────────────────────────────────────
    DOCLING_OCR_ENABLED: bool = Field(
        True,
        description="Enable OCR for scanned PDFs and images via Docling",
    )

    # ── Retrieval ───────────────────────────────────────────────────────
    TOP_K: int = Field(5, description="Number of documents to retrieve")
    RERANK_TOP_N: int = Field(3, description="Number of documents after reranking")
    BM25_WEIGHT: float = Field(0.3, description="Weight for BM25 in hybrid search")
    VECTOR_WEIGHT: float = Field(0.7, description="Weight for vector search in hybrid")

    # ── Generation ──────────────────────────────────────────────────────
    TEMPERATURE: float = Field(0.3, description="LLM sampling temperature")
    MAX_TOKENS: int = Field(1024, description="Max tokens for LLM generation")
    CONTEXT_WINDOW: int = Field(8192, description="Model context window size")

    # ── FSM / Resource Management ───────────────────────────────────────
    MAX_VRAM_MB: int = Field(4800, description="VRAM budget in MB")
    MAX_RAM_MB: int = Field(16000, description="RAM budget in MB")

    # ── Evaluation ──────────────────────────────────────────────────────
    NLI_THRESHOLD: float = Field(
        0.5, description="Minimum entailment score to pass NLI check"
    )
    MAX_NLI_RETRIES: int = Field(
        2, description="Max NLI retry attempts before fallback disclaimer"
    )


settings = Settings()

"""
Document Processor — Ingestion pipeline for the Edge-Optimized Agentic RAG.

Powered by Docling for multi-format document understanding.

Responsibilities:
  1. Convert documents (PDF, DOCX, PPTX, HTML, MD, images, etc.) via Docling.
  2. Perform structural chunking using Docling's HybridChunker (token-aware).
  3. Inject source metadata into each chunk to prevent "context orphan" issues.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from docling.datamodel.base_models import InputFormat
from docling.datamodel.pipeline_options import PdfPipelineOptions
from docling.document_converter import DocumentConverter, PdfFormatOption
from docling.chunking import HybridChunker

from config import settings

logger = logging.getLogger(__name__)


# ── Data Models ────────────────────────────────────────────────────────────


@dataclass
class Chunk:
    """A single chunk of text with its metadata."""

    text: str
    metadata: dict = field(default_factory=dict)
    chunk_id: str = ""
    parent_chunk_id: Optional[str] = None  # For small-to-big retrieval


@dataclass
class Document:
    """A processed document ready for indexing."""

    source: str
    title: str
    full_text: str
    chunks: list[Chunk] = field(default_factory=list)


# ── Metadata Injection ─────────────────────────────────────────────────────


def inject_metadata(
    chunk_text: str,
    source: str = "unknown",
    section: str = "",
    extra: dict | None = None,
) -> Chunk:
    """Prepend metadata to a chunk to prevent context-orphan issues.

    Args:
        chunk_text: The raw chunk text.
        source: Document source (URL, file name, etc.).
        section: Section header the chunk belongs to.
        extra: Additional key-value metadata.

    Returns:
        A ``Chunk`` instance with metadata prepended to the text.
    """
    meta = {"source": source, "section": section, **(extra or {})}
    prefix = settings.METADATA_TEMPLATE.format(source=source, section=section)
    enriched_text = f"{prefix}\n\n{chunk_text}"
    return Chunk(text=enriched_text, metadata=meta)


# ── Supported Formats ──────────────────────────────────────────────────────

# Maps file extensions to Docling InputFormat values.
_EXT_TO_FORMAT: dict[str, InputFormat] = {
    ".pdf": InputFormat.PDF,
    ".docx": InputFormat.DOCX,
    ".pptx": InputFormat.PPTX,
    ".xlsx": InputFormat.XLSX,
    ".html": InputFormat.HTML,
    ".htm": InputFormat.HTML,
    ".md": InputFormat.MD,
    ".csv": InputFormat.CSV,
    ".png": InputFormat.IMAGE,
    ".jpg": InputFormat.IMAGE,
    ".jpeg": InputFormat.IMAGE,
    ".tiff": InputFormat.IMAGE,
    ".tif": InputFormat.IMAGE,
    ".tex": InputFormat.LATEX,
    ".adoc": InputFormat.ASCIIDOC,
}


def get_supported_extensions() -> list[str]:
    """Return a list of supported file extensions."""
    return list(_EXT_TO_FORMAT.keys())


# ── Full Pipeline ──────────────────────────────────────────────────────────


class DocumentProcessor:
    """End-to-end ingestion: convert → chunk → enrich.

    Uses Docling's DocumentConverter for multi-format parsing and
    HybridChunker for token-aware structural chunking.
    """

    def __init__(
        self,
        chunk_size: int | None = None,
        chunk_overlap: int | None = None,
        ocr_enabled: bool | None = None,
    ):
        self.chunk_size = chunk_size or settings.CHUNK_SIZE
        self.chunk_overlap = chunk_overlap or settings.CHUNK_OVERLAP
        self.ocr_enabled = (
            ocr_enabled if ocr_enabled is not None else settings.DOCLING_OCR_ENABLED
        )

        # Configure PDF pipeline options (OCR toggle, edge-friendly defaults)
        pdf_opts = PdfPipelineOptions(
            do_ocr=self.ocr_enabled,
            do_table_structure=True,
        )

        self._converter = DocumentConverter(
            allowed_formats=list(InputFormat),
            format_options={
                InputFormat.PDF: PdfFormatOption(pipeline_options=pdf_opts),
            },
        )

        self._chunker = (
            HybridChunker()  # Determine if it should share the same embedding model as the project.
        )

    def process_file(self, filepath: str | Path) -> Document:
        """Process any supported file into a ``Document`` with enriched chunks.

        Args:
            filepath: Path to the file to ingest.

        Returns:
            A ``Document`` instance with chunked, metadata-enriched text.

        Raises:
            ValueError: If the file format is not supported.
        """
        path = Path(filepath)
        ext = path.suffix.lower()
        if ext not in _EXT_TO_FORMAT:
            raise ValueError(
                f"Unsupported file format '{ext}'. "
                f"Supported: {', '.join(get_supported_extensions())}"
            )

        logger.info(f"Processing file: {path} (format: {ext})")
        result = self._converter.convert(str(path))
        dl_doc = result.document

        full_text = dl_doc.export_to_markdown()
        title = self._extract_title(full_text, fallback=path.name)

        return self._build_document(dl_doc, full_text, source=str(path), title=title)

    def process_url(self, url: str) -> Document:
        """Process a URL into a ``Document`` with enriched chunks.

        Docling's DocumentConverter can handle URLs directly for
        supported formats (HTML pages, hosted PDFs, etc.).

        Args:
            url: The URL to fetch and process.

        Returns:
            A ``Document`` instance with chunked, metadata-enriched text.
        """
        logger.info(f"Processing URL: {url}")
        result = self._converter.convert(url)
        dl_doc = result.document

        full_text = dl_doc.export_to_markdown()
        title = self._extract_title(full_text, fallback=url)

        return self._build_document(dl_doc, full_text, source=url, title=title)

    def process_text(self, text: str, source: str = "text") -> Document:
        """Process plain/markdown text into a ``Document``.

        Creates a DoclingDocument from raw text and runs it through
        the chunking + metadata pipeline.

        Args:
            text: Markdown or plain text content.
            source: Source identifier for metadata.

        Returns:
            A ``Document`` instance with chunked, metadata-enriched text.
        """
        from docling_core.types.doc.document import DoclingDocument as DLDocument

        logger.info(f"Processing text input (source: {source})")
        dl_doc = DLDocument(name=source)
        dl_doc.add_text(text=text)

        title = self._extract_title(text, fallback=source)

        return self._build_document(dl_doc, text, source=source, title=title)

    # ── Internal ────────────────────────────────────────────────────────

    def _build_document(
        self,
        dl_doc,
        full_text: str,
        source: str,
        title: str,
    ) -> Document:
        """Chunk a DoclingDocument and enrich each chunk with metadata."""
        chunks = list(self._chunker.chunk(dl_doc))
        enriched: list[Chunk] = []
        parent_id: str | None = None

        for idx, docling_chunk in enumerate(chunks):
            chunk_text = docling_chunk.text

            # Extract section heading from chunk metadata if available
            section = ""
            if hasattr(docling_chunk, "meta") and hasattr(
                docling_chunk.meta, "headings"
            ):
                headings = docling_chunk.meta.headings
                if headings:
                    section = " > ".join(headings)

            chunk = inject_metadata(chunk_text, source=source, section=section)
            chunk.chunk_id = f"{source}::chunk_{idx}"

            # Link to previous chunk for small-to-big retrieval
            if parent_id:
                chunk.parent_chunk_id = parent_id
            parent_id = chunk.chunk_id

            enriched.append(chunk)

        logger.info(f"Produced {len(enriched)} chunks from '{source}'")
        return Document(
            source=source,
            title=title,
            full_text=full_text,
            chunks=enriched,
        )

    @staticmethod
    def _extract_title(text: str, fallback: str = "Untitled") -> str:
        """Extract a title from the first line of text."""
        first_line = text.split("\n", 1)[0].lstrip("# ").strip()
        return first_line if first_line else fallback

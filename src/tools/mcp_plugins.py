"""
MCP Plugins — Reusable tools via the Model Context Protocol.

Defines tools following the MCP specification for interoperability,
reusability, and independent scaling.

Data Ingestion Principles applied to web tools:
  1. Boilerplate Poisoning: Trafilatura + regex stripping.
  2. Metadata Injection: Source URL/title prepended to content.
  3. Structural awareness: Clean extraction via Trafilatura.
"""

from __future__ import annotations

import logging
import re
from typing import Any, Callable

import trafilatura

logger = logging.getLogger(__name__)


# ── Web Content Cleaning ──────────────────────────────────────────────────

# Patterns for common boilerplate that Trafilatura might miss
_BOILERPLATE_PATTERNS = [
    re.compile(r"cookie\s*(policy|consent|notice)", re.IGNORECASE),
    re.compile(
        r"(subscribe|sign\s*up)\s*(to|for)\s*(our|the)\s*newsletter", re.IGNORECASE
    ),
    re.compile(r"©\s*\d{4}.*?all\s*rights\s*reserved", re.IGNORECASE),
    re.compile(r"(privacy|terms)\s*(policy|of\s*(service|use))", re.IGNORECASE),
]


def _strip_boilerplate(text: str) -> str:
    """Remove residual boilerplate from extracted web content."""
    for pattern in _BOILERPLATE_PATTERNS:
        text = pattern.sub("", text)
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def _inject_web_metadata(text: str, url: str, title: str = "") -> str:
    """Prepend source metadata to web content to prevent context-orphan issues."""
    prefix = f"Source: {url} | Title: {title}" if title else f"Source: {url}"
    return f"{prefix}\n\n{text}"


# ── Tool Schema ────────────────────────────────────────────────────────────


def _make_tool_schema(
    name: str,
    description: str,
    parameters: dict[str, Any],
) -> dict[str, Any]:
    """Create an MCP-compatible tool schema.

    Args:
        name: Tool name.
        description: Human-readable description.
        parameters: JSON Schema for tool parameters.

    Returns:
        MCP tool definition dict.
    """
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": parameters,
            },
        },
    }


# ── Built-in Tool Implementations ─────────────────────────────────────────


def web_search(query: str, num_results: int = 5) -> list[dict[str, str]]:
    """Search the web by fetching and extracting content from URLs.

    Uses Trafilatura to download and extract readable content from
    a search-engine URL. For production use, integrate a dedicated
    search API (SearXNG, Brave Search, DuckDuckGo API).

    Applies all three data ingestion principles:
      1. Boilerplate stripping (Trafilatura + regex)
      2. Metadata injection (source URL/title prepended)
      3. Clean structural extraction

    Args:
        query: Search query string.
        num_results: Number of results to return (best-effort).

    Returns:
        List of ``{"title": ..., "url": ..., "snippet": ...}`` dicts.
    """
    try:
        # Use Trafilatura's built-in web search feed fetcher
        urls = trafilatura.spider.focused_crawler(
            query, max_seen_urls=num_results * 3, max_known_urls=num_results
        )
    except Exception:
        urls = None

    if not urls:
        # Fallback: try fetching the query as a direct URL
        try:
            downloaded = trafilatura.fetch_url(query)
            if downloaded:
                text = trafilatura.extract(downloaded) or ""
                text = _strip_boilerplate(text)
                snippet = _inject_web_metadata(text[:500], url=query, title=query)
                return [
                    {
                        "title": query,
                        "url": query,
                        "snippet": snippet,
                    }
                ]
        except Exception as e:
            logger.warning(f"Web search fallback failed: {e}")
        return []

    results: list[dict[str, str]] = []
    seen_urls = list(urls[0]) if isinstance(urls, tuple) and urls else []

    for url in seen_urls[:num_results]:
        try:
            downloaded = trafilatura.fetch_url(url)
            if downloaded:
                text = trafilatura.extract(downloaded) or ""
                text = _strip_boilerplate(text)
                title = text.split("\n", 1)[0][:100] if text else url
                snippet = _inject_web_metadata(text[:500], url=url, title=title)
                results.append(
                    {
                        "title": title,
                        "url": url,
                        "snippet": snippet,
                    }
                )
        except Exception as e:
            logger.warning(f"Failed to fetch {url}: {e}")
            continue

    return results


def fetch_url(url: str) -> dict[str, str]:
    """Fetch and extract content from a single URL.

    Applies boilerplate stripping and metadata injection for
    clean, context-aware output.

    Args:
        url: The URL to fetch.

    Returns:
        Dict with ``url``, ``title``, and ``content`` fields.
    """
    try:
        downloaded = trafilatura.fetch_url(url)
        if downloaded is None:
            return {"url": url, "title": "", "content": "Failed to fetch URL"}
        text = (
            trafilatura.extract(
                downloaded,
                include_comments=False,
                include_tables=True,
                favour_recall=True,
            )
            or ""
        )
        text = _strip_boilerplate(text)
        title = text.split("\n", 1)[0][:100] if text else url
        content = _inject_web_metadata(text, url=url, title=title)
        return {"url": url, "title": title, "content": content}
    except Exception as e:
        return {"url": url, "title": "", "content": f"Error: {e}"}


def document_lookup(
    query: str,
    collection: Any = None,
    top_k: int = 5,
) -> list[str]:
    """Look up documents in a ChromaDB collection.

    Args:
        query: The search query.
        collection: A ChromaDB collection instance. If ``None``,
            returns a message indicating no collection is configured.
        top_k: Number of results to return.

    Returns:
        List of document text strings.
    """
    if collection is None:
        return ["No ChromaDB collection configured for document lookup."]

    try:
        results = collection.query(query_texts=[query], n_results=top_k)
        docs = results.get("documents", [[]])[0]
        return docs if docs else ["No matching documents found."]
    except Exception as e:
        logger.error(f"Document lookup failed: {e}")
        return [f"Document lookup error: {e}"]


# ── Tool Registry ─────────────────────────────────────────────────────────

_TOOL_REGISTRY: dict[str, tuple[dict[str, Any], Callable]] = {}


def register_tool(
    name: str,
    description: str,
    parameters: dict[str, Any],
    handler: Callable,
) -> None:
    """Register a tool in the MCP plugin registry.

    Args:
        name: Unique tool name.
        description: Human-readable description.
        parameters: JSON Schema for parameters.
        handler: The callable implementing the tool.
    """
    schema = _make_tool_schema(name, description, parameters)
    _TOOL_REGISTRY[name] = (schema, handler)


def get_tools() -> list[dict[str, Any]]:
    """Return all registered tool schemas (MCP format).

    Returns:
        List of MCP tool definitions.
    """
    return [schema for schema, _ in _TOOL_REGISTRY.values()]


def call_tool(name: str, **kwargs: Any) -> Any:
    """Execute a registered tool by name.

    Args:
        name: Tool name.
        **kwargs: Tool parameters.

    Returns:
        Tool execution result.

    Raises:
        KeyError: If tool is not registered.
    """
    if name not in _TOOL_REGISTRY:
        raise KeyError(f"Tool '{name}' not found in MCP registry")
    _, handler = _TOOL_REGISTRY[name]
    return handler(**kwargs)


# ── Register Default Tools ────────────────────────────────────────────────

register_tool(
    name="web_search",
    description="Search the web for current information",
    parameters={
        "query": {"type": "string", "description": "Search query"},
        "num_results": {
            "type": "integer",
            "description": "Number of results",
            "default": 5,
        },
    },
    handler=web_search,
)

register_tool(
    name="fetch_url",
    description="Fetch and extract content from a single URL",
    parameters={
        "url": {"type": "string", "description": "URL to fetch"},
    },
    handler=fetch_url,
)

register_tool(
    name="document_lookup",
    description="Look up documents in the local knowledge base",
    parameters={
        "query": {"type": "string", "description": "Search query"},
        "top_k": {
            "type": "integer",
            "description": "Number of results",
            "default": 5,
        },
    },
    handler=document_lookup,
)

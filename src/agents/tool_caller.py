"""
Tool Caller — Executes tool calls for the agentic pipeline.

Provides a registry-based system for adding and invoking tools
(web search, database queries, retrieval, etc.).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable


@dataclass
class ToolResult:
    """Result from a tool execution."""

    tool_name: str
    success: bool
    data: Any = None
    error: str | None = None


@dataclass
class ToolDefinition:
    """Definition of a callable tool."""

    name: str
    description: str
    handler: Callable[..., Any]
    parameters: dict[str, str] = field(default_factory=dict)


class ToolCaller:
    """Registry and executor for pipeline tools.

    Tools are registered with a name, description, and handler function.
    The caller dispatches execution requests and handles errors.
    """

    def __init__(self):
        self._tools: dict[str, ToolDefinition] = {}

    def register(
        self,
        name: str,
        description: str,
        handler: Callable[..., Any],
        parameters: dict[str, str] | None = None,
    ) -> None:
        """Register a new tool.

        Args:
            name: Unique tool identifier.
            description: Human-readable description.
            handler: The callable that implements the tool.
            parameters: Mapping of parameter names to descriptions.
        """
        self._tools[name] = ToolDefinition(
            name=name,
            description=description,
            handler=handler,
            parameters=parameters or {},
        )

    def list_tools(self) -> list[ToolDefinition]:
        """Return all registered tools."""
        return list(self._tools.values())

    def get_tool_descriptions(self) -> str:
        """Format tool descriptions for inclusion in LLM prompts."""
        lines = []
        for tool in self._tools.values():
            params = ", ".join(f"{k}: {v}" for k, v in tool.parameters.items())
            lines.append(f"- **{tool.name}**({params}): {tool.description}")
        return "\n".join(lines)

    def call(self, tool_name: str, **kwargs: Any) -> ToolResult:
        """Execute a tool by name.

        Args:
            tool_name: Name of the registered tool.
            **kwargs: Arguments passed to the tool handler.

        Returns:
            ``ToolResult`` with execution outcome.
        """
        if tool_name not in self._tools:
            return ToolResult(
                tool_name=tool_name,
                success=False,
                error=f"Unknown tool: {tool_name}",
            )

        tool = self._tools[tool_name]
        try:
            data = tool.handler(**kwargs)
            return ToolResult(tool_name=tool_name, success=True, data=data)
        except Exception as e:
            return ToolResult(
                tool_name=tool_name,
                success=False,
                error=f"{type(e).__name__}: {e}",
            )


# ── Built-in Tools ─────────────────────────────────────────────────────────


def create_default_tool_caller() -> ToolCaller:
    """Create a ToolCaller pre-loaded with default tools.

    Returns:
        A ``ToolCaller`` with web_search, fetch_url, document_lookup,
        and echo tools registered.
    """
    from src.tools.mcp_plugins import document_lookup, fetch_url, web_search

    caller = ToolCaller()

    caller.register(
        name="web_search",
        description="Search the web for current information.",
        handler=web_search,
        parameters={
            "query": "The search query string",
            "num_results": "Number of results to return (default 5)",
        },
    )

    caller.register(
        name="fetch_url",
        description="Fetch and extract content from a single URL.",
        handler=fetch_url,
        parameters={"url": "The URL to fetch"},
    )

    caller.register(
        name="document_lookup",
        description="Look up documents in the local knowledge base.",
        handler=document_lookup,
        parameters={
            "query": "The search query",
            "top_k": "Number of results (default 5)",
        },
    )

    # Echo tool — useful for testing
    caller.register(
        name="echo",
        description="Returns the input text unchanged (for testing).",
        handler=lambda text: text,
        parameters={"text": "The text to echo"},
    )

    return caller

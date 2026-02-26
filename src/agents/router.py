"""
Router — Query intent classification and routing.

Classifies user queries and directs them to the appropriate
sub-agent or tool (retrieval, web search, direct answer).
Uses DSPy signatures for structured classification.
"""

from __future__ import annotations

from enum import Enum
from typing import Any

import dspy


# ── Route Types ────────────────────────────────────────────────────────────


class RouteType(str, Enum):
    """Possible routing destinations for a user query."""

    RETRIEVAL = "retrieval"  # Answer using local knowledge base
    WEB_SEARCH = "web_search"  # Answer requires external web data
    DIRECT = "direct"  # Simple question, no retrieval needed
    CLARIFY = "clarify"  # Query is ambiguous, ask for clarification


# ── DSPy Signatures ────────────────────────────────────────────────────────


class ClassifyIntent(dspy.Signature):
    """Classify a user query into a routing category."""

    query: str = dspy.InputField(desc="The user's query")
    route: str = dspy.OutputField(desc="One of: retrieval, web_search, direct, clarify")
    reasoning: str = dspy.OutputField(
        desc="Brief explanation of why this route was chosen"
    )


# ── Router ─────────────────────────────────────────────────────────────────


class Router:
    """Directs user queries to the appropriate processing pipeline.

    Uses a DSPy-based classifier to determine intent and routes
    accordingly. Can be extended with custom routing rules.
    """

    def __init__(self):
        self._classifier = dspy.ChainOfThought(ClassifyIntent)
        self._custom_rules: list[tuple[Any, RouteType]] = []

    def add_rule(self, condition: Any, route: RouteType) -> None:
        """Add a custom routing rule (evaluated before LLM classification).

        Args:
            condition: A callable ``(query: str) -> bool``.
            route: The route to use when the condition matches.
        """
        self._custom_rules.append((condition, route))

    def route(self, query: str) -> tuple[RouteType, str]:
        """Classify and route a user query.

        Args:
            query: The user's natural language query.

        Returns:
            Tuple of ``(RouteType, reasoning_string)``.
        """
        # Check custom rules first
        for condition, route_type in self._custom_rules:
            if callable(condition) and condition(query):
                return route_type, f"Matched custom rule → {route_type.value}"

        # Fall back to LLM-based classification
        result = self._classifier(query=query)
        route_str = result.route.strip().lower()

        try:
            route_type = RouteType(route_str)
        except ValueError:
            # Default to retrieval if classification is unexpected
            route_type = RouteType.RETRIEVAL

        return route_type, result.reasoning

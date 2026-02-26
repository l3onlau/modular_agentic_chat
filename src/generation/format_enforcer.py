"""
Format Enforcer — Structured output validation and enforcement.

Ensures LLM outputs conform to expected schemas using Pydantic
validation with retry logic. Includes a GBNF grammar stub for
future llama.cpp-level enforcement.
"""

from __future__ import annotations

import json
import logging
from typing import Any, Type, TypeVar

from pydantic import BaseModel, ValidationError

from src.generation.llm_client import LLMClient

logger = logging.getLogger(__name__)

T = TypeVar("T", bound=BaseModel)


# ── GBNF Grammar Support (Stub) ───────────────────────────────────────────


def pydantic_to_gbnf(model: Type[BaseModel]) -> str:
    """Convert a Pydantic model to a GBNF grammar string.

    Traverses the model's JSON schema and generates GBNF production
    rules that enforce the structure at the token level. Compatible
    with ``llama.cpp`` grammar sampling.

    Supported types: string, integer, number, boolean, array, object,
    and optional (nullable) fields.

    Args:
        model: A Pydantic BaseModel class.

    Returns:
        GBNF grammar string.
    """
    schema = model.model_json_schema()
    rules: list[str] = [f"# GBNF grammar for {model.__name__}"]
    _seen_rules: set[str] = set()

    def _ws_rule() -> str:
        return "ws ::= [ \\t\\n]*"

    def _primitives() -> list[str]:
        return [
            'string ::= "\\"" ([^"\\\\] | "\\\\" .)* "\\""',
            'integer ::= "-"? [0-9]+',
            'number ::= "-"? [0-9]+ ("." [0-9]+)? ([eE] [+-]? [0-9]+)?',
            'boolean ::= "true" | "false"',
            'null ::= "null"',
        ]

    def _type_to_rule(prop_schema: dict, rule_name: str) -> str:
        """Map a JSON Schema property to a GBNF rule."""
        # Handle anyOf / oneOf (typical for Optional fields)
        if "anyOf" in prop_schema:
            variants = prop_schema["anyOf"]
            non_null = [v for v in variants if v.get("type") != "null"]
            has_null = any(v.get("type") == "null" for v in variants)
            if non_null and has_null:
                inner = _type_to_rule(non_null[0], f"{rule_name}-inner")
                return f"{rule_name} ::= {rule_name}-inner | null\n{inner}"
            elif non_null:
                return _type_to_rule(non_null[0], rule_name)

        ptype = prop_schema.get("type", "string")

        if ptype == "string":
            return f"{rule_name} ::= string"
        elif ptype == "integer":
            return f"{rule_name} ::= integer"
        elif ptype == "number":
            return f"{rule_name} ::= number"
        elif ptype == "boolean":
            return f"{rule_name} ::= boolean"
        elif ptype == "null":
            return f"{rule_name} ::= null"
        elif ptype == "array":
            items_schema = prop_schema.get("items", {"type": "string"})
            item_rule = f"{rule_name}-item"
            item_def = _type_to_rule(items_schema, item_rule)
            return (
                f'{rule_name} ::= "[" ws "]" | "[" ws {item_rule} '
                f'(ws "," ws {item_rule})* ws "]"\n{item_def}'
            )
        elif ptype == "object":
            # Nested object — recursively generate
            nested_props = prop_schema.get("properties", {})
            if nested_props:
                return _object_rule(nested_props, rule_name)
            return f'{rule_name} ::= "{{" ws (string ws ":" ws value (ws "," ws string ws ":" ws value)*)? ws "}}"'
        else:
            return f"{rule_name} ::= string"

    def _object_rule(properties: dict, rule_name: str) -> str:
        """Generate a GBNF rule for an object with known properties."""
        members = []
        sub_rules = []
        for prop_name, prop_schema in properties.items():
            prop_rule_name = f"{rule_name}-{prop_name.replace('_', '-')}"
            members.append(f'"\\"{prop_name}\\"" ws ":" ws {prop_rule_name}')
            sub_rules.append(_type_to_rule(prop_schema, prop_rule_name))

        separator = ' ws "," ws '
        body = separator.join(members)
        main = f'{rule_name} ::= "{{" ws {body} ws "}}"'
        return "\n".join([main] + sub_rules)

    # Build root rule from the top-level schema properties
    properties = schema.get("properties", {})
    root = _object_rule(properties, "root")
    rules.append(root)
    rules.extend(_primitives())
    rules.append(_ws_rule())

    return "\n".join(rules) + "\n"


# ── Format Enforcer ───────────────────────────────────────────────────────


class FormatEnforcer:
    """Validates and enforces structured LLM output using Pydantic.

    Wraps generation with automatic JSON extraction and validation.
    Supports retry loops when the LLM produces invalid output.
    """

    def __init__(
        self,
        llm_client: LLMClient | None = None,
        max_retries: int = 3,
    ):
        self.llm_client = llm_client
        self.max_retries = max_retries

    def generate_structured(
        self,
        prompt: str,
        output_model: Type[T],
        llm_client: LLMClient | None = None,
    ) -> T:
        """Generate LLM output and validate against a Pydantic model.

        Retries up to ``max_retries`` times on validation failure,
        appending error feedback to improve the next attempt.

        Args:
            prompt: The generation prompt (should request JSON output).
            output_model: Pydantic model class for validation.
            llm_client: Override LLM client.

        Returns:
            Validated Pydantic model instance.

        Raises:
            ValueError: If all retries are exhausted.
        """
        client = llm_client or self.llm_client
        if client is None:
            raise ValueError("No LLM client provided")

        schema_str = json.dumps(output_model.model_json_schema(), indent=2)
        full_prompt = (
            f"{prompt}\n\n"
            f"Respond with ONLY valid JSON matching this schema:\n"
            f"```json\n{schema_str}\n```"
        )

        last_error = ""
        for attempt in range(self.max_retries):
            if attempt > 0 and last_error:
                full_prompt += (
                    f"\n\nPrevious attempt failed with error: {last_error}\n"
                    "Please fix the JSON and try again."
                )

            raw_output = client.generate(full_prompt)

            # Try to extract JSON from the response
            parsed = self._extract_json(raw_output)
            if parsed is None:
                last_error = "Could not find valid JSON in the response"
                logger.warning(f"Attempt {attempt + 1}: {last_error}")
                continue

            try:
                return output_model.model_validate(parsed)
            except ValidationError as e:
                last_error = str(e)
                logger.warning(
                    f"Attempt {attempt + 1}: Validation failed: {last_error}"
                )

        raise ValueError(
            f"Failed to generate valid {output_model.__name__} after "
            f"{self.max_retries} attempts. Last error: {last_error}"
        )

    @staticmethod
    def _extract_json(text: str) -> dict[str, Any] | None:
        """Extract a JSON object from potentially messy LLM output.

        Tries direct parse first, then looks for JSON code blocks,
        then scans for ``{...}`` patterns.
        """
        # Direct parse
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            pass

        # Code block extraction
        import re

        code_match = re.search(r"```(?:json)?\s*\n?(.*?)\n?```", text, re.DOTALL)
        if code_match:
            try:
                return json.loads(code_match.group(1))
            except json.JSONDecodeError:
                pass

        # Brace extraction (find outermost { ... })
        brace_match = re.search(r"\{.*\}", text, re.DOTALL)
        if brace_match:
            try:
                return json.loads(brace_match.group())
            except json.JSONDecodeError:
                pass

        return None

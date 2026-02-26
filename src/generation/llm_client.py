"""
LLM Client — Ollama interface for the primary generation model.

Provides chat and generation endpoints with streaming support,
configurable temperature, max tokens, and system prompts.
"""

from __future__ import annotations

from typing import Generator, Sequence

import ollama as ollama_lib

from config import settings


class LLMClient:
    """Ollama-backed LLM client for text generation.

    Wraps the Ollama Python SDK to provide a clean interface for
    chat-based and raw generation, with streaming support.
    """

    def __init__(
        self,
        model: str | None = None,
        base_url: str | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        system_prompt: str = "",
    ):
        self.model = model or settings.OLLAMA_LLM
        self.base_url = base_url or settings.OLLAMA_API_BASE
        self.temperature = (
            temperature if temperature is not None else settings.TEMPERATURE
        )
        self.max_tokens = max_tokens or settings.MAX_TOKENS
        self.system_prompt = system_prompt
        self._client = ollama_lib.Client(host=self.base_url)

    def generate(self, prompt: str, **kwargs) -> str:
        """Generate a response from a raw prompt.

        Args:
            prompt: The input prompt.
            **kwargs: Additional Ollama options.

        Returns:
            Generated text string.
        """
        options = {
            "temperature": self.temperature,
            "num_predict": self.max_tokens,
            **kwargs,
        }
        response = self._client.generate(
            model=self.model,
            prompt=prompt,
            system=self.system_prompt,
            options=options,
        )
        return response["response"]

    def chat(
        self,
        messages: Sequence[dict[str, str]],
        **kwargs,
    ) -> str:
        """Chat-style generation with message history.

        Args:
            messages: List of ``{"role": ..., "content": ...}`` dicts.
            **kwargs: Additional Ollama options.

        Returns:
            Assistant's reply text.
        """
        msgs = list(messages)
        if self.system_prompt and (not msgs or msgs[0].get("role") != "system"):
            msgs.insert(0, {"role": "system", "content": self.system_prompt})

        options = {
            "temperature": self.temperature,
            "num_predict": self.max_tokens,
            **kwargs,
        }
        response = self._client.chat(
            model=self.model,
            messages=msgs,
            options=options,
        )
        return response["message"]["content"]

    def stream_generate(self, prompt: str, **kwargs) -> Generator[str, None, None]:
        """Stream tokens from a generation request.

        Args:
            prompt: The input prompt.
            **kwargs: Additional Ollama options.

        Yields:
            Token strings as they are generated.
        """
        options = {
            "temperature": self.temperature,
            "num_predict": self.max_tokens,
            **kwargs,
        }
        stream = self._client.generate(
            model=self.model,
            prompt=prompt,
            system=self.system_prompt,
            options=options,
            stream=True,
        )
        for chunk in stream:
            yield chunk["response"]

    def stream_chat(
        self,
        messages: Sequence[dict[str, str]],
        **kwargs,
    ) -> Generator[str, None, None]:
        """Stream tokens from a chat request.

        Args:
            messages: Message history.
            **kwargs: Additional Ollama options.

        Yields:
            Token strings as they are generated.
        """
        msgs = list(messages)
        if self.system_prompt and (not msgs or msgs[0].get("role") != "system"):
            msgs.insert(0, {"role": "system", "content": self.system_prompt})

        options = {
            "temperature": self.temperature,
            "num_predict": self.max_tokens,
            **kwargs,
        }
        stream = self._client.chat(
            model=self.model,
            messages=msgs,
            options=options,
            stream=True,
        )
        for chunk in stream:
            yield chunk["message"]["content"]

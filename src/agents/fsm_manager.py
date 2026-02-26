"""
FSM Manager — Finite State Machine for dynamic model loading/unloading.

Manages VRAM and RAM budgets on edge devices by loading only the
models needed for the current pipeline stage, and unloading them
before transitioning to the next.
"""

from __future__ import annotations

import logging
from enum import Enum, auto
from typing import Any, Callable

from config import settings

logger = logging.getLogger(__name__)


# ── States ─────────────────────────────────────────────────────────────────


class ModelState(Enum):
    """Pipeline states controlling which models are loaded."""

    IDLE = auto()  # No models loaded
    EMBEDDER_LOADED = auto()  # Bi-encoder for retrieval
    RERANKER_LOADED = auto()  # Cross-encoder for reranking
    LLM_LOADED = auto()  # Primary LLM for generation
    NLI_LOADED = auto()  # NLI model for judging
    NANO_LLM_LOADED = auto()  # Nano-model for prompt engineering


# ── Transition Table ───────────────────────────────────────────────────────

# Allowed transitions: (from_state, to_state) pairs
_ALLOWED_TRANSITIONS: set[tuple[ModelState, ModelState]] = {
    # From IDLE to any model
    (ModelState.IDLE, ModelState.EMBEDDER_LOADED),
    (ModelState.IDLE, ModelState.RERANKER_LOADED),
    (ModelState.IDLE, ModelState.LLM_LOADED),
    (ModelState.IDLE, ModelState.NLI_LOADED),
    (ModelState.IDLE, ModelState.NANO_LLM_LOADED),
    # Any model back to IDLE (unload)
    (ModelState.EMBEDDER_LOADED, ModelState.IDLE),
    (ModelState.RERANKER_LOADED, ModelState.IDLE),
    (ModelState.LLM_LOADED, ModelState.IDLE),
    (ModelState.NLI_LOADED, ModelState.IDLE),
    (ModelState.NANO_LLM_LOADED, ModelState.IDLE),
    # Common pipeline flows (direct swap via IDLE internally)
    (ModelState.EMBEDDER_LOADED, ModelState.RERANKER_LOADED),
    (ModelState.RERANKER_LOADED, ModelState.LLM_LOADED),
    (ModelState.LLM_LOADED, ModelState.NLI_LOADED),
    (ModelState.NLI_LOADED, ModelState.IDLE),
}


# ── FSM Manager ────────────────────────────────────────────────────────────


class FSMManager:
    """Finite State Machine for dynamic model lifecycle management.

    Enforces VRAM/RAM budgets by ensuring only one heavyweight model
    is loaded at a time. Provides hooks for load/unload callbacks.

    Usage::

        fsm = FSMManager()
        fsm.register_loader(ModelState.LLM_LOADED, load_llm_fn, unload_llm_fn)
        fsm.register_loader(ModelState.RERANKER_LOADED, load_reranker_fn, unload_reranker_fn)

        fsm.transition_to(ModelState.LLM_LOADED)     # loads LLM
        fsm.transition_to(ModelState.RERANKER_LOADED) # unloads LLM, loads reranker
    """

    def __init__(
        self,
        max_vram_mb: int | None = None,
        max_ram_mb: int | None = None,
    ):
        self.max_vram_mb = max_vram_mb or settings.MAX_VRAM_MB
        self.max_ram_mb = max_ram_mb or settings.MAX_RAM_MB
        self.state = ModelState.IDLE
        self._loaders: dict[ModelState, Callable[[], Any]] = {}
        self._unloaders: dict[ModelState, Callable[[], None]] = {}
        self._loaded_model: Any = None

    def register_loader(
        self,
        state: ModelState,
        loader: Callable[[], Any],
        unloader: Callable[[], None] | None = None,
    ) -> None:
        """Register load/unload callbacks for a model state.

        Args:
            state: The ``ModelState`` this loader corresponds to.
            loader: Callable that loads the model and returns it.
            unloader: Callable that frees the model from memory.
        """
        self._loaders[state] = loader
        if unloader:
            self._unloaders[state] = unloader

    def transition_to(self, target: ModelState) -> Any:
        """Transition to a new state, managing model lifecycle.

        Unloads the current model (if any) before loading the target.

        Args:
            target: The desired ``ModelState``.

        Returns:
            The loaded model instance (or ``None`` for IDLE).

        Raises:
            ValueError: If the transition is not allowed.
        """
        if target == self.state:
            logger.debug(f"Already in state {self.state.name}")
            return self._loaded_model

        # Validate transition
        if (self.state, target) not in _ALLOWED_TRANSITIONS:
            # Try going through IDLE
            if self.state != ModelState.IDLE:
                logger.info(
                    f"Transitioning through IDLE: {self.state.name} → IDLE → {target.name}"
                )
                self._unload_current()
            if (ModelState.IDLE, target) not in _ALLOWED_TRANSITIONS:
                raise ValueError(
                    f"Invalid transition: {self.state.name} → {target.name}"
                )

        # Unload current model
        if self.state != ModelState.IDLE:
            self._unload_current()

        # Load target model
        if target != ModelState.IDLE:
            self._load_model(target)

        return self._loaded_model

    def get_model(self) -> Any:
        """Return the currently loaded model (or None)."""
        return self._loaded_model

    @property
    def is_idle(self) -> bool:
        """Check if no models are loaded."""
        return self.state == ModelState.IDLE

    # ── Internal ────────────────────────────────────────────────────────

    def _unload_current(self) -> None:
        """Unload the current model and return to IDLE."""
        if self.state in self._unloaders:
            logger.info(f"Unloading model for state {self.state.name}")
            self._unloaders[self.state]()
        self._loaded_model = None
        self.state = ModelState.IDLE

    def _load_model(self, state: ModelState) -> None:
        """Load the model for the given state."""
        if state not in self._loaders:
            raise ValueError(
                f"No loader registered for state {state.name}. "
                f"Call register_loader() first."
            )
        logger.info(f"Loading model for state {state.name}")
        self._loaded_model = self._loaders[state]()
        self.state = state

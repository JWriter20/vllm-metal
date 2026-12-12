# SPDX-License-Identifier: Apache-2.0
"""Shared lifecycle base for the paged attention runtimes.

The three concrete runtimes (SDPA, MLA, hybrid) differ only in which caches they
allocate and how they wrap layers; their initialise-guard, warm-up, and
block-count plumbing is identical.  That shared plumbing lives here so there is
one copy instead of three.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

import mlx.core as mx

from vllm_metal.metal import warm_up_kernels

if TYPE_CHECKING:
    from vllm_metal.attention.context import PagedAttentionContext


class PagedAttentionRuntimeBase:
    """Common lifecycle for paged attention runtimes.

    Subclasses bind their primary paged cache to ``self._cache`` during storage
    initialization. The primary cache must expose ``num_blocks``. Secondary
    caches (e.g. the hybrid state cache) remain the subclass's concern.
    """

    # Primary paged cache; ``None`` until storage initialization. Subclasses
    # assign their concrete cache type when binding or allocating storage. The
    # class-level default ensures the guard below raises a clear RuntimeError
    # (not AttributeError) even for instances built via ``__new__``.
    _cache: Any = None

    # Feed a decode-only step to the model as a batch of one-token rows,
    # ``(N, 1)``, rather than one packed row ``(1, N)``. For model code that
    # treats a short ``(1, N)`` input as one sequence's block of N positions
    # and takes a slower, position-exact path for it (mlx-vlm's Qwen4). The
    # runtime's wrappers must accept ``(N, 1, D)`` hidden states.
    decode_rows_as_batch: bool = False
    # A layer needs the position of tokens outside the step (QSA block keys),
    # so the runner keeps each multimodal request's prompt positions.
    needs_prompt_positions: bool = False

    def _require_initialized(self, caller: str) -> Any:
        if self._cache is None:
            raise RuntimeError(f"{caller}() called before initialize()")
        return self._cache

    def warm_up(self) -> None:
        self._require_initialized("warm_up")
        warm_up_kernels()

    def num_blocks(self) -> int:
        return self._require_initialized("num_blocks").num_blocks

    def kv_scheduler_group_indices(self) -> tuple[int, ...]:
        """Return scheduler KV groups consumed by this runtime."""
        self._require_initialized("kv_scheduler_group_indices")
        return (0,)

    def kv_group_block_sizes(self) -> tuple[int, ...]:
        """Return scheduler page sizes owned by this runtime."""
        return (self._require_initialized("kv_group_block_sizes").block_size,)

    # Scheduler groups holding per-request state (mamba) blocks — empty for
    # runtimes whose layers are all block-table addressed.  The hybrid runtime
    # overwrites this when it adopts mamba cache groups so the runner forwards
    # those groups' block ids alongside the KV block tables.
    _state_group_indices: tuple[int, ...] = ()

    def state_scheduler_group_indices(self) -> tuple[int, ...]:
        """Return scheduler groups holding per-request state (mamba) blocks."""
        return self._state_group_indices

    def copy_blocks(self, block_copies: Sequence[tuple[int, int]]) -> None:
        """Apply scheduler copy-on-write operations to the primary cache."""
        self._require_initialized("copy_blocks").copy_blocks(block_copies)

    def zero_blocks(self, block_ids: Sequence[int]) -> None:
        """Dense KV pages need no zeroing; hybrid state overrides this hook."""
        del block_ids

    def release_kv_memory(self) -> None:
        """Free the KV cache memory for sleep mode; its contents are discarded."""
        raise NotImplementedError(
            f"Sleep mode does not support the {type(self).__name__} KV cache."
        )

    def restore_kv_memory(self) -> None:
        """Re-create the KV cache memory freed by ``release_kv_memory``."""
        raise NotImplementedError(
            f"Sleep mode does not support the {type(self).__name__} KV cache."
        )

    def needs_step_context(self) -> bool:
        """Return whether this runtime attaches request-ordered step metadata."""
        return False

    def populate_step_context(
        self,
        *,
        req_ids: list[str],
        ctx: PagedAttentionContext,
        state_block_ids: list[list[list[int]]] | None = None,
        step_positions: list[tuple[int, int]] | None = None,
    ) -> None:
        """Attach runtime-specific metadata to one forward-pass context."""
        del req_ids, ctx, state_block_ids, step_positions

    def extend_forward_eval_outputs(self, outputs: list[mx.array]) -> None:
        """Append runtime-owned side-effect arrays that must be eval'd."""
        del outputs

    def release_requests(self, req_ids: set[str]) -> None:
        """Release runtime-owned state for requests whose state is invalid."""
        del req_ids

    def materialize_pending_state(self) -> None:
        """Detach deferred runtime state from the lazy graph."""

# SPDX-License-Identifier: Apache-2.0
"""Let the shared-prefix checkpoint see a shared prefix that ends inside a block.

A hybrid model's cache block covers one page of recurrent state (864 tokens
for Qwen4 with MTP). With ``--prefix-match-unit 16`` and
``--enable-mamba-shared-prefix-checkpoint``, vLLM saves the recurrent state
where a second request is seen to diverge from a cached one, at any 16-token
boundary. It finds that point from the longest attention hit, but attention
blocks are keyed only at their end and at the last boundary of a prompt. Two
prompts that share 2,150 tokens therefore match up to 1,728, the divergence
goes unseen, and no later request reuses more than that either.

Attention KV is valid at every token, so this keys each cached attention block
at all of its boundaries. The second request then sees the shared prefix and
saves the state at its end, and the third resumes there.

Saving that state costs the second request one more prefill chunk, so a prefix
that reaches less than ``VLLM_METAL_PREFIX_INTERIOR_MIN_TOKENS`` into its last
block, such as the first tokens of a chat template, stays unseen. LoRA requests
are left alone unless ``VLLM_METAL_PREFIX_INTERIOR_REQUESTS=all``.
"""

from __future__ import annotations

from collections.abc import Sequence
from functools import wraps
from typing import Any, NamedTuple

from vllm.v1.core.kv_cache_manager import KVCacheManager
from vllm.v1.core.kv_cache_utils import (
    BlockHashWithGroupId,
    KVCacheBlock,
    make_block_hash_with_group_id,
)
from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager
from vllm.v1.request import Request

import vllm_metal.envs as envs


class _PendingKeys(NamedTuple):
    """Boundary keys of one block, registered once its KV has been written."""

    block: KVCacheBlock
    primary: BlockHashWithGroupId
    keys: list[BlockHashWithGroupId]


class InteriorKeyedAttentionManager(FullAttentionManager):
    """Full attention, keyed at every boundary; see the module docstring."""

    # Both set by `_key_interior_boundaries`: the coordinator builds the manager.
    # Per request, the first block that may still need keys and the length last
    # keyed. A prompt's tail block is keyed again once it fills up.
    _interior_next: dict[str, tuple[int, int]]
    _interior_min_tokens: int
    _interior_base_only: bool
    _interior_pending: list[_PendingKeys]

    def cache_blocks(
        self,
        request: Request,
        num_tokens: int,
        retention_interval: int | None = None,
        *,
        replay_boundaries: Sequence[int],
    ) -> None:
        super().cache_blocks(
            request, num_tokens, retention_interval, replay_boundaries=replay_boundaries
        )
        if self._interior_base_only and request.lora_request is not None:
            return
        blocks = self.req_to_blocks.get(request.request_id, ())
        idx, keyed_to = self._interior_next.get(request.request_id, (0, 0))
        while idx < len(blocks):
            block = blocks[idx]
            num_keyed = block.block_hash_num_tokens
            if block.is_null or block.block_hash is None or num_keyed is None:
                break
            if num_keyed > keyed_to:
                self._queue_interior_keys(request, block, idx, num_keyed)
                keyed_to = num_keyed
            if num_keyed < (idx + 1) * self.block_size:
                break
            idx += 1
        self._interior_next[request.request_id] = (idx, keyed_to)

    def _queue_interior_keys(
        self, request: Request, block: KVCacheBlock, idx: int, num_keyed: int
    ) -> None:
        unit = self.block_pool.hash_block_size
        # Key i stands for the first (i + 1) * unit tokens.
        start = idx * self.block_size + max(self._interior_min_tokens, unit)
        first, last = -(-start // unit) - 1, num_keyed // unit - 1
        if first >= last:
            return

        def key_at(i: int) -> BlockHashWithGroupId:
            return make_block_hash_with_group_id(
                request.block_hashes[i], self.kv_cache_group_id
            )

        def held_elsewhere(key: BlockHashWithGroupId) -> bool:
            holder = self.block_pool.cached_block_hash_to_block.get_one_block(key)
            return holder is not None and holder.block_id != block.block_id

        # A reused prefix is keyed already, by the block it was copied from.
        stop_at_reused = held_elsewhere(key_at(first))
        keys: list[BlockHashWithGroupId] = []
        for i in reversed(range(first, last)):
            key = key_at(i)
            if stop_at_reused and held_elsewhere(key):
                break
            keys.append(key)
        if not keys:
            return
        assert block.block_hash is not None
        self._interior_pending.append(_PendingKeys(block, block.block_hash, keys))

    def new_step_starts(self) -> None:
        """Register the boundary keys of the blocks the last step wrote.

        A hit inside a block copies the block before the forward, so a block
        must not be reachable there in the step that writes it.
        """
        super().new_step_starts()
        pending, self._interior_pending = self._interior_pending, []
        for block, primary, keys in pending:
            # Evicted since, or filled up and queued again under its new key.
            if block.block_hash != primary:
                continue
            for key in keys:
                self.block_pool._insert_block_hash(key, block, num_tokens=None)

    def pop_blocks_for_free(self, request_id: str) -> list[KVCacheBlock]:
        self._interior_next.pop(request_id, None)
        return super().pop_blocks_for_free(request_id)

    def reset_prefix_cache(self) -> None:
        self._interior_pending.clear()
        super().reset_prefix_cache()


def _key_interior_boundaries(kv_cache_manager: KVCacheManager) -> None:
    """Key the attention blocks of a manager that saves shared-prefix states."""
    if (
        not envs.VLLM_METAL_PREFIX_INTERIOR_KEYS
        or not kv_cache_manager.mamba_shared_prefix_checkpoint
        # KV events describe whole blocks; these keys have no stored event.
        or kv_cache_manager.enable_kv_cache_events
    ):
        return
    for manager in kv_cache_manager.coordinator.single_type_managers:
        if (
            type(manager) is FullAttentionManager
            and manager.block_size > manager.block_pool.hash_block_size
        ):
            manager.__class__ = InteriorKeyedAttentionManager
            manager._interior_next = {}
            manager._interior_pending = []
            manager._interior_min_tokens = envs.VLLM_METAL_PREFIX_INTERIOR_MIN_TOKENS
            manager._interior_base_only = (
                envs.VLLM_METAL_PREFIX_INTERIOR_REQUESTS == "base"
            )


def register() -> None:
    """Apply to every KV cache manager vLLM builds in this process.

    Remove when vLLM finds shared prefixes that end inside an attention block.
    Installed as a general plugin, which vLLM also loads in the engine core
    process, where the scheduler lives.
    """
    original = KVCacheManager.__init__
    if getattr(original, "_metal_interior_prefix_keys", False):
        return

    @wraps(original)
    def init(self: Any, *args: Any, **kwargs: Any) -> None:
        original(self, *args, **kwargs)
        _key_interior_boundaries(self)

    init._metal_interior_prefix_keys = True  # type: ignore[attr-defined]
    KVCacheManager.__init__ = init

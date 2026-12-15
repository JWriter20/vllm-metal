# SPDX-License-Identifier: Apache-2.0
"""Qwen4's per-layer n-gram embedding (PLE) with per-request paged state.

A request's state is the tail of the dilated convolution input and its last
``ngram_size - 1`` token ids. A fresh request starts from a zeroed tail and
EOS context, as mlx-vlm's own cache does.
"""

from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass
from itertools import pairwise
from typing import Any

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx_vlm.models.cache import ArraysCache

from vllm_metal.attention.caches.state_cache import PagedStateCache
from vllm_metal.attention.context import PagedAttentionContext, get_context
from vllm_metal.attention.impls.gdn_spec import is_spec_verify_batch

# mlx-vlm keeps the convolution tail and token context in these cache slots.
_CONV_TAIL_SLOT = 2
_TOKEN_CONTEXT_SLOT = 3


def is_ple_layer(module: nn.Module) -> bool:
    return hasattr(module, "ple_embedding") and hasattr(module, "short_conv_state_len")


class _HostNGrams:
    """mlx-vlm's n-gram ids and table rows, computed from host token ids.

    mlx-vlm hashes the token history on the GPU and syncs the ids back to pick
    table shards, one round trip in the middle of every step. The runner
    already holds the token ids, so the hash runs in numpy and the lookup
    needs nothing from the GPU.
    """

    def __init__(self, embedding: nn.Module) -> None:
        self.eos = int(embedding.eos_token_id)
        self.ngram_size = int(embedding.ngram_size)
        self.context_len = int(embedding.context_len)
        self.heads_per_ngram = int(embedding.heads_per_ngram)
        self.multipliers = [int(m) for m in embedding.layer_multipliers.tolist()]
        self.sizes = np.array(embedding.ngram_heads_vocab_sizes.tolist(), np.int64)
        self.offsets = np.array(embedding.ngram_heads_offsets.tolist(), np.int64)
        table = embedding.ngram_embedding
        # A table this plugin left in the checkpoint reads its own rows.
        self.read_rows = getattr(table, "read_rows", None)
        self.shards = getattr(table, "shards", ())
        self.shard_offsets = np.array(table.shard_offsets, np.int64)
        self.dims = int(table.dims)

    @staticmethod
    def supported(embedding: nn.Module) -> bool:
        table = getattr(embedding, "ngram_embedding", None)
        return hasattr(table, "read_rows") or (
            bool(getattr(table, "shards", ())) and hasattr(table, "shard_offsets")
        )

    def ids(self, history: np.ndarray, length: int) -> np.ndarray:
        """Table rows of the last ``length`` tokens of ``(rows, tokens)`` ids."""
        num_tokens = history.shape[1]
        positions = np.arange(num_tokens)
        eos_positions = np.where(history == self.eos, positions, -1)
        last_eos = np.maximum.accumulate(eos_positions, axis=1)
        previous_eos = np.concatenate(
            [np.full((history.shape[0], 1), -1), last_eos[:, :-1]], axis=1
        )
        in_segment = positions[None] - (previous_eos + 1)
        shifted = [history]
        for shift in range(1, self.ngram_size):
            source = positions - shift
            valid = (in_segment >= shift) & (source[None] >= 0)
            shifted.append(np.where(valid, history[:, np.maximum(source, 0)], self.eos))
        blocks = []
        for ngram in range(2, self.ngram_size + 1):
            start = (ngram - 2) * self.heads_per_ngram
            end = start + self.heads_per_ngram
            mixed = shifted[0] * self.multipliers[0]
            for position in range(1, ngram):
                mixed = mixed ^ (shifted[position] * self.multipliers[position])
            blocks.append(
                mixed[..., None] % self.sizes[start:end] + self.offsets[start:end]
            )
        return np.concatenate(blocks, axis=-1)[:, num_tokens - length :]

    def rows(self, ids: np.ndarray) -> mx.array:
        """Embeddings ``(tokens, heads * dims)`` of ``(tokens, heads)`` ids."""
        flat = ids.reshape(-1)
        if self.read_rows is not None:
            return self.read_rows(flat).reshape(ids.shape[0], -1)
        shard_of = np.searchsorted(self.shard_offsets, flat, side="right") - 1
        order = np.argsort(shard_of, kind="stable")
        touched, starts = np.unique(shard_of[order], return_index=True)
        ends = [*starts[1:], flat.size]
        local = flat - self.shard_offsets[shard_of]
        shards = [self.shards[int(index)] for index in touched]
        if all(hasattr(shard, "_rows") for shard in shards):
            # Tables left on disk (mlx-vlm's offloaded floating-point shards).
            out = np.empty((flat.size, self.dims), dtype=shards[0]._rows.dtype)
            for shard, start, end in zip(shards, starts, ends, strict=True):
                picked = order[start:end]
                out[picked] = shard._rows[local[picked]]
            values = mx.array(out).view(shards[0]._dtype)
        else:
            parts = [
                shard(mx.array(local[order[start:end]], dtype=mx.int32))
                for shard, start, end in zip(shards, starts, ends, strict=True)
            ]
            inverse = np.empty(flat.size, dtype=np.int32)
            inverse[order] = np.arange(flat.size, dtype=np.int32)
            values = parts[0] if len(parts) == 1 else mx.concatenate(parts, axis=0)
            values = values[mx.array(inverse)]
        return values.reshape(ids.shape[0], -1)


def _merge_resident_shards(table: nn.Module) -> bool:
    """Make one table of mlx-vlm's row shards when they all live in memory.

    mlx-vlm keeps the table in row shards and syncs the ids to the host to
    pick among them. One array is a plain lazy gather: the step's graph no
    longer waits for its own token ids, so the decode pipeline can build and
    submit it while the previous step still runs. Shards left on disk
    (floating-point checkpoints) cannot be merged; see ``_HostNGrams``.
    """
    if "merged_weight" in table:
        return True
    shards = list(getattr(table, "shards", ()))
    if not shards:
        return False
    if all(type(shard) is nn.Embedding for shard in shards):
        names: tuple[str, ...] = ("weight",)
        quantization = None
    elif all(
        type(shard) is nn.QuantizedEmbedding and "biases" in shard for shard in shards
    ) and (len({(shard.group_size, shard.bits, shard.mode) for shard in shards}) == 1):
        names = ("weight", "scales", "biases")
        quantization = (shards[0].group_size, shards[0].bits, shards[0].mode)
    else:
        return False

    merged = [mx.concatenate([shard[name] for shard in shards]) for name in names]
    mx.eval(*merged)
    for name, array in zip(names, merged, strict=True):
        table[f"merged_{name}"] = array
    table.shards = []  # the merged copy replaces them
    cls = type(table)

    def call(self: nn.Module, indices: mx.array) -> mx.array:
        rows = indices.astype(mx.int32)
        if quantization is None:
            return self["merged_weight"][rows]
        group_size, bits, mode = quantization
        return mx.dequantize(
            self["merged_weight"][rows],
            scales=self["merged_scales"][rows],
            biases=self["merged_biases"][rows],
            group_size=group_size,
            bits=bits,
            mode=mode,
        )

    table.__class__ = type(cls.__name__, (cls,), {"__call__": call})
    return True


def _accept_preset_embeddings(embedding: nn.Module) -> None:
    """Let the wrapper hand mlx-vlm's layer embeddings it has looked up."""
    cls = type(embedding)
    if getattr(cls, "_accepts_preset", False):
        return

    def call(self: nn.Module, input_ids: mx.array, cache: object) -> mx.array:
        preset = getattr(self, "_preset", None)
        return cls.__call__(self, input_ids, cache) if preset is None else preset

    embedding.__class__ = type(
        cls.__name__, (cls,), {"__call__": call, "_accepts_preset": True}
    )


@dataclass(slots=True)
class _PLEVerifyStash:
    """One PLE layer's verify-span state, held until acceptance."""

    wrapper: PLEPagedWrapper
    request_indices: list[int]
    request_ids: list[str] | None
    host_contexts: dict[tuple[str, int], Any] | None
    slots: list[int]
    spans: list[int]
    tokens: list[np.ndarray]
    # Per step row (all requests of the step), as gathered / written.
    tails_before: mx.array
    contexts_before: mx.array
    tails_after: mx.array


def apply_ple_spec_acceptance(
    state_cache: PagedStateCache, committed_rows: list[int]
) -> None:
    """Rewind PLE state of requests that rejected part of their verify span.

    The convolution tail after ``j`` span tokens is a window of the tail
    before the span followed by the span's convolution inputs; for spans no
    longer than the tail, those inputs are the last rows of the tail after
    the span. The token context is a window of the token history.
    """
    stash = state_cache.ple_verify_stash
    state_cache.ple_verify_stash = None
    if not stash:
        return
    for layer in stash:
        wrapper = layer.wrapper
        cache_idx = wrapper._cache_idx
        state_len = int(wrapper._inner.short_conv_state_len)
        context_len = layer.contexts_before.shape[1]
        tails: list[mx.array] = []
        contexts: list[np.ndarray] = []
        slots: list[int] = []
        for k, row in enumerate(layer.request_indices):
            kept, span = committed_rows[row], layer.spans[k]
            if not 1 <= kept <= span:
                raise ValueError("committed rows must be within the PLE verify span")
            if kept == span:
                continue
            window = mx.concatenate(
                [layer.tails_before[row], layer.tails_after[row, state_len - span :]]
            )
            tails.append(window[kept : kept + state_len])
            history = np.concatenate(
                [np.array(layer.contexts_before[row], np.int64), layer.tokens[k]]
            )
            contexts.append(history[kept : kept + context_len])
            slots.append(layer.slots[k])
            if layer.host_contexts is not None and layer.request_ids is not None:
                layer.host_contexts.pop((layer.request_ids[k], cache_idx), None)
        if not slots:
            continue
        ids = mx.array(slots, dtype=mx.int32)
        state_cache.write_conv_rows(cache_idx, mx.stack(tails), ids)
        state_cache.write_recurrent_rows(
            cache_idx, mx.array(np.stack(contexts)).astype(mx.float32), ids
        )


class PLEPagedWrapper(nn.Module):
    """Run mlx-vlm's PLE layer once per packed request, or once per decode step."""

    def __init__(
        self,
        inner: nn.Module,
        layer_idx: int,
        cache_idx: int,
        state_cache: PagedStateCache,
    ) -> None:
        super().__init__()
        object.__setattr__(self, "_inner", inner)
        host = None
        table = getattr(inner.ple_embedding, "ngram_embedding", None)
        if table is not None and not _merge_resident_shards(table):
            if _HostNGrams.supported(inner.ple_embedding):
                host = _HostNGrams(inner.ple_embedding)
                _accept_preset_embeddings(inner.ple_embedding)
        object.__setattr__(self, "_host", host)
        self.rebind_state_cache(state_cache, cache_idx=cache_idx)

    def rebind_state_cache(
        self, state_cache: PagedStateCache, *, cache_idx: int
    ) -> None:
        object.__setattr__(self, "_state_cache", state_cache)
        object.__setattr__(self, "_cache_idx", cache_idx)

    def __call__(
        self,
        hidden_states: mx.array,
        input_ids: mx.array,
        cache: object | None,
        mask: mx.array | None,
    ) -> mx.array:
        ctx = get_context()
        if ctx is None:
            return self._inner(hidden_states, input_ids, cache, mask)

        state_cache = self._state_cache
        cache_idx = self._cache_idx
        boundaries = ctx.cu_seqlens
        num_requests = len(boundaries) - 1
        slots = state_cache.step_slot_ids(ctx, cache_idx, num_requests)
        ids = mx.array(slots, dtype=mx.int32)
        tails = state_cache.gather_conv_rows(cache_idx, ids).astype(hidden_states.dtype)
        contexts = state_cache.gather_recurrent_rows(cache_idx, ids).astype(mx.int64)
        gathered = (tails, contexts)

        host = self._host
        embeddings = None
        if host is not None and ctx.request_ids is not None:
            embeddings, previous, contexts = self._host_lookup(ctx, input_ids, contexts)
            # Not the gathered rows: nothing in this step reads those, so they
            # would be evaluated only after the step has written its own.
            gathered = (tails, previous)
        else:
            fresh = mx.array([offset == 0 for offset in ctx.offsets])[:, None]
            contexts = mx.where(fresh, self._inner.ple_embedding.eos_token_id, contexts)

        if boundaries == list(range(num_requests + 1)):
            # One token per request: a single batched call.
            outputs, tails, new_contexts = self._run(
                hidden_states.reshape(num_requests, 1, -1),
                input_ids.reshape(num_requests, 1),
                tails,
                contexts,
                None if embeddings is None else embeddings[:, None],
            )
            outputs = outputs.reshape(*hidden_states.shape)
        else:
            # LoRA routes by the step's packed rows; each of these calls sees
            # one request's.
            lora_rows = getattr(
                getattr(self._inner.key_proj, "punica_wrapper", None), "rows", None
            )
            runs = []
            for request, (start, end) in enumerate(pairwise(boundaries)):
                with lora_rows(start, end) if lora_rows else nullcontext():
                    runs.append(
                        self._run(
                            hidden_states[:, start:end],
                            input_ids[:, start:end],
                            tails[request : request + 1],
                            contexts[request : request + 1],
                            None if embeddings is None else embeddings[None, start:end],
                        )
                    )
            outputs = mx.concatenate([run[0] for run in runs], axis=1)
            tails = mx.concatenate([run[1] for run in runs], axis=0)
            new_contexts = mx.concatenate([run[2] for run in runs], axis=0)

        if embeddings is not None:
            new_contexts = contexts
        if is_spec_verify_batch(ctx.num_decode_requests, boundaries):
            self._stash_verify(ctx, slots, input_ids, gathered, tails)
        state_cache.write_conv_rows(cache_idx, tails, ids)
        state_cache.write_recurrent_rows(
            cache_idx, new_contexts.astype(mx.float32), ids
        )
        return outputs

    def _stash_verify(
        self,
        ctx: PagedAttentionContext,
        slots: list[int],
        input_ids: mx.array,
        gathered: tuple[mx.array, mx.array],
        tails: mx.array,
    ) -> None:
        """Keep what a partial accept needs to rewind this layer's state."""
        boundaries = ctx.cu_seqlens
        rows = [
            i
            for i in range(ctx.num_decode_requests)
            if boundaries[i + 1] - boundaries[i] > 1
        ]
        state_len = int(self._inner.short_conv_state_len)
        spans = [boundaries[i + 1] - boundaries[i] for i in rows]
        if max(spans) > state_len:
            raise NotImplementedError(
                f"PLE verify spans are limited to {state_len} tokens; got {max(spans)}"
            )
        tokens = np.array(input_ids, dtype=np.int64).reshape(-1)
        stash = self._state_cache.ple_verify_stash
        if stash is None:
            stash = self._state_cache.ple_verify_stash = []
        stash.append(
            _PLEVerifyStash(
                wrapper=self,
                request_indices=rows,
                request_ids=(
                    None
                    if ctx.request_ids is None
                    else [ctx.request_ids[i] for i in rows]
                ),
                host_contexts=ctx.ple_host_contexts,
                slots=[slots[i] for i in rows],
                spans=spans,
                tokens=[tokens[boundaries[i] : boundaries[i + 1]] for i in rows],
                tails_before=gathered[0],
                contexts_before=gathered[1],
                tails_after=tails,
            )
        )

    def _host_lookup(
        self, ctx: PagedAttentionContext, input_ids: mx.array, contexts: mx.array
    ) -> tuple[mx.array, mx.array, mx.array]:
        """Embeddings of the step's tokens and each request's context before
        and after them.

        A request's last tokens are kept on the host between its steps; the
        state rows are read back only for a request that resumes from a
        checkpoint (a cached prefix, or after preemption).
        """
        host = self._host
        store = ctx.ple_host_contexts
        assert ctx.request_ids is not None and ctx.cu_seqlens is not None
        tokens = np.array(input_ids, dtype=np.int64).reshape(-1)
        previous: list[np.ndarray | None] = []
        for req_id, offset in zip(ctx.request_ids, ctx.offsets, strict=True):
            kept = None if store is None else store.get((req_id, self._cache_idx))
            if offset == 0:
                previous.append(np.full(host.context_len, host.eos, dtype=np.int64))
            elif kept is not None and kept[0] == offset:
                previous.append(kept[1])
            else:
                previous.append(None)
        if any(context is None for context in previous):
            stored = np.array(contexts, dtype=np.int64)
            previous = [
                stored[row] if context is None else context
                for row, context in enumerate(previous)
            ]

        histories = [
            np.concatenate([context, tokens[start:end]])
            for context, (start, end) in zip(
                previous, pairwise(ctx.cu_seqlens), strict=True
            )
        ]
        lengths = {len(history) for history in histories}
        if len(lengths) == 1:
            table_ids = host.ids(np.stack(histories), lengths.pop() - host.context_len)
            table_ids = table_ids.reshape(tokens.size, -1)
        else:
            table_ids = np.concatenate(
                [
                    host.ids(history[None], len(history) - host.context_len)[0]
                    for history in histories
                ]
            )
        next_contexts = np.stack([h[len(h) - host.context_len :] for h in histories])
        if store is not None:
            for row, (req_id, offset, (start, end)) in enumerate(
                zip(ctx.request_ids, ctx.offsets, pairwise(ctx.cu_seqlens), strict=True)
            ):
                store[(req_id, self._cache_idx)] = (
                    offset + end - start,
                    next_contexts[row],
                )
        return (
            host.rows(table_ids),
            mx.array(np.stack(previous)),
            mx.array(next_contexts),
        )

    def _run(
        self,
        hidden_states: mx.array,
        input_ids: mx.array,
        tails: mx.array,
        contexts: mx.array,
        embeddings: mx.array | None,
    ) -> tuple[mx.array, mx.array, mx.array]:
        cache = ArraysCache(4)
        cache[_CONV_TAIL_SLOT] = tails
        cache[_TOKEN_CONTEXT_SLOT] = contexts
        embedding = self._inner.ple_embedding
        if embeddings is not None:
            object.__setattr__(embedding, "_preset", embeddings)
        try:
            outputs = self._inner(hidden_states, input_ids, cache, None)
        finally:
            if embeddings is not None:
                object.__setattr__(embedding, "_preset", None)
        return outputs, cache[_CONV_TAIL_SLOT], cache[_TOKEN_CONTEXT_SLOT]

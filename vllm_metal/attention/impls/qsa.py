# SPDX-License-Identifier: Apache-2.0
"""Qwen Sparse Attention (QSA) on the paged KV cache.

A QSA layer scores every complete block of ``compress_ratio`` tokens with a
small indexer and lets each query attend the ``token_budget //
compress_ratio`` best blocks plus the incomplete block it sits in. A query
whose context has no more complete blocks than that attends all of it, so the
ordinary paged kernels serve those rows unchanged.

Per token the indexer keeps one raw key. Each row can select among two kinds
of block:

- blocks that complete inside the dense range (the first ``block_topk``) are
  pooled from the cached raw keys when a sparse row scores them, so requests
  that stay dense, the common case, never compute a block key;
- later blocks are pooled once, by the step that completes them (always a
  step with sparse rows), and stored at the slot of the block's last token.

Both keys live in the KV pages beside the values, so the scheduler sizes,
shares and copies them with K/V.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from functools import cache
from typing import Any

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from vllm_metal.attention.caches.kv_cache import MetalPagedKVCache
from vllm_metal.attention.context import PagedAttentionContext
from vllm_metal.metal import get_ops

# Bound on the float32 score matrix of one selection call.
_SCORE_CHUNK_BYTES = 1 << 30
# Up to this many sparse rows (decode steps) one kernel scores the blocks in
# place; longer steps (prefill) gather the keys once for a matrix product.
_SCORE_KERNEL_MAX_ROWS = 64


def is_qsa(module: nn.Module) -> bool:
    indexer = getattr(module, "indexer", None)
    return indexer is not None and hasattr(indexer, "index_qk_proj")


def qsa_index_key_dim(model_args: Mapping[str, Any], max_model_len: int) -> int:
    """Width of the indexer key each KV page keeps, or 0 when none is needed.

    Each KV page keeps the indexer keys beside its values: KV head 0's slot
    holds the token's raw key and KV head 1's the pooled key of the block the
    token completes, so the pages need at least two KV heads. A server whose
    ``max_model_len`` fits the indexer budget never selects blocks and keeps
    no indexer keys.
    """
    budget = model_args.get("indexer_budget")
    if not budget:
        return 0
    ratio = int(model_args["indexer_compress_ratio"])
    if max_model_len <= int(budget) + ratio - 1:
        return 0
    if model_args["num_key_value_heads"] < 2:
        raise NotImplementedError("QSA on Metal needs at least two KV heads")
    return int(model_args["indexer_head_dim"])


@dataclass(eq=False)
class _DenseBatch:
    """Rows the ordinary paged kernels serve, as one sub-batch."""

    query_indices: mx.array | None
    table_rows: mx.array
    seq_lens: mx.array
    cu_seqlens_q: mx.array
    max_seq_len: int


@dataclass(eq=False)
class _SparseRequest:
    """One request with sparse rows."""

    row_start: int  # into the packed sparse rows
    row_end: int
    num_blocks: int  # complete blocks once the step's tokens land
    table: np.ndarray


@dataclass(eq=False)
class QSAStepPlan:
    """Host-side geometry of one forward, shared by every QSA layer."""

    # Index-key update.
    pending_coords: tuple[mx.array, mx.array] | None
    block_gather: mx.array | None  # (new_blocks, ratio) into [pending; rows]
    block_positions: mx.array | None  # (3, 1, new_blocks)
    block_row_source: mx.array | None  # (rows,) into [new blocks; zero row]
    # Sparse rows; all None when every row is dense.
    sparse_rows: mx.array | None = None
    sparse_positions: mx.array | None = None  # (3, 1, sparse rows)
    sparse_requests: tuple[_SparseRequest, ...] = ()
    # Dense-range blocks of requests in their first sparse step: the raw keys
    # to pool, the blocks' positions and the slots their keys go to.
    backfill_coords: tuple[mx.array, mx.array] | None = None
    backfill_positions: mx.array | None = None  # (3, 1, blocks)
    backfill_slots: mx.array | None = None
    max_blocks: int = 0  # most complete blocks any sparse row can score
    kernel_tables: mx.array | None = None  # (requests, max pages)
    kernel_row_request: mx.array | None = None
    kernel_query_ends: mx.array | None = None
    dense: _DenseBatch | None = None
    restore_indices: mx.array | None = None


def _coords(table: np.ndarray, positions: np.ndarray, block_size: int) -> np.ndarray:
    """``(2, n)`` page ids and rows of ``positions`` in one request's table."""
    return np.stack([table[positions // block_size], positions % block_size])


def _token_positions(
    ctx: PagedAttentionContext, req: int, tokens: np.ndarray
) -> np.ndarray:
    """``(3, n)`` rotary positions of ``tokens`` (indices into request ``req``).

    A text request's token ``i`` sits at position ``i`` on every axis. A
    multimodal request supplies its prompt's positions and the shift of
    everything generated after it (``ctx.request_positions``).
    """
    entry = ctx.request_positions[req] if ctx.request_positions is not None else None
    if entry is None:
        return np.broadcast_to(tokens[None, :], (3, tokens.size))
    prompt, delta = entry
    inside = tokens < prompt.shape[1]
    out = np.broadcast_to((tokens + delta)[None, :], (3, tokens.size)).copy()
    out[:, inside] = prompt[:, tokens[inside]]
    return out


def _mx_positions(parts: list[np.ndarray]) -> mx.array:
    return mx.array(np.concatenate(parts, axis=1), dtype=mx.int32)[:, None, :]


def _mx_coords(coords: np.ndarray) -> tuple[mx.array, mx.array]:
    return mx.array(coords[0], dtype=mx.int32), mx.array(coords[1], dtype=mx.int32)


def build_step_plan(
    ctx: PagedAttentionContext,
    raw_block_tables: list[list[int]],
    block_size: int,
    *,
    ratio: int,
    block_topk: int,
    group_index: int | None = None,
) -> QSAStepPlan:
    cu = ctx.cu_seqlens
    assert cu is not None
    if ctx.segment_positions is not None and any(
        p is not None
        and (ctx.request_positions is None or ctx.request_positions[i] is None)
        for i, p in enumerate(ctx.segment_positions)
    ):
        raise NotImplementedError(
            "QSA indexer keys need each multimodal request's prompt positions "
            "(ctx.request_positions)."
        )
    num_rows = cu[-1]
    tables = [np.asarray(t, dtype=np.int64) for t in raw_block_tables]
    dense_limit = block_topk * ratio + ratio - 1  # longest fully dense context
    plan = _index_update_plan(ctx, tables, block_size, ratio, num_rows, dense_limit)

    sparse_rows: list[np.ndarray] = []
    sparse_pos: list[np.ndarray] = []
    sparse_rope: list[np.ndarray] = []
    sparse_req: list[tuple[int, int, int]] = []  # (request, rows, context)
    dense_rows: list[np.ndarray] = []
    dense_req: list[int] = []
    dense_seq_lens: list[int] = []
    dense_cu = [0]
    for req, offset in enumerate(ctx.offsets):
        start, end = cu[req], cu[req + 1]
        n = end - start
        num_dense = min(max(dense_limit - offset, 0), n)
        if num_dense:
            dense_rows.append(np.arange(start, start + num_dense))
            dense_req.append(req)
            dense_seq_lens.append(offset + num_dense)
            dense_cu.append(dense_cu[-1] + num_dense)
        if num_dense < n:
            sparse_rows.append(np.arange(start + num_dense, end))
            sparse_pos.append(np.arange(offset + num_dense, offset + n))
            sparse_rope.append(_token_positions(ctx, req, sparse_pos[-1]))
            sparse_req.append((req, n - num_dense, offset + n))
    if not sparse_rows:
        return plan

    rows = np.concatenate(sparse_rows)
    positions = np.concatenate(sparse_pos)
    plan.sparse_rows = mx.array(rows, dtype=mx.int32)
    plan.sparse_positions = _mx_positions(sparse_rope)
    max_pages = max(len(tables[req]) for req, _, _ in sparse_req)
    kernel_tables = np.zeros((len(sparse_req), max_pages), dtype=np.int32)
    row_request = np.empty(rows.size, dtype=np.int32)
    requests: list[_SparseRequest] = []
    backfill_coords: list[np.ndarray] = []
    backfill_blocks: list[np.ndarray] = []
    backfill_slots: list[np.ndarray] = []
    seen = 0
    for i, (req, count, context) in enumerate(sparse_req):
        table = tables[req]
        kernel_tables[i, : len(table)] = table
        row_request[seen : seen + count] = i
        requests.append(
            _SparseRequest(
                row_start=seen,
                row_end=seen + count,
                num_blocks=context // ratio,
                table=table,
            )
        )
        seen += count
        # Blocks a request completed in dense steps (its own, or those of the
        # request whose cached prefix it reuses) have no pooled key yet. They
        # all lie in the dense range; store them in the request's first
        # sparse step on these pages (a preempted request resumes on other
        # pages). Without a record of earlier steps, in every step.
        num_blocks = min(block_topk, ctx.offsets[req] // ratio)
        done = ctx.qsa_backfilled
        if done is not None and ctx.request_ids is not None:
            key = (ctx.request_ids[req], group_index)
            pages = table[: -(-num_blocks * ratio // block_size)].tobytes()
            if done.get(key) == pages:
                continue
            done[key] = pages
        if num_blocks:
            starts = np.arange(num_blocks) * ratio
            backfill_coords.append(
                _coords(table, np.arange(num_blocks * ratio), block_size)
            )
            backfill_blocks.append(_token_positions(ctx, req, starts))
            page, row = _coords(table, starts + ratio - 1, block_size)
            backfill_slots.append(page * block_size + row)
    plan.sparse_requests = tuple(requests)
    if backfill_coords:
        plan.backfill_coords = _mx_coords(np.concatenate(backfill_coords, axis=1))
        plan.backfill_positions = _mx_positions(backfill_blocks)
        plan.backfill_slots = mx.array(np.concatenate(backfill_slots), dtype=mx.int64)
    plan.max_blocks = max(context for _, _, context in sparse_req) // ratio
    plan.kernel_tables = mx.array(kernel_tables)
    plan.kernel_row_request = mx.array(row_request)
    plan.kernel_query_ends = mx.array((positions + 1).astype(np.int32))

    if dense_rows:
        dense_idx = np.concatenate(dense_rows)
        plan.dense = _DenseBatch(
            query_indices=mx.array(dense_idx, dtype=mx.int32),
            table_rows=mx.array(dense_req, dtype=mx.int32),
            seq_lens=mx.array(dense_seq_lens, dtype=mx.int32),
            cu_seqlens_q=mx.array(dense_cu, dtype=mx.int32),
            max_seq_len=max(dense_seq_lens),
        )
        order = np.concatenate([dense_idx, rows])
        restore = np.empty(num_rows, dtype=np.int32)
        restore[order] = np.arange(num_rows, dtype=np.int32)
        plan.restore_indices = mx.array(restore)
    return plan


def _index_update_plan(
    ctx: PagedAttentionContext,
    tables: list[np.ndarray],
    block_size: int,
    ratio: int,
    num_rows: int,
    dense_limit: int,
) -> QSAStepPlan:
    """Which pooled block keys this step stores, and from which raw keys.

    Only a request with sparse rows stores block keys: every block that
    completes past the dense range does so in such a step.
    """
    cu = ctx.cu_seqlens
    assert cu is not None
    completing = [
        (req, offset)
        for req, offset in enumerate(ctx.offsets)
        if offset + cu[req + 1] - cu[req] > dense_limit
        and (offset + cu[req + 1] - cu[req]) // ratio > offset // ratio
    ]
    if not completing:
        return QSAStepPlan(None, None, None, None)
    num_pending = sum(offset % ratio for _, offset in completing)
    pending_slots: list[np.ndarray] = []
    gather: list[np.ndarray] = []
    block_pos: list[np.ndarray] = []
    row_source = np.full(num_rows, -1, dtype=np.int64)
    pending_seen = 0
    blocks_seen = 0
    for req, offset in completing:
        start = cu[req]
        n = cu[req + 1] - start
        pending = offset % ratio
        first_block = offset // ratio
        last_block = (offset + n) // ratio
        positions = np.arange(first_block, last_block)[:, None] * ratio + np.arange(
            ratio
        )
        gather.append(
            np.where(
                positions >= offset,
                num_pending + start + positions - offset,
                pending_seen + positions - (offset - pending),
            )
        )
        block_pos.append(_token_positions(ctx, req, positions[:, 0]))
        row_source[start + positions[:, -1] - offset] = blocks_seen + np.arange(
            last_block - first_block
        )
        blocks_seen += last_block - first_block
        if pending:
            pending_slots.append(
                _coords(tables[req], np.arange(offset - pending, offset), block_size)
            )
            pending_seen += pending
    row_source[row_source < 0] = blocks_seen  # the appended zero row
    return QSAStepPlan(
        pending_coords=(
            _mx_coords(np.concatenate(pending_slots, axis=1)) if pending_slots else None
        ),
        block_gather=mx.array(np.concatenate(gather)),
        block_positions=_mx_positions(block_pos),
        block_row_source=mx.array(row_source),
    )


_QSA_PAGED_SOURCE = r"""
    uint row_idx = threadgroup_position_in_grid.y;
    uint simd_gid = simdgroup_index_in_threadgroup;
    uint simd_lid = thread_index_in_simdgroup;

    constexpr int BN = 32;
    constexpr int BD = 32;
    constexpr int per_thread = D_SIZE / BD;

    typedef float U;
    thread U q[per_thread];
    thread U o[per_thread];
    threadgroup U outputs[BN * BD];
    threadgroup U max_scores[BN];
    threadgroup U sum_exp_scores[BN];

    int query_row = int(row_idx / NUM_Q_HEADS);
    int q_head = int(row_idx) - query_row * NUM_Q_HEADS;
    long kv_head = long(q_head / GQA_FACTOR);
    int query_end = int(query_ends[query_row]);
    long table_base = long(row_request[query_row]) * long(params[6]);
    long k_base = params[0] + kv_head * params[4];
    long v_base = params[1] + kv_head * params[4];
    long page_stride = params[2];
    long row_stride = params[3];
    int page_size = int(params[5]);

    const device T* qptr =
        queries + (long(row_idx) * D_SIZE) + int(simd_lid) * per_thread;
    device T* optr = out + (long(row_idx) * D_SIZE) + int(simd_gid) * per_thread;

    U s = U(scale[0]);
    for (int i = 0; i < per_thread; ++i) {
        q[i] = s * static_cast<U>(qptr[i]);
        o[i] = 0;
    }

    long blocks_offset = long(query_row) * TOPK_BLOCKS;
    U max_score = -3.4028234663852886e38f;
    U sum_exp_score = 0;

    // Each SIMD group owns an interleaved subset of the selected tokens; the
    // final reduction combines their independent online-softmax states.
    for (int selected_idx = int(simd_gid); selected_idx < SELECTED_LENGTH + BN;
         selected_idx += BN) {
        int key_pos;
        bool valid;
        if (selected_idx < SELECTED_LENGTH) {
            int block_slot = selected_idx / BLOCK_SIZE;
            int block_idx = int(block_indices[blocks_offset + block_slot]);
            key_pos = block_idx * BLOCK_SIZE + (selected_idx - block_slot * BLOCK_SIZE);
            valid = block_idx >= 0 && key_pos < query_end;
        } else {
            // The incomplete block the query sits in: under BLOCK_SIZE tokens.
            key_pos = (query_end / BLOCK_SIZE) * BLOCK_SIZE +
                      (selected_idx - SELECTED_LENGTH);
            valid = key_pos < query_end;
        }

        U score = -3.4028234663852886e38f;
        long cell = 0;
        if (valid) {
            long page = long(tables[table_base + key_pos / page_size]);
            cell = page * page_stride + long(key_pos % page_size) * row_stride +
                   int(simd_lid) * per_thread;
            const device T* kptr = keys + k_base + cell;
            score = 0;
            for (int j = 0; j < per_thread; ++j) {
                score += q[j] * static_cast<U>(kptr[j]);
            }
            score = simd_sum(score);
        }

        U new_max = max(max_score, score);
        U factor = fast::exp(max_score - new_max);
        U exp_score = valid ? fast::exp(score - new_max) : U(0);
        max_score = new_max;
        sum_exp_score = sum_exp_score * factor + exp_score;

        if (valid) {
            const device T* vptr = values + v_base + cell;
            for (int j = 0; j < per_thread; ++j) {
                o[j] = o[j] * factor + exp_score * static_cast<U>(vptr[j]);
            }
        } else {
            for (int j = 0; j < per_thread; ++j) {
                o[j] *= factor;
            }
        }
    }

    if (simd_lid == 0) {
        max_scores[simd_gid] = max_score;
        sum_exp_scores[simd_gid] = sum_exp_score;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    max_score = max_scores[simd_lid];
    U new_max = simd_max(max_score);
    U factor = fast::exp(max_score - new_max);
    U total_sum = simd_sum(sum_exp_scores[simd_lid] * factor);

    for (int i = 0; i < per_thread; ++i) {
        outputs[simd_lid * BD + simd_gid] = o[i];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        o[i] = simd_sum(outputs[simd_gid * BD + simd_lid] * factor);
        o[i] = total_sum == 0 ? U(0) : (o[i] / total_sum);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (simd_lid == 0) {
        for (int i = 0; i < per_thread; ++i) {
            optr[i] = static_cast<T>(o[i]);
        }
    }
"""


@cache
def _qsa_paged_kernel() -> Any:
    return mx.fast.metal_kernel(
        name="qsa_paged_attention",
        input_names=[
            "queries",
            "keys",
            "values",
            "tables",
            "row_request",
            "query_ends",
            "block_indices",
            "scale",
            "params",
        ],
        output_names=["out"],
        header="#include <metal_simdgroup>\nusing namespace metal;\n",
        source=_QSA_PAGED_SOURCE,
        ensure_row_contiguous=False,
    )


def _kv_buffers(
    kv_cache: MetalPagedKVCache, layer_idx: int
) -> tuple[mx.array, mx.array, tuple[int, int, int, int, int]]:
    """Contiguous K and V backing arrays plus ``(k_offset, v_offset, page,
    row, head)`` element strides, without copying a strided layer view."""
    descriptors = getattr(kv_cache.key_caches, "descriptors", None)
    if descriptors is None:
        keys = kv_cache.key_caches[layer_idx]
        values = kv_cache.value_caches[layer_idx]
        _, rows, heads, dim = keys.shape
        return keys, values, (0, 0, rows * heads * dim, heads * dim, dim)
    k_region, _, k_strides, k_offset, dtype = descriptors[layer_idx]
    v_region, _, v_strides, v_offset, _ = kv_cache.value_caches.descriptors[layer_idx]
    if k_strides != v_strides:
        raise RuntimeError("QSA needs K and V views with the same strides")
    storage = kv_cache.key_caches.storage
    keys = storage.buffers[k_region].view(dtype)
    values = keys if v_region == k_region else storage.buffers[v_region].view(dtype)
    page, row, head, _ = k_strides
    return keys, values, (k_offset, v_offset, page, row, head)


def qsa_paged_attention(
    queries: mx.array,
    kv_cache: MetalPagedKVCache,
    layer_idx: int,
    plan: QSAStepPlan,
    block_indices: mx.array,
    *,
    scale: float,
    ratio: int,
    page_size: int,
    gqa_factor: int,
) -> mx.array:
    """Attend each row's selected blocks and tail straight from the KV pages."""
    num_rows, num_q_heads, head_dim = queries.shape
    if head_dim % 32:
        raise NotImplementedError(f"QSA needs head_dim divisible by 32: {head_dim}")
    keys, values, (k_offset, v_offset, page, row, head) = _kv_buffers(
        kv_cache, layer_idx
    )
    assert plan.kernel_tables is not None
    params = mx.array(
        [k_offset, v_offset, page, row, head, page_size, plan.kernel_tables.shape[1]],
        dtype=mx.int64,
    )
    topk = block_indices.shape[-1]
    return _qsa_paged_kernel()(
        inputs=[
            mx.contiguous(queries),
            keys,
            values,
            plan.kernel_tables,
            plan.kernel_row_request,
            plan.kernel_query_ends,
            mx.contiguous(block_indices),
            mx.array([scale], dtype=mx.float32),
            params,
        ],
        template=[
            ("T", queries.dtype),
            ("D_SIZE", head_dim),
            ("NUM_Q_HEADS", num_q_heads),
            ("GQA_FACTOR", gqa_factor),
            ("BLOCK_SIZE", ratio),
            ("TOPK_BLOCKS", topk),
            ("SELECTED_LENGTH", topk * ratio),
        ],
        grid=(1024, num_rows * num_q_heads, 1),
        threadgroup=(1024, 1, 1),
        output_shapes=[queries.shape],
        output_dtypes=[queries.dtype],
    )[0]


_QSA_SCORE_SOURCE = r"""
    uint block = thread_position_in_grid.x;
    uint row = thread_position_in_grid.y;
    int max_blocks = int(params[4]);
    if (int(block) >= max_blocks) {
        return;
    }
    float score = -INFINITY;
    if (int(block) < int(query_ends[row]) / BLOCK_SIZE) {
        long request = long(row_request[row]);
        // A block's key sits at the slot of the block's last token.
        int position = int(block) * BLOCK_SIZE + BLOCK_SIZE - 1;
        int page_size = int(params[2]);
        long page = long(tables[request * params[3] + position / page_size]);
        const device T* kptr = pages + params[0] + page * params[1] +
                               long(position % page_size) * params[5];
        float key[D_SIZE];
        for (int j = 0; j < D_SIZE; ++j) {
            key[j] = float(kptr[j]);
        }
        const device float* qptr = queries + long(row) * NUM_HEADS * D_SIZE;
        score = 0;
        for (int h = 0; h < NUM_HEADS; ++h) {
            float dot = 0;
            for (int j = 0; j < D_SIZE; ++j) {
                dot += qptr[h * D_SIZE + j] * key[j];
            }
            score += max(dot, 0.0f);
        }
    }
    out[long(row) * max_blocks + block] = score;
"""


@cache
def _qsa_score_kernel() -> Any:
    return mx.fast.metal_kernel(
        name="qsa_block_scores",
        input_names=[
            "queries",
            "pages",
            "tables",
            "row_request",
            "query_ends",
            "params",
        ],
        output_names=["out"],
        header="using namespace metal;\n",
        source=_QSA_SCORE_SOURCE,
        ensure_row_contiguous=False,
    )


def qsa_block_scores(
    queries: mx.array,
    kv_cache: MetalPagedKVCache,
    layer_idx: int,
    plan: QSAStepPlan,
    *,
    ratio: int,
    page_size: int,
) -> mx.array:
    """Indexer scores of ``queries`` (rows, heads, dim) against every block.

    The block keys are read in place from the KV pages. Blocks a row cannot
    see yet score ``-inf``.
    """
    views = kv_cache.index_block_caches
    region, _, (page, row, _, _), offset, dtype = views.descriptors[layer_idx]
    assert plan.kernel_tables is not None
    assert plan.kernel_row_request is not None
    assert plan.kernel_query_ends is not None
    num_rows, num_heads, dim = queries.shape
    params = mx.array(
        [offset, page, page_size, plan.kernel_tables.shape[1], plan.max_blocks, row],
        dtype=mx.int64,
    )
    return _qsa_score_kernel()(
        inputs=[
            queries,
            views.storage.buffers[region].view(dtype),
            plan.kernel_tables,
            plan.kernel_row_request,
            plan.kernel_query_ends,
            params,
        ],
        template=[
            ("T", dtype),
            ("D_SIZE", dim),
            ("NUM_HEADS", num_heads),
            ("BLOCK_SIZE", ratio),
        ],
        grid=(-(-plan.max_blocks // 32) * 32, num_rows, 1),
        threadgroup=(32, 1, 1),
        output_shapes=[(num_rows, plan.max_blocks)],
        output_dtypes=[mx.float32],
    )[0]


def _top_blocks(scores: mx.array, topk: int) -> mx.array:
    """Sorted ids of each row's ``topk`` best blocks."""
    num_blocks = scores.shape[-1]
    picked = mx.argpartition(scores, kth=num_blocks - topk, axis=-1)[
        ..., num_blocks - topk :
    ]
    return mx.sort(picked.astype(mx.int32), axis=-1)


class QSALayer:
    """One QSA layer's indexer keys and sparse rows on the paged cache."""

    def write_index_keys(
        self,
        inner: nn.Module,
        x: mx.array,
        ctx: PagedAttentionContext,
        *,
        kv_cache: MetalPagedKVCache,
        layer_idx: int,
        group_index: int | None,
        raw_block_tables: list[list[int]],
        slot_mapping: mx.array,
        cache_block_size: int,
        index_projection: mx.array | None = None,
        index_keys: mx.array | None = None,
    ) -> mx.array:
        """Store this step's indexer keys beside the values just written.

        Returns the indexer projection, which :meth:`forward` reuses for the
        queries. ``index_projection`` is that projection of ``x[0]`` when the
        caller has already computed it (the Qwen4 decode fast path merges it
        with Q/K/V), and ``index_keys`` its raw key part in the cache dtype.
        """
        indexer = inner.indexer
        ratio = indexer.compress_ratio
        plan = ctx.qsa_plans.get(group_index)
        if plan is None:
            plan = build_step_plan(
                ctx,
                raw_block_tables,
                cache_block_size,
                ratio=ratio,
                block_topk=indexer.block_topk,
                group_index=group_index,
            )
            ctx.qsa_plans[group_index] = plan

        raw_caches = kv_cache.index_raw_caches
        block_caches = kv_cache.index_block_caches
        if raw_caches is None:
            raise RuntimeError("QSA layer bound to a KV cache without indexer keys")
        num_rows = x.shape[1]
        if index_projection is None:
            index_projection = indexer.index_qk_proj(x[0])
        qk = index_projection.reshape(
            num_rows, indexer.n_heads + indexer.kv_heads, indexer.head_dim
        )
        raw = (
            mx.contiguous(qk[:, indexer.n_heads :].astype(kv_cache.dtype))
            if index_keys is None
            else index_keys
        )
        # A step without sparse rows stores no block key: the slot is only read
        # for blocks a sparse step completed, so it takes the raw key again.
        block_rows = raw
        if plan.block_gather is not None:
            flat = raw[:, 0]
            if plan.pending_coords is not None:
                pending = raw_caches.gather_coords(layer_idx, *plan.pending_coords)
                flat = mx.concatenate([pending[:, 0], flat], axis=0)
            pooled = self._pool(indexer, flat[plan.block_gather], plan.block_positions)
            pooled = mx.concatenate(
                [pooled.astype(raw.dtype), mx.zeros((1, indexer.head_dim), raw.dtype)]
            )
            block_rows = mx.contiguous(pooled[plan.block_row_source][:, None])
        raw_caches[layer_idx], block_caches[layer_idx] = get_ops().reshape_and_cache(
            raw,
            block_rows,
            raw_caches[layer_idx],
            block_caches[layer_idx],
            slot_mapping,
        )
        if plan.backfill_coords is not None:
            head = raw_caches.gather_coords(layer_idx, *plan.backfill_coords)
            head = head.reshape(-1, ratio, indexer.head_dim)
            pooled = self._pool(indexer, head, plan.backfill_positions)
            raw_caches[layer_idx], block_caches[layer_idx] = (
                get_ops().reshape_and_cache(
                    mx.contiguous(head[:, -1:]),
                    mx.contiguous(pooled.astype(raw.dtype)[:, None]),
                    raw_caches[layer_idx],
                    block_caches[layer_idx],
                    plan.backfill_slots,
                )
            )
        return qk

    @staticmethod
    def _pool(indexer: nn.Module, raw: mx.array, positions: mx.array) -> mx.array:
        """Block keys from ``(blocks, ratio, dim)`` raw keys, as mlx-vlm pools."""
        pooled = mx.mean(raw.astype(mx.float32), axis=1).astype(raw.dtype)
        pooled = indexer.k_layernorm(pooled)
        return indexer._apply_rope(pooled[None, None], positions)[0, 0]

    def forward(
        self,
        inner: nn.Module,
        ctx: PagedAttentionContext,
        q_3d: mx.array,
        qk: mx.array,
        *,
        kv_cache: MetalPagedKVCache,
        layer_idx: int,
        group_index: int | None,
        block_tables: mx.array,
        cache_block_size: int,
        scale: float,
        gqa_factor: int,
        dense: Callable[[mx.array, _DenseBatch, mx.array], mx.array],
    ) -> mx.array | None:
        """Attend the step's rows if any of them is sparse.

        Runs after the paged write, so the cached raw keys include this
        step's. Returns None when every row's context is short enough for
        dense attention, leaving the caller on its ordinary path.
        """
        plan = ctx.qsa_plans[group_index]
        if plan.sparse_rows is None:
            return None
        indexer = inner.indexer
        ratio = indexer.compress_ratio
        topk = indexer.block_topk

        query = indexer.q_layernorm(qk[plan.sparse_rows, : indexer.n_heads])
        query = indexer._apply_rope(
            query.transpose(1, 0, 2)[None], plan.sparse_positions
        )[0]
        query = mx.contiguous(query.transpose(1, 0, 2).astype(mx.float32))

        num_rows = query.shape[0]
        parts = []
        if num_rows <= _SCORE_KERNEL_MAX_ROWS:
            scores = qsa_block_scores(
                query,
                kv_cache,
                layer_idx,
                plan,
                ratio=ratio,
                page_size=cache_block_size,
            )
            parts.append(_top_blocks(scores, topk))
        else:
            block_caches = kv_cache.index_block_caches
            assert plan.kernel_query_ends is not None
            for request in plan.sparse_requests:
                ends = np.arange(request.num_blocks) * ratio + ratio - 1
                keys = block_caches.gather_coords(
                    layer_idx,
                    *_mx_coords(_coords(request.table, ends, cache_block_size)),
                )
                keys = keys[:, 0].astype(mx.float32).T
                blocks = mx.arange(request.num_blocks)[None]
                rows_per_chunk = max(
                    _SCORE_CHUNK_BYTES // (4 * indexer.n_heads * keys.shape[1]), 1
                )
                for start in range(request.row_start, request.row_end, rows_per_chunk):
                    rows = slice(start, min(start + rows_per_chunk, request.row_end))
                    scores = mx.maximum(query[rows] @ keys, 0).sum(axis=1)
                    counts = plan.kernel_query_ends[rows] // ratio
                    scores = mx.where(blocks < counts[:, None], scores, -mx.inf)
                    parts.append(_top_blocks(scores, topk))
        selected = parts[0] if len(parts) == 1 else mx.concatenate(parts, axis=0)

        sparse_out = qsa_paged_attention(
            q_3d[plan.sparse_rows],
            kv_cache,
            layer_idx,
            plan,
            selected,
            scale=scale,
            ratio=ratio,
            page_size=cache_block_size,
            gqa_factor=gqa_factor,
        )
        if plan.dense is None:
            return sparse_out
        batch = plan.dense
        dense_out = dense(
            q_3d[batch.query_indices], batch, block_tables[batch.table_rows]
        )
        return mx.concatenate([dense_out, sparse_out], axis=0)[plan.restore_indices]

# SPDX-License-Identifier: Apache-2.0
"""Serve mlx-vlm MoE layers from fixed pools of expert slots.

``vllm_metal.moe_offload`` stacks the routed experts anew for every call. This
module is the variant for mlx-vlm's ``SwitchGLU`` (Qwen4): each layer owns
arrays with room for some of its experts, missing experts are copied from the
mapped checkpoint straight into those arrays, and the layer runs its usual
kernels on them with remapped indices. Nothing is copied or stacked for an
expert that is already there, and the Qwen4 fast decode path can use the same
arrays.

A call that routes to more experts than a layer has slots (a long prefill)
runs from one of two buffers shared by all layers, each holding one whole
layer. While such a call computes, the next layer is copied into the other one.

Every call needs its routing on the host before its experts can run. On the
fast decode path ``PooledSwitchGLU.begin_later`` hands out slots that are
filled in afterwards, so that Python builds the next layer while the GPU
computes this one's routing.

Only weights live here. Adapters sit on the linear layers around the experts
and are not affected.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx_vlm.models.switch_layers import SwitchGLU
from vllm.logger import init_logger

from vllm_metal.expert_copy import Copier
from vllm_metal.moe_offload import OffloadedSwitchLayer
from vllm_metal.safetensors_offload import (
    DTYPES,
    SafetensorsMoEInfo,
    expert_arrays,
    index_checkpoint,
)

logger = init_logger(__name__)

# How fast a layer forgets which experts it used, per call. On traces of
# Qwen4-35B-A3B with MTP, 0.85 missed 7% fewer experts than 0.97 (4 GB).
_USAGE_DECAY = 0.85
_PROJECTIONS = ("gate_proj", "up_proj", "down_proj")


class _HostArray:
    """An evaluated MLX array whose memory the host writes in place.

    Apple GPUs share memory with the CPU, so bytes read into ``memory`` are
    what later kernels see. The caller makes sure no unfinished kernel still
    reads the bytes it replaces.
    """

    def __init__(self, shape: tuple[int, ...], dtype: str) -> None:
        np_dtype, mx_dtype = DTYPES[dtype]
        raw = mx.zeros(shape, dtype=getattr(mx, np.dtype(np_dtype).name))
        mx.eval(raw)
        host = np.array(raw, copy=False)
        self.array = raw if raw.dtype == mx_dtype else raw.view(mx_dtype)
        mx.eval(self.array)
        self.memory = host.reshape(shape[0], -1).view(np.uint8)
        self._check_shared()

    def _check_shared(self) -> None:
        """Fail at load, not with wrong weights, if MLX ever copies here."""
        self.memory[-1, -1] = 1
        shared = mx.any(self.array[-1].view(mx.uint8)).item()
        self.memory[-1, -1] = 0
        if not shared:
            raise RuntimeError("MLX array memory is not shared with the host.")


class _Buffer:
    """Room for ``slots`` experts of one layer: one array per tensor."""

    def __init__(
        self, tensors: Mapping[str, list[SafetensorsMoEInfo]], slots: int
    ) -> None:
        self.slots = slots
        self.arrays = {
            (projection, info.name): _HostArray((slots, *info.shape), info.dtype)
            for projection, infos in tensors.items()
            for info in infos
        }
        # Address of each tensor, and the bytes of one expert in it.
        memories = [host.memory for host in self.arrays.values()]
        self.bases = np.array([m.ctypes.data for m in memories], np.int64)
        self.sizes = np.array([m.shape[1] for m in memories], np.int64)

    def bind(self, layer: nn.Module) -> None:
        for (projection, name), host in self.arrays.items():
            layer[projection][name] = host.array

    def addresses(self, slots: np.ndarray) -> np.ndarray:
        """Of every tensor of ``slots``: ``(len(slots), tensors)``."""
        return self.bases + slots[:, None] * self.sizes


@dataclass(slots=True)
class _Ahead:
    """A whole layer being copied into ``buffer`` before its call."""

    pool: LayerPool
    buffer: _Buffer
    copy: Any


@dataclass(slots=True)
class _Later:
    """A call that was built before its routing was known."""

    pool: LayerPool
    indices: mx.array
    last_output: mx.array | None
    slots: np.ndarray


class ExpertPools:
    """The pools of all layers, and the copies and buffers they share."""

    # The pools and buffers are allocated at load, so the model's measured
    # memory already includes them.
    reserved_bytes = 0

    def __init__(self) -> None:
        self.copier = Copier()
        self._whole: list[_Buffer] = []
        self._ahead: _Ahead | None = None
        self._later: _Later | None = None
        # Output of the last call. Evaluating it finishes every kernel that
        # read a pool: each earlier call is an input of a later one, or was
        # evaluated here itself.
        self._last_output: mx.array | None = None
        self.hits = 0
        self.misses = 0
        self.whole_layer_calls = 0

    def address(self, path: Path, offset: int, size: int) -> int:
        """Where byte ``offset`` of a checkpoint file is mapped."""
        mapped = self.copier.map(path)
        if offset + size > mapped.size:
            raise ValueError(f"{path} ended at byte {mapped.size} inside an expert.")
        return mapped.ctypes.data + offset

    def share(self, whole: list[_Buffer]) -> None:
        self._whole = whole

    def sync(self, indices: mx.array) -> np.ndarray:
        """Routing on the host, with no kernel left that reads a pool."""
        self.settle()
        last_output, self._last_output = self._last_output, None
        return self._wait(indices, last_output)

    @staticmethod
    def _wait(indices: mx.array, last_output: mx.array | None) -> np.ndarray:
        if last_output is None:
            mx.eval(indices)
        else:
            mx.eval(indices, last_output)
        return np.asarray(indices)

    def later(self, pool: LayerPool, indices: mx.array, slots: np.ndarray) -> None:
        """Have ``slots`` filled in for ``indices`` by the next ``settle``.

        The call before this one is settled and handed to the GPU first and on
        its own, so that it runs while the kernels up to ``indices`` are still
        being encoded.
        """
        self.settle()
        last_output, self._last_output = self._last_output, None
        if last_output is not None:
            mx.async_eval(last_output)
        mx.async_eval(indices)
        self._later = _Later(pool, indices, last_output, slots)

    def settle(self) -> None:
        """Bring in the experts of a call whose slots were promised."""
        later, self._later = self._later, None
        if later is not None:
            routes = self._wait(later.indices, later.last_output)
            later.slots[...] = later.pool.admit(routes)

    def hold(self, output: mx.array) -> None:
        self._last_output = output

    def whole_layer(self, pool: LayerPool, touched: np.ndarray) -> _Buffer:
        """A buffer with the ``touched`` experts of ``pool`` at their own
        index, copied ahead if the previous layer asked for it."""
        self.whole_layer_calls += 1
        ahead, self._ahead = self._ahead, None
        if ahead is not None:
            self.copier.finish(ahead.copy)
        if ahead is not None and ahead.pool is pool:
            buffer = ahead.buffer
        else:
            buffer = self._whole[0]
            self.copier.finish(pool.fill(buffer, touched))
        # Most of the layer was needed, so the next one will be as well.
        if 4 * touched.size >= 3 * pool.num_experts and pool.next is not None:
            other = self._whole[buffer is self._whole[0]]
            copy = pool.next.fill(other, np.arange(pool.next.num_experts))
            self._ahead = _Ahead(pool.next, other, copy)
        return buffer

    def drop_ahead(self, pool: LayerPool) -> None:
        """End a copy ahead that still reads ``pool``'s slots."""
        if self._ahead is not None and self._ahead.pool is pool:
            ahead, self._ahead = self._ahead, None
            self.copier.finish(ahead.copy)

    def clear(self) -> None:
        """Kept for the runner's warm-up hook: pools are fixed memory, and
        experts the warm-up loaded do no harm."""

    def close(self) -> None:
        """Wait for a pending copy and unmap the checkpoint."""
        ahead, self._ahead = self._ahead, None
        if ahead is not None:
            self.copier.finish(ahead.copy)
        self.copier.close()
        self._later = None
        self._last_output = None


def _layout(tensors: Mapping[str, list[SafetensorsMoEInfo]]) -> list[Any]:
    return [
        (projection, info.name, info.shape, info.dtype, len(info.ranges))
        for projection, infos in tensors.items()
        for info in infos
    ]


class LayerPool:
    """One layer's resident experts: which expert sits in which slot."""

    def __init__(
        self,
        pools: ExpertPools,
        tensors: Mapping[str, list[SafetensorsMoEInfo]],
        num_experts: int,
        slots: int,
    ) -> None:
        self.pools = pools
        self.num_experts = num_experts
        self.buffer = _Buffer(tensors, slots)
        self.next: LayerPool | None = None
        self.slot_of = np.full(num_experts, -1, np.int64)
        self.expert_in = np.full(slots, -1, np.int64)
        # Share of recent tokens routed to each expert.
        self.usage = np.zeros(num_experts)
        # Address of each expert's tensors in the mapped checkpoint.
        self._sources = np.array(
            [
                [
                    pools.address(piece.path, piece.offset, piece.nbytes)
                    for piece in info.ranges
                ]
                for infos in tensors.values()
                for info in infos
            ],
            np.int64,
        ).T
        # Slots of ``begin_later`` calls, by their shape.
        self._later: dict[tuple[int, ...], tuple[mx.array, np.ndarray]] = {}

    def prepare(self, indices: mx.array) -> tuple[_Buffer, np.ndarray]:
        """Load what ``indices`` route to; the buffer to run on and the
        routing in its slots."""
        routes = self.pools.sync(indices)
        touched = self._count(routes)
        if touched.size > self.buffer.slots:
            return self.pools.whole_layer(self, touched), routes.astype(np.uint32)
        return self.buffer, self._slots(routes, touched)

    def fits(self, indices: mx.array) -> bool:
        """Whether any routing of this shape has room in the slots."""
        return indices.size <= self.buffer.slots

    def later(self, indices: mx.array) -> mx.array:
        """Slots for ``indices``, which must fit, filled in by the next
        ``ExpertPools.settle``.

        The array is reused by the next call of that shape. By then nothing
        reads it: that call's kernels are finished when the pool is written.
        """
        if indices.shape not in self._later:
            array = mx.zeros(indices.shape, mx.uint32)
            mx.eval(array)
            self._later[indices.shape] = (array, np.array(array, copy=False))
        array, host = self._later[indices.shape]
        self.pools.later(self, indices, host)
        return array

    def admit(self, routes: np.ndarray) -> np.ndarray:
        """Load what ``routes`` need, which must fit; the routing in slots."""
        return self._slots(routes, self._count(routes))

    def _count(self, routes: np.ndarray) -> np.ndarray:
        counts = np.bincount(routes.reshape(-1), minlength=self.num_experts)
        touched = np.flatnonzero(counts)
        self.usage *= _USAGE_DECAY
        self.usage += counts * (routes.shape[-1] / routes.size)
        missed = int(np.count_nonzero(self.slot_of[touched] < 0))
        self.pools.hits += touched.size - missed
        self.pools.misses += missed
        return touched

    def _slots(self, routes: np.ndarray, touched: np.ndarray) -> np.ndarray:
        missing = touched[self.slot_of[touched] < 0]
        if missing.size:
            self.pools.drop_ahead(self)
            self._load(touched, missing)
        return self.slot_of[routes].astype(np.uint32)

    def _load(self, touched: np.ndarray, missing: np.ndarray) -> None:
        # Empty slots first (-1 usage), then the least used experts. Slots this
        # call needs are out of the question.
        score = np.where(self.expert_in < 0, -1.0, self.usage[self.expert_in])
        needed = self.slot_of[touched]
        score[needed[needed >= 0]] = np.inf
        slots = np.argpartition(score, missing.size - 1)[: missing.size]
        evicted = self.expert_in[slots]
        self.slot_of[evicted[evicted >= 0]] = -1
        self.expert_in[slots] = -1
        copier = self.pools.copier
        rows = self._rows(self._sources[missing], self.buffer, slots)
        copier.finish(copier.start(rows))
        # Only now: after a failed copy the slots are empty, not wrong.
        self.slot_of[missing] = slots
        self.expert_in[slots] = missing

    def fill(self, buffer: _Buffer, experts: np.ndarray) -> Any:
        """Start putting ``experts`` into ``buffer``, each at its own index."""
        slots = self.slot_of[experts]
        sources = np.where(
            slots[:, None] >= 0, self.buffer.addresses(slots), self._sources[experts]
        )
        return self.pools.copier.start(self._rows(sources, buffer, experts))

    @staticmethod
    def _rows(sources: np.ndarray, buffer: _Buffer, slots: np.ndarray) -> np.ndarray:
        targets = buffer.addresses(slots)
        sizes = np.broadcast_to(buffer.sizes, targets.shape)
        # All experts of one tensor, then the next tensor: the copier joins
        # rows that continue each other.
        return np.stack([sources.T, targets.T, sizes.T], axis=-1).reshape(-1, 3)


class PooledSwitchGLU(OffloadedSwitchLayer, SwitchGLU):
    """mlx-vlm's ``SwitchGLU`` running on its layer's pool."""

    def begin(self, indices: mx.array) -> mx.array:
        """Bring the routed experts in and bind the arrays that hold them.

        Returns ``indices`` as slots of those arrays. ``end`` must follow with
        the output of whatever read them.
        """
        pool: LayerPool = self._pool
        buffer, slots = pool.prepare(indices)
        self._bind(buffer)
        return mx.array(slots)

    def begin_later(self, indices: mx.array) -> mx.array:
        """``begin`` without waiting for ``indices``, where that is possible.

        The slots returned are filled in when the next layer begins, so nothing
        may evaluate what this layer computes before that. Only for callers
        that run all layers in order; the last one does wait.
        """
        pool: LayerPool = self._pool
        if pool.next is None or not pool.fits(indices):
            return self.begin(indices)
        self._bind(pool.buffer)
        return pool.later(indices)

    def _bind(self, buffer: _Buffer) -> None:
        if buffer is not self._bound:
            buffer.bind(self)
            object.__setattr__(self, "_bound", buffer)

    def end(self, output: mx.array) -> mx.array:
        self._pool.pools.hold(output)
        return output

    def __call__(
        self, x: mx.array, indices: mx.array, *args: Any, **kwargs: Any
    ) -> Any:
        if self._inside:
            # mlx-vlm folds short blocks and calls the layer again, with the
            # slots it was given.
            return SwitchGLU.__call__(self, x, indices, *args, **kwargs)
        slots = self.begin(indices)
        object.__setattr__(self, "_inside", True)
        try:
            return self.end(SwitchGLU.__call__(self, x, slots, *args, **kwargs))
        finally:
            object.__setattr__(self, "_inside", False)


def pool_experts(model: nn.Module, model_dir: Path, cache_bytes: int) -> ExpertPools:
    """Move the experts of ``model``'s mlx-vlm ``SwitchGLU`` layers to pools of
    ``cache_bytes`` in total, read from the safetensors files in ``model_dir``.

    The model must be loaded lazily: its expert arrays are dropped unread.
    """
    layers = [
        (path, module)
        for path, module in model.named_modules()
        if type(module) is SwitchGLU
    ]
    if not layers:
        raise ValueError("MoE expert offloading found no SwitchGLU layers.")
    layers.sort(key=lambda item: [int(p) for p in item[0].split(".") if p.isdigit()])
    index = index_checkpoint(model_dir)
    tensors = [
        {
            name: expert_arrays(index, f"{path}.{name}", layer[name])
            for name in _PROJECTIONS
        }
        for path, layer in layers
    ]
    if any(_layout(t) != _layout(tensors[0]) for t in tensors):
        raise NotImplementedError(
            "MoE expert offloading needs the same expert shapes and "
            "quantization in every layer."
        )
    layer_bytes = max(
        sum(info.ranges[0].nbytes * len(info.ranges) for p in t.values() for info in p)
        for t in tensors
    )
    num_experts = layers[0][1].num_experts
    slots = min(num_experts, cache_bytes * num_experts // (layer_bytes * len(layers)))
    if slots < 1:
        raise ValueError(
            "moe_expert_offload.cache_gb is too small: one expert per layer takes "
            f"{layer_bytes * len(layers) / num_experts / 2**30:.2f} GiB."
        )

    pools = ExpertPools()
    previous: LayerPool | None = None
    for (_, layer), layer_tensors in zip(layers, tensors, strict=True):
        pool = LayerPool(pools, layer_tensors, num_experts, slots)
        pool.buffer.bind(layer)
        layer.__class__ = PooledSwitchGLU
        object.__setattr__(layer, "_pool", pool)
        object.__setattr__(layer, "_bound", pool.buffer)
        object.__setattr__(layer, "_inside", False)
        if previous is not None:
            previous.next = pool
        previous = pool
    if slots < num_experts:
        pools.share([_Buffer(tensors[0], num_experts) for _ in range(2)])
    logger.info(
        "MoE expert offloading: %d layers keep %d of %d experts each (%.2f GiB), "
        "with %.2f GiB of buffers for calls that need more; the rest is read "
        "from %s.",
        len(layers),
        slots,
        num_experts,
        slots * layer_bytes * len(layers) / num_experts / 2**30,
        0.0 if slots == num_experts else 2 * layer_bytes / 2**30,
        model_dir,
    )
    return pools

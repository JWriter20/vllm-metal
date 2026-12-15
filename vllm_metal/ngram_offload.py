# SPDX-License-Identifier: Apache-2.0
"""Leave Qwen4's quantized n-gram (PLE) tables in the checkpoint files.

The tables are about a third of a Qwen4 checkpoint and each token reads a few
short rows. Rows are read through the OS page cache, so free memory still holds
the popular ones. mlx-vlm does the same for floating-point tables only.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from vllm.logger import init_logger

from vllm_metal.safetensors_offload import DTYPES, index_checkpoint

logger = init_logger(__name__)

# Each page not in memory blocks one thread for one SSD read.
READ_THREADS = 16
_ROWS_PER_TASK = 256
_ARRAYS = ("weight", "scales", "biases")


class MappedNGramTable(nn.Module):
    """mlx-vlm's ``ShardedEmbedding`` of quantized shards, read from disk."""

    def __init__(
        self, table: nn.Module, files: list[dict[str, np.memmap]], dtypes: list[str]
    ) -> None:
        super().__init__()
        first = table.shards[0]
        self.dims = int(table.dims)
        self.shard_offsets = tuple(table.shard_offsets)
        self.group_size, self.bits, self.mode = (
            first.group_size,
            first.bits,
            first.mode,
        )
        object.__setattr__(self, "_files", files)
        object.__setattr__(self, "_dtypes", [DTYPES[name][1] for name in dtypes])
        object.__setattr__(self, "_starts", np.array(table.shard_offsets, np.int64))
        object.__setattr__(
            self, "_threads", ThreadPoolExecutor(READ_THREADS, "ngram-read")
        )

    def read_rows(self, rows: np.ndarray) -> mx.array:
        """Embeddings ``(len(rows), dims)`` of flat table ``rows``."""
        if rows.size and (rows.min() < 0 or rows.max() >= self._starts[-1]):
            raise IndexError("n-gram row outside the table")
        unique, inverse = np.unique(rows, return_inverse=True)
        out = [
            np.empty((unique.size, self._files[0][name].shape[1]), dtype)
            for name, dtype in ((name, self._files[0][name].dtype) for name in _ARRAYS)
        ]
        shard_of = np.searchsorted(self._starts, unique, side="right") - 1

        def read(start: int) -> None:
            part = slice(start, start + _ROWS_PER_TASK)
            for shard in np.unique(shard_of[part]).tolist():
                at = start + np.flatnonzero(shard_of[part] == shard)
                local = unique[at] - self._starts[shard]
                for target, name in zip(out, _ARRAYS, strict=True):
                    target[at] = self._files[shard][name][local]

        starts = range(0, unique.size, _ROWS_PER_TASK)
        if len(starts) <= 1 and unique.size <= 16:
            for start in starts:
                read(start)
        else:
            # Waits for all and raises the first failure.
            list(self._threads.map(read, starts))
        weight, scales, biases = (
            array if array.dtype == dtype else array.view(dtype)
            for array, dtype in zip(map(mx.array, out), self._dtypes, strict=True)
        )
        values = mx.dequantize(
            weight,
            scales=scales,
            biases=biases,
            group_size=self.group_size,
            bits=self.bits,
            mode=self.mode,
        )
        return values[mx.array(inverse.reshape(-1).astype(np.int32))]

    def __call__(self, indices: mx.array) -> mx.array:
        rows = np.array(indices, dtype=np.int64)
        return self.read_rows(rows.reshape(-1)).reshape(*rows.shape, self.dims)


def map_ngram_tables(model: nn.Module, model_dir: Path) -> int:
    """Replace each quantized n-gram table of ``model``; the bytes left on disk.

    The model must be loaded lazily: the table's arrays are dropped unread.
    """
    tables = [
        (path, module)
        for path, module in model.named_modules()
        if hasattr(module, "ngram_embedding")
    ]
    index = index_checkpoint(model_dir) if tables else {}
    total = 0
    for path, owner in tables:
        table = owner.ngram_embedding
        shards = list(getattr(table, "shards", ()))
        if not shards or not all(
            type(s) is nn.QuantizedEmbedding
            and "biases" in s
            and (s.group_size, s.bits, s.mode)
            == (shards[0].group_size, shards[0].bits, shards[0].mode)
            for s in shards
        ):
            continue
        prefix = f"{path}.ngram_embedding.shards"
        places = [
            [index.get(f"{prefix}.{number}.{name}") for name in _ARRAYS]
            for number in range(len(shards))
        ]
        if any(
            place is None or place.shape != shard[name].shape
            for row, shard in zip(places, shards, strict=True)
            for name, place in zip(_ARRAYS, row, strict=True)
        ):
            logger.warning(
                "%s: the checkpoint stores this n-gram table differently from "
                "the model; it stays in memory.",
                path,
            )
            continue
        files = [
            {
                name: np.memmap(
                    place.path,
                    DTYPES[place.dtype][0],
                    "r",
                    offset=place.offset,
                    shape=place.shape,
                )
                for name, place in zip(_ARRAYS, row, strict=True)
            }
            for row in places
        ]
        owner.ngram_embedding = MappedNGramTable(
            table, files, [place.dtype for place in places[0]]
        )
        total += sum(array.nbytes for shard in files for array in shard.values())
    return total

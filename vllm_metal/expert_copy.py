# SPDX-License-Identifier: Apache-2.0
"""Copy many pieces of memory at once, on several cores.

``vllm_metal.expert_pool`` waits for such copies up to 40 times per decoded
token. The work is in ``metal/expert_copy.c``; ``python -m
vllm_metal.expert_copy`` compiles it into the package, where the wheel takes it
from. It needs neither MLX nor Metal, so the Command Line Tools are enough.
"""

from __future__ import annotations

import ctypes
import os
import subprocess
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
from vllm.logger import init_logger

logger = init_logger(__name__)

SOURCE = Path(__file__).resolve().parent / "metal" / "expert_copy.c"
LIBRARY = SOURCE.with_name("_expert_copy.dylib")
MIN_MACOS_VERSION = "15.0"
# Threads that help the caller copy. From the page cache 7 are as fast; from
# the SSD more requests at once are faster.
COPY_THREADS = 15


def build(library: Path = LIBRARY) -> Path:
    partial = library.with_suffix(".partial")
    subprocess.run(
        [
            *("xcrun", "clang", "-O2", "-Wall", "-Wextra", "-Werror"),
            *("-arch", "arm64", f"-mmacosx-version-min={MIN_MACOS_VERSION}"),
            *("-dynamiclib", str(SOURCE), "-o", str(partial)),
        ],
        check=True,
    )
    partial.replace(library)
    return library


class Copier:
    """Copies rows of ``(source, target, size)``, two addresses and a byte
    count, on several threads.

    Sources may lie in files that ``map`` mapped. What of them is not in memory
    is read from the file, which is faster than through the mapping.
    """

    def __init__(self, library: Path = LIBRARY) -> None:
        self._files: dict[Path, tuple[np.memmap, int]] = {}
        # Start, end and descriptor of each mapped file.
        self._mappings = np.empty((0, 3), np.int64)
        self._library = None
        self._threads: ThreadPoolExecutor | None = None
        if library.exists():
            self._library = ctypes.CDLL(str(library))
            self._library.expert_copy_start.restype = ctypes.c_void_p
            self._library.expert_copy_start.argtypes = [
                ctypes.c_void_p,
                ctypes.c_int64,
                ctypes.c_int64,
                ctypes.c_void_p,
                ctypes.c_int64,
            ]
            self._library.expert_copy_finish.restype = None
            self._library.expert_copy_finish.argtypes = [ctypes.c_void_p]
        else:
            logger.warning(
                "%s is missing, so experts are copied by Python threads, which "
                "is slower. Build it with `python -m vllm_metal.expert_copy`.",
                library,
            )
            self._threads = ThreadPoolExecutor(COPY_THREADS, "expert-copy")

    def map(self, path: Path) -> np.memmap:
        """The bytes of ``path``, until ``close``. Not while a copy runs."""
        if path not in self._files:
            mapped = np.memmap(path, np.uint8, "r")
            start = mapped.ctypes.data
            file = os.open(path, os.O_RDONLY)
            self._files[path] = (mapped, file)
            self._mappings = np.append(
                self._mappings, [[start, start + mapped.size, file]], axis=0
            )
        return self._files[path][0]

    def start(self, rows: np.ndarray) -> Any:
        """Start copying. ``finish`` must get the result; until then the
        memory on both sides has to stay."""
        if self._library is None:
            return [
                self._threads.submit(ctypes.memmove, target, source, size)
                for source, target, size in rows.tolist()
            ]
        rows = np.ascontiguousarray(rows, np.int64)
        handle = self._library.expert_copy_start(
            rows.ctypes.data,
            len(rows),
            COPY_THREADS,
            self._mappings.ctypes.data,
            len(self._mappings),
        )
        if handle is None:
            raise MemoryError("No memory to copy experts.")
        return handle

    def finish(self, handle: Any) -> None:
        if self._library is None:
            futures: list[Future[Any]] = handle
            for future in futures:
                future.result()
        else:
            self._library.expert_copy_finish(handle)

    def close(self) -> None:
        """Unmap all files. Every copy must be finished."""
        for _, file in self._files.values():
            os.close(file)
        self._files.clear()
        self._mappings = self._mappings[:0]
        if self._threads is not None:
            self._threads.shutdown()


if __name__ == "__main__":
    print(build())

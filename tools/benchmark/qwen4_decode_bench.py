# SPDX-License-Identifier: Apache-2.0
"""Qwen4 decode and prefill step cost on the paged runtime, without the engine.

Loads a Qwen4 checkpoint through mlx-vlm, patches it with the hybrid paged
runtime the server uses, and drives prefill and greedy decode steps directly.
Reports per-step time (Python graph build and total), kernel launches per
step, and, with ``--fast both``, the difference between the fast decode path
(``VLLM_METAL_QWEN4_FAST_DECODE``) and the reference path on the same tokens.

Run from the repository root:

    python tools/benchmark/qwen4_decode_bench.py <model> --rows 1 4 16
"""

from __future__ import annotations

import argparse
import collections
import re
import tempfile
import time
from dataclasses import asdict
from itertools import accumulate

import mlx.core as mx
import numpy as np
import torch

from tests.stub_runner import initialize_hybrid_runtime
from vllm_metal.attention.context import (
    OffsetCache,
    PagedAttentionContext,
    PagedKVGroupContext,
    clear_context,
    set_context,
)
from vllm_metal.attention.impls import qwen4_fast
from vllm_metal.attention.runtime.factory import build_hybrid_runtime_plan
from vllm_metal.attention.runtime.hybrid import HybridPagedAttentionRuntime

# Graph nodes that read or reshape a buffer without launching a kernel.
_FREE_NODES = frozenset(
    {
        "Reshape",
        "Broadcast",
        "ExpandDims",
        "Squeeze",
        "Slice",
        "Flatten",
        "Transpose",
        "StopGradient",
        "Unflatten",
    }
)


def count_nodes(arrays: list[mx.array]) -> collections.Counter:
    counts: collections.Counter = collections.Counter()
    with tempfile.NamedTemporaryFile("r", suffix=".dot") as dot:
        mx.export_to_dot(dot.name, *arrays)
        for line in dot:
            match = re.search(r'label ="([A-Za-z0-9_ ]+)"', line)
            if match and "->" not in line:
                counts[match.group(1)] += 1
    return counts


# The production adapters' targets: every projection of layers 24-39,
# attention, GDN and the shared expert.
_ADAPTER_TARGETS = re.compile(r"layers\.(2[4-9]|3[0-9])\..*proj")


def add_random_adapter(model, rank: int):
    """Wrap the production adapters' target linears with one random adapter.

    Every token of every step uses it, as on an adapter-only server.
    """
    import mlx.nn as nn

    from vllm_metal.v1.lora import MLXQuantizedLinearWithLoRA
    from vllm_metal.v1.lora.punica_wrapper import PunicaWrapperMLX

    punica = PunicaWrapperMLX(max_num_batched_tokens=8192, max_batches=256, max_loras=4)
    mx.random.seed(7)
    wrapped = 0
    for path, module in list(model.named_modules()):
        for name, child in list(module.children().items()):
            if not isinstance(child, nn.QuantizedLinear):
                continue
            if not _ADAPTER_TARGETS.search(f"{path}.{name}"):
                continue
            lora = MLXQuantizedLinearWithLoRA(child, 4, rank, mx.bfloat16)
            lora.set_mapping(punica)
            lora.set_lora(
                0,
                0.02 * mx.random.normal((rank, lora.input_size)),
                0.02 * mx.random.normal((lora.output_size, rank)),
            )
            module[name] = lora
            wrapped += 1
    print(f"random rank-{rank} adapter on {wrapped} linears")
    return punica


class Harness:
    def __init__(
        self,
        model_path: str,
        *,
        num_blocks: int,
        block_size: int,
        lora_rank: int = 0,
    ) -> None:
        from mlx_vlm import load

        model, _ = load(model_path)
        self.lm = model.language_model
        self.punica = None
        if lora_rank:
            self.punica = add_random_adapter(self.lm.model, lora_rank)
        args = self.lm.args
        self.num_layers = len(self.lm.model.layers)
        self.block_size = block_size
        plan = build_hybrid_runtime_plan(
            asdict(args), self.num_layers, (torch.bfloat16, torch.float32)
        )
        self.runtime = HybridPagedAttentionRuntime(
            hybrid_plan=plan, dtype=mx.bfloat16, prefix_caching=False
        )
        initialize_hybrid_runtime(
            self.runtime,
            num_blocks,
            block_size=block_size,
            num_kv_heads=args.num_key_value_heads,
            head_dim=args.head_dim,
            index_key_dim=args.indexer_head_dim,
        )
        self.runtime.patch_model(self.lm.model)
        qwen4_fast.install(self.lm.model)
        self.num_kv_groups = len(self.runtime.kv_scheduler_group_indices())
        self.num_state_groups = len(self.runtime.state_scheduler_group_indices())
        self._next_block = 0
        self._serial = 0

    def _take(self, n: int) -> list[int]:
        start = self._next_block
        self._next_block += n
        return list(range(start, start + n))

    def new_requests(self, rows: int, max_tokens: int) -> list[dict]:
        pages = -(-max_tokens // self.block_size)
        # State rows first: the state caches bound their slot ids. One state
        # block per page, as the aligned state manager expects.
        states = [
            [self._take(pages) for _ in range(self.num_state_groups)]
            for _ in range(rows)
        ]
        requests = []
        for state in states:
            self._serial += 1
            requests.append(
                {
                    "id": f"r{self._serial}",
                    "kv": [self._take(pages) for _ in range(self.num_kv_groups)],
                    "state": state,
                    "offset": 0,
                }
            )
        return requests

    def release(self, requests: list[dict]) -> None:
        """Release the requests; only valid when no other request is live."""
        self.runtime.release_requests({req["id"] for req in requests})
        self._next_block = 0

    def step(
        self,
        requests: list[dict],
        tokens: list[list[int]],
        *,
        decode: bool,
        want_nodes: bool = False,
    ) -> dict:
        """Run one step; ``tokens`` holds each request's new token ids."""
        counts = [len(t) for t in tokens]
        bs = self.block_size
        positions = [
            (req, pos)
            for req, n in zip(requests, counts, strict=True)
            for pos in range(req["offset"], req["offset"] + n)
        ]
        groups = tuple(
            PagedKVGroupContext(
                slot_mapping=[
                    req["kv"][g][pos // bs] * bs + pos % bs for req, pos in positions
                ],
                block_tables=[req["kv"][g] for req in requests],
                block_size=bs,
            )
            for g in range(self.num_kv_groups)
        )
        num_decode = len(requests) if decode else 0
        ctx = PagedAttentionContext(
            slot_mapping=groups[0].slot_mapping,
            block_tables=groups[0].block_tables,
            kv_groups=groups,
            context_lens=[
                req["offset"] + n for req, n in zip(requests, counts, strict=True)
            ],
            offsets=[req["offset"] for req in requests],
            cu_seqlens=list(accumulate(counts, initial=0)),
            num_decode_requests=num_decode,
            num_decode_tokens=num_decode,
            max_decode_context_len=max(
                (req["offset"] + 1 for req in requests[:num_decode]), default=0
            ),
        )
        self.runtime.populate_step_context(
            req_ids=[req["id"] for req in requests],
            ctx=ctx,
            state_block_ids=[req["state"] for req in requests],
            step_positions=[
                (req["offset"], n) for req, n in zip(requests, counts, strict=True)
            ],
        )
        if self.punica is not None:
            from vllm_metal.v1.lora import LoRAMapping

            mapping = [1] * sum(counts)
            self.punica.update_metadata(
                LoRAMapping(index_mapping=mapping, prompt_mapping=mapping),
                lora_index_to_id=[1, None, None, None],
            )
        set_context(ctx)
        try:
            t0 = time.perf_counter()
            input_ids = mx.array([[t for row in tokens for t in row]])
            if decode and self.runtime.decode_rows_as_batch:
                input_ids = input_ids.reshape(-1, 1)
            hidden = self.lm.model(
                input_ids,
                cache=[OffsetCache(max(ctx.offsets)) for _ in range(self.num_layers)],
            )
            if decode:
                logits = self.lm.lm_head(hidden).reshape(len(requests), -1)
            else:
                ends = mx.array([end - 1 for end in ctx.cu_seqlens[1:]])
                logits = self.lm.lm_head(hidden[0, ends])
            next_tokens = mx.argmax(logits, axis=-1)
            outputs = [next_tokens, logits]
            self.runtime.extend_forward_eval_outputs(outputs)
            t1 = time.perf_counter()
            nodes = count_nodes(outputs) if want_nodes else None
            t1b = time.perf_counter()
            mx.eval(*outputs)
            t2 = time.perf_counter()
        finally:
            clear_context()
        self.runtime.materialize_pending_state()
        for req, n in zip(requests, counts, strict=True):
            req["offset"] += n
        return {
            "tokens": next_tokens.tolist(),
            "logits": logits,
            "build": t1 - t0,
            "total": (t2 - t0) - (t1b - t1),
            "nodes": nodes,
        }


def run_decode(
    harness: Harness,
    prompt: list[int],
    rows: int,
    steps: int,
    *,
    fast: bool,
    forced: list[list[int]] | None = None,
    chunk: int = 2048,
) -> dict:
    qwen4_fast.set_enabled(fast)
    requests = harness.new_requests(rows, len(prompt) + steps + 2)
    out = None
    for start in range(0, len(prompt), chunk):
        out = harness.step(
            requests, [prompt[start : start + chunk]] * rows, decode=False
        )
    tokens = out["tokens"]
    fed, logits, totals, builds = [], [], [], []
    for i in range(steps):
        if forced is not None:
            tokens = forced[i]
        fed.append(tokens)
        out = harness.step(requests, [[t] for t in tokens], decode=True)
        logits.append(out["logits"])
        totals.append(out["total"])
        builds.append(out["build"])
        tokens = out["tokens"]
    nodes = harness.step(requests, [[t] for t in tokens], decode=True, want_nodes=True)[
        "nodes"
    ]
    harness.release(requests)
    warm = sorted(totals[min(20, steps // 2) :])
    return {
        "fed": fed,
        "logits": logits,
        "min": warm[0],
        "median": warm[len(warm) // 2],
        "build": min(builds[min(20, steps // 2) :]),
        "nodes": sum(nodes.values()),
        "launches": sum(v for k, v in nodes.items() if k not in _FREE_NODES),
        "node_counts": nodes,
    }


def run_prefill(harness: Harness, tokens: list[int], chunk: int, *, fast: bool) -> dict:
    qwen4_fast.set_enabled(fast)
    best = None
    for _ in range(3):
        requests = harness.new_requests(1, len(tokens) + 1)
        t0 = time.perf_counter()
        for start in range(0, len(tokens), chunk):
            harness.step(requests, [tokens[start : start + chunk]], decode=False)
        elapsed = time.perf_counter() - t0
        harness.release(requests)
        best = elapsed if best is None else min(best, elapsed)
    return {"seconds": best, "tok_s": len(tokens) / best}


def compare(name: str, ref: list[mx.array], other: list[mx.array]) -> None:
    diffs, same_top, exact = [], 0, 0
    for a, b in zip(ref, other, strict=True):
        a32, b32 = a.astype(mx.float32), b.astype(mx.float32)
        diffs.append(float(mx.max(mx.abs(a32 - b32)).item()))
        same_top += int(mx.all(mx.argmax(a, -1) == mx.argmax(b, -1)).item())
        exact += int(mx.array_equal(a, b).item())
    diffs.sort()
    print(
        f"{name}: bit-identical logits on {exact} of {len(diffs)} steps, same top "
        f"token in every row on {same_top}, max logit difference median "
        f"{diffs[len(diffs) // 2]:.3f} max {diffs[-1]:.3f}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("model")
    parser.add_argument("--rows", type=int, nargs="+", default=[1, 4, 16])
    parser.add_argument("--steps", type=int, default=120)
    parser.add_argument("--prompt-tokens", type=int, default=64)
    parser.add_argument("--prefill", type=int, nargs="*", default=[])
    parser.add_argument("--fast", choices=("0", "1", "both"), default="both")
    parser.add_argument("--num-blocks", type=int, default=512)
    parser.add_argument("--block-size", type=int, default=848)
    parser.add_argument("--memory-limit-gb", type=int, default=120)
    parser.add_argument("--show-nodes", action="store_true")
    parser.add_argument("--moe-fused-max-rows", type=int, default=None)
    parser.add_argument(
        "--lora-rank",
        type=int,
        default=0,
        help="wrap the production adapter targets with a random adapter",
    )
    parser.add_argument(
        "--profile", action="store_true", help="cProfile the decode steps' Python"
    )
    args = parser.parse_args()

    mx.set_memory_limit(args.memory_limit_gb << 30)
    if args.moe_fused_max_rows is not None:
        qwen4_fast._MOE_FUSED_MAX_ROWS = args.moe_fused_max_rows
    harness = Harness(
        args.model,
        num_blocks=args.num_blocks,
        block_size=args.block_size,
        lora_rank=args.lora_rank,
    )
    rng = np.random.default_rng(0)
    vocab = harness.lm.args.vocab_size
    prompt = rng.integers(1000, min(vocab, 100000), size=args.prompt_tokens).tolist()
    modes = {"0": [False], "1": [True], "both": [False, True]}[args.fast]

    for rows in args.rows:
        results = {}
        for fast in modes:
            if args.profile:
                import cProfile
                import pstats

                profile = cProfile.Profile()
                profile.enable()
            results[fast] = run_decode(harness, prompt, rows, args.steps, fast=fast)
            if args.profile:
                profile.disable()
                pstats.Stats(profile).sort_stats("tottime").print_stats(28)
            r = results[fast]
            print(
                f"rows={rows} fast={int(fast)}: step min {r['min'] * 1e3:.2f} ms "
                f"(median {r['median'] * 1e3:.2f}) = {rows / r['min']:.0f} tok/s; "
                f"Python build {r['build'] * 1e3:.2f} ms; {r['nodes']} nodes, "
                f"{r['launches']} launches",
                flush=True,
            )
            if args.show_nodes:
                print("   ", r["node_counts"].most_common(30))
        if len(modes) == 2:
            forced = run_decode(
                harness,
                prompt,
                rows,
                args.steps,
                fast=True,
                forced=results[False]["fed"],
            )
            compare(
                f"rows={rows} fast against reference, same input tokens",
                results[False]["logits"],
                forced["logits"],
            )
            again = run_decode(
                harness,
                prompt,
                rows,
                args.steps,
                fast=False,
                forced=results[False]["fed"],
            )
            compare(
                f"rows={rows} reference run twice, same input tokens",
                results[False]["logits"],
                again["logits"],
            )

    for length in args.prefill:
        tokens = rng.integers(1000, min(vocab, 100000), size=length).tolist()
        for fast in modes:
            r = run_prefill(harness, tokens, 2048, fast=fast)
            print(
                f"prefill {length} tokens fast={int(fast)}: "
                f"{r['seconds'] * 1e3:.0f} ms = {r['tok_s']:.0f} tok/s",
                flush=True,
            )


if __name__ == "__main__":
    main()

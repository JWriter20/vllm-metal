# SPDX-License-Identifier: Apache-2.0
"""Shared prefixes that end inside a hybrid cache block, on vLLM's scheduler.

Qwen4's layout: one attention and one recurrent-state group with the same
864-token block, matched every 16 tokens. No model runs; the scheduler decides
what a request reuses and where its prefill chunks end.
"""

import json

import pytest
import torch
from vllm.config import CacheConfig, ModelConfig, SchedulerConfig, VllmConfig
from vllm.lora.request import LoRARequest
from vllm.sampling_params import SamplingParams
from vllm.utils.hashing import sha256
from vllm.v1.core.kv_cache_manager import KVCacheManager
from vllm.v1.core.kv_cache_utils import get_request_block_hasher, init_none_hash
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.core.single_type_kv_cache_manager import (
    FullAttentionManager,
    MambaManager,
)
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    KVCacheConfig,
    KVCacheGroup,
    MambaSpec,
)
from vllm.v1.outputs import ModelRunnerOutput
from vllm.v1.request import Request
from vllm.v1.structured_output import StructuredOutputManager

from vllm_metal.patches import interior_prefix_keys

BLOCK = 864
UNIT = 16
NUM_BLOCKS = 200
MIN_TOKENS = 128  # the default of VLLM_METAL_PREFIX_INTERIOR_MIN_TOKENS
ATTENTION, STATE = 0, 1


class _Server:
    """vLLM's scheduler with a runner that returns one token per request."""

    def __init__(
        self, model_dir, *, checkpoint=True, num_blocks=NUM_BLOCKS, num_spec=0
    ):
        vllm_config = VllmConfig(
            model_config=ModelConfig(
                model=str(model_dir),
                dtype="float16",
                skip_tokenizer_init=True,
                max_model_len=8192,
            ),
            scheduler_config=SchedulerConfig(
                max_num_seqs=16,
                max_num_batched_tokens=8192,
                max_model_len=8192,
                enable_chunked_prefill=True,
                is_encoder_decoder=False,
                watermark=0.0,
                scheduler_reserve_full_isl=False,
            ),
            cache_config=CacheConfig(
                block_size=BLOCK,
                gpu_memory_utilization=0.9,
                enable_prefix_caching=True,
                prefix_match_unit=UNIT,
                enable_mamba_shared_prefix_checkpoint=checkpoint,
            ),
        )
        vllm_config.cache_config.num_gpu_blocks = num_blocks
        attention = FullAttentionManager.layer_config(
            AttentionSpec(
                block_size=BLOCK, num_kv_heads=1, head_size=1, dtype=torch.float32
            )
        )
        state = MambaManager.layer_config(
            MambaSpec(block_size=BLOCK, shapes=((1, 1),), dtypes=(torch.float32,)),
            enable_prefix_caching=True,
            num_speculative_blocks=num_spec,
        )
        self.scheduler = Scheduler(
            vllm_config=vllm_config,
            kv_cache_config=KVCacheConfig(
                num_blocks=num_blocks,
                kv_cache_tensors=[],
                kv_cache_groups=[
                    KVCacheGroup.from_layers({"attention": attention}),
                    KVCacheGroup.from_layers({"state": state}),
                ],
            ),
            block_size=BLOCK,
            hash_block_size=UNIT,
            structured_output_manager=StructuredOutputManager(vllm_config),
        )
        self.pool = self.scheduler.kv_cache_manager.block_pool
        self._hasher = get_request_block_hasher(UNIT, sha256)
        self._num_requests = 0

    def add(self, tokens, max_tokens=3, adapter=None):
        self._num_requests += 1
        request = Request(
            request_id=f"r{self._num_requests}",
            prompt_token_ids=list(tokens),
            sampling_params=SamplingParams(ignore_eos=True, max_tokens=max_tokens),
            pooling_params=None,
            block_hasher=self._hasher,
            lora_request=LoRARequest(adapter, 1, f"/{adapter}") if adapter else None,
        )
        self.scheduler.add_request(request)
        return request

    def step(self):
        """One engine step; returns each request's ``(start, end)`` tokens."""
        out = self.scheduler.schedule()
        requests = self.scheduler.requests
        spans = {
            rid: (
                requests[rid].num_computed_tokens - n,
                requests[rid].num_computed_tokens,
            )
            for rid, n in out.num_scheduled_tokens.items()
        }
        ids = list(spans)
        self.scheduler.update_from_output(
            out,
            ModelRunnerOutput(
                req_ids=ids,
                sampled_token_ids=[
                    [42] if spans[rid][1] == requests[rid].num_tokens else []
                    for rid in ids
                ],
                logprobs=None,
                prompt_logprobs_dict={},
                pooler_output=[None] * len(ids),
            ),
        )
        return spans

    def ask(self, tokens, max_tokens=3):
        """Run one request alone; ``(reused tokens, chunk ends)``."""
        request = self.add(tokens, max_tokens)
        spans = []
        while not request.is_finished():
            spans.append(self.step()[request.request_id])
        return spans[0][0], [end for _, end in spans if end <= len(tokens)]

    def cached(self, request, group):
        """Every token count at which ``group`` has a key for this request."""
        return [
            (i + 1) * UNIT
            for i, block_hash in enumerate(request.block_hashes)
            if self.pool.get_cached_block(block_hash, [group])
        ]


def _prompt(shared, total, seed):
    return [100 + i for i in range(shared)] + [
        100_000 * seed + i for i in range(total - shared)
    ]


@pytest.fixture
def server(tmp_path, monkeypatch):
    # Registering wraps KVCacheManager.__init__; undone after the test.
    monkeypatch.setattr(KVCacheManager, "__init__", KVCacheManager.__init__)
    interior_prefix_keys.register()
    init_none_hash(sha256)
    (tmp_path / "config.json").write_text(
        json.dumps(
            {
                "architectures": ["OPTForCausalLM"],
                "model_type": "opt",
                "vocab_size": 512,
                "hidden_size": 64,
                "num_hidden_layers": 2,
                "num_attention_heads": 2,
                "ffn_dim": 64,
                "max_position_embeddings": 8192,
                "word_embed_proj_dim": 64,
                "torch_dtype": "float16",
            }
        )
    )
    return lambda **kwargs: _Server(tmp_path, **kwargs)


@pytest.mark.parametrize("num_spec", [0, 3])
@pytest.mark.parametrize(
    ("shared", "totals"),
    [
        (2150, [2400, 2450, 2300, 2500]),  # every prompt ends in the third block
        (2150, [3000, 3100, 2900, 3300]),  # every prompt fills the third block
        (700, [800, 820, 790, 810]),  # the whole prompt fits in one block
    ],
)
def test_third_request_resumes_at_the_end_of_the_shared_prefix(
    server, shared, totals, num_spec
) -> None:
    srv = server(num_spec=num_spec)
    results = [srv.ask(_prompt(shared, n, i + 1)) for i, n in enumerate(totals)]
    boundary = shared // UNIT * UNIT

    assert results[0][0] == 0
    # The second request ends a chunk there, which saves the state.
    assert boundary in results[1][1]
    assert [reused for reused, _ in results[2:]] == [boundary] * 2


# (adapter, shared tokens, prompt tokens), every prompt with its own ending.
_MIXED_TRAFFIC = [
    (adapter, shared, shared + extra)
    for extra in (250, 300, 150, 900, 1000, 700)
    for adapter, shared in (
        (None, 2150),
        ("writer", 2150),  # the same opening as the base requests
        ("classification", 700),
        (None, 700),
    )
]


def _adapter_trace(srv, at_once):
    """Keys, reuse and prefill chunks of every adapter request."""
    traffic = [
        (adapter, _prompt(shared, total, seed))
        for seed, (adapter, shared, total) in enumerate(_MIXED_TRAFFIC, 1)
    ]
    trace = []
    for i in range(0, len(traffic), at_once):
        group = [
            (a, srv.add(t, adapter=a, max_tokens=40))
            for a, t in traffic[i : i + at_once]
        ]
        spans = {request.request_id: [] for _, request in group}
        while not all(request.is_finished() for _, request in group):
            for rid, span in srv.step().items():
                spans[rid].append(span)
        srv.step()  # registers what the last step wrote
        trace += [
            (spans[r.request_id], srv.cached(r, ATTENTION), srv.cached(r, STATE))
            for a, r in group
            if a
        ]
    return trace


@pytest.mark.parametrize("num_spec", [0, 3])
@pytest.mark.parametrize("at_once", [1, 4])
def test_lora_requests_are_cached_as_with_the_keys_off(
    server, monkeypatch, at_once, num_spec
) -> None:
    def trace():
        # Room for every block: the pool is the one thing the two share.
        return _adapter_trace(server(num_blocks=2000, num_spec=num_spec), at_once)

    base_only = trace()
    monkeypatch.setenv("VLLM_METAL_PREFIX_INTERIOR_REQUESTS", "all")
    everything = trace()
    monkeypatch.setenv("VLLM_METAL_PREFIX_INTERIOR_KEYS", "0")
    off = trace()

    assert len(off) == len(_MIXED_TRAFFIC) // 2
    assert any(spans[0][0] for spans, _, _ in off)  # they do reuse prefixes
    assert base_only == off
    assert everything != off  # so the comparison can tell them apart


def test_base_requests_resume_inside_a_block_among_lora_requests(server) -> None:
    srv = server()
    reused = {None: [], "writer": []}
    for seed, n in enumerate([2400, 2450, 2300, 2500], 1):
        for adapter in reused:
            request = srv.add(_prompt(2150, n, seed), adapter=adapter)
            reused[adapter].append(srv.step()[request.request_id][0])
            while not request.is_finished():
                srv.step()
    assert reused == {None: [0, 1728, 2144, 2144], "writer": [0, 1728, 1728, 1728]}


def test_opt_outs_keep_block_end_lookup(server, monkeypatch) -> None:
    totals = [2400, 2450, 2300, 2500]

    def reused(srv):
        return [srv.ask(_prompt(2150, n, i + 1))[0] for i, n in enumerate(totals)]

    assert reused(server(checkpoint=False)) == [0, 1728, 1728, 1728]
    monkeypatch.setenv("VLLM_METAL_PREFIX_INTERIOR_KEYS", "0")
    assert reused(server()) == [0, 1728, 1728, 1728]


@pytest.mark.parametrize(
    ("shared", "minimum", "found"),
    [
        (BLOCK + 112, None, False),
        (BLOCK + 128, None, True),
        (BLOCK + 112, "0", True),
        (48, None, False),
        (48, "32", True),
        (700, "704", False),
    ],
)
def test_minimum_length_of_a_prefix_inside_a_block(
    server, monkeypatch, shared, minimum, found
) -> None:
    if minimum is not None:
        monkeypatch.setenv("VLLM_METAL_PREFIX_INTERIOR_MIN_TOKENS", minimum)
    srv = server()
    results = [srv.ask(_prompt(shared, shared + 300 + i, i + 1)) for i in range(3)]
    boundary = shared // UNIT * UNIT

    # Without a match no request pays for an extra chunk.
    assert (boundary in results[1][1]) == found
    assert results[2][0] == (boundary if found else shared // BLOCK * BLOCK)


def test_reused_prompts_key_only_their_own_tokens(server) -> None:
    srv = server()
    for seed in (1, 2):
        srv.ask(_prompt(700, 840, seed))
    request = srv.add(_prompt(700, 840, 3), max_tokens=3)
    while not request.is_finished():
        srv.step()
    srv.step()
    (block,) = {
        srv.pool.get_cached_block(h, [ATTENTION])[0].block_id
        for h in request.block_hashes[700 // UNIT : 840 // UNIT]
        if srv.pool.get_cached_block(h, [ATTENTION])
    }
    assert len(srv.pool.cached_block_hashes_by_block[block]) <= 140 // UNIT
    # And the shared part stays reachable through the block that has it.
    assert srv.ask(_prompt(700, 840, 4))[0] == 700 // UNIT * UNIT


def test_block_is_not_reachable_inside_in_the_step_that_writes_it(server) -> None:
    """A hit inside a block copies it before the forward that fills it."""
    srv = server()
    request = srv.add(_prompt(2150, 2400, 1), max_tokens=8)
    srv.step()  # writes [0, 1728)
    assert srv.cached(request, ATTENTION) == [BLOCK, 2 * BLOCK]
    srv.step()  # the first two blocks are written now
    assert [n for n in srv.cached(request, ATTENTION) if n <= 2 * BLOCK] == [
        n for n in range(UNIT, 2 * BLOCK + 1, UNIT) if (n - 1) % BLOCK + 1 >= MIN_TOKENS
    ]


def test_tail_block_keeps_its_keys_when_decode_fills_it(server) -> None:
    srv = server()
    request = srv.add(_prompt(800, 850, 1), max_tokens=40)
    while not request.is_finished():
        srv.step()
    srv.step()  # registers what the last step wrote
    assert srv.cached(request, ATTENTION) == list(range(MIN_TOKENS, BLOCK + 1, UNIT))


def test_eviction_removes_every_key(server) -> None:
    srv = server(num_blocks=12)
    first = srv.add(_prompt(2150, 2400, 1))
    while not first.is_finished():
        srv.step()
    srv.step()
    assert len(srv.cached(first, ATTENTION)) > 2
    for seed in range(2, 8):  # unrelated prompts take every block
        srv.ask(_prompt(0, 2400, seed))
    assert srv.cached(first, ATTENTION) == []

    assert srv.scheduler.reset_prefix_cache()
    assert len(srv.pool.cached_block_hash_to_block) == 0
    assert srv.pool.cached_block_hashes_by_block == {}

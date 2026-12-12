# SPDX-License-Identifier: Apache-2.0
"""Qwen4's hybrid plan and its per-layer n-gram embedding (PLE) on paged state."""

from __future__ import annotations

import copy
from dataclasses import asdict
from itertools import accumulate, pairwise

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest
import torch
from mlx.utils import tree_map
from mlx_vlm.models.cache import ArraysCache
from mlx_vlm.models.qwen4_exp.language import Qwen4ExpPLELayer, ShardedEmbedding
from mlx_vlm.models.qwen4_exp.ple_storage import OffloadedNGramEmbedding
from mlx_vlm.models.qwen4_moe.config import TextConfig
from mlx_vlm.utils import get_model_and_args, update_module_configs
from vllm.v1.attention.backends.registry import MambaAttentionBackendEnum
from vllm.v1.kv_cache_interface import MambaSpec

from tests.stub_runner import DenseStateViews, initialize_hybrid_runtime
from vllm_metal.attention.caches.state_cache import PagedStateCache
from vllm_metal.attention.context import (
    OffsetCache,
    PagedAttentionContext,
    PagedKVGroupContext,
    clear_context,
    set_context,
)
from vllm_metal.attention.impls import qsa
from vllm_metal.attention.impls.linear import GDNPagedAttentionWrapper
from vllm_metal.attention.impls.ple import PLEPagedWrapper, _merge_resident_shards
from vllm_metal.attention.impls.sdpa_wrapper import SDPAPagedAttentionWrapper
from vllm_metal.attention.runtime.factory import build_hybrid_runtime_plan
from vllm_metal.attention.runtime.families.gdn import GDN_STATE_KIND
from vllm_metal.attention.runtime.families.qwen4 import (
    PLE_STATE_KIND,
    QWEN4_FAMILY,
    prepare_packed_decode,
)
from vllm_metal.attention.runtime.hybrid import HybridPagedAttentionRuntime

QWEN4_TINY_ARGS = {
    "model_type": "qwen4_moe_text",
    "full_attention_interval": 4,
    "linear_num_key_heads": 1,
    "linear_num_value_heads": 1,
    "linear_key_head_dim": 1,
    "linear_value_head_dim": 2,
    "linear_conv_kernel_dim": 2,
    "ple_layer_ids": [2],
    "ngram_size": 3,
    "ple_conv_kernel_size": 4,
    "hidden_size": 16,
    "hc_count": 4,
}
EOS = 7


# A shrunken qwen4_moe checkpoint: two GDN+QSA periods, PLE on layer 1.
TINY_QWEN4_MOE = {
    "architectures": ["Qwen4MoeForConditionalGeneration"],
    "model_type": "qwen4_moe",
    "tie_word_embeddings": False,
    "eos_token_id": EOS,
    "text_config": {
        "eos_token_id": EOS,
        "vocab_size": 512,
        "hidden_size": 64,
        "num_hidden_layers": 8,
        "layer_types": (["linear_attention"] * 3 + ["full_attention"]) * 2,
        "head_dim": 64,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "linear_num_key_heads": 2,
        "linear_num_value_heads": 4,
        "linear_key_head_dim": 32,
        "linear_value_head_dim": 32,
        "num_experts": 8,
        "num_experts_per_tok": 2,
        "moe_intermediate_size": 32,
        "shared_expert_intermediate_size": 32,
        "hc_lowrank": 16,
        "indexer_budget": 16,
        "indexer_head_dim": 32,
        "ple_layer_ids": [2],
        "ple_embed_dim": 64,
        "heads_per_ngram": 2,
        "ngram_vocab_size_base": 1000,
        "split_ngram_parts": 4,
        "max_position_embeddings": 4096,
        "rope_parameters": {
            "mrope_interleaved": True,
            "mrope_section": [2, 1, 1],
            "partial_rotary_factor": 0.25,
            "rope_theta": 10000000,
            "type": "default",
        },
    },
    "vision_config": {
        "depth": 1,
        "hidden_size": 32,
        "intermediate_size": 64,
        "num_heads": 2,
        "out_hidden_size": 64,
        "num_position_embeddings": 16,
    },
}


def _tiny_ple_layer() -> Qwen4ExpPLELayer:
    config = TextConfig(
        hidden_size=16,
        hc_count=4,
        ple_embed_dim=32,
        ple_conv_kernel_size=4,
        ngram_size=3,
        heads_per_ngram=2,
        ngram_vocab_size_base=101,
        split_ngram_parts=2,
        make_ngram_vocab_size_divisible_by=8,
        vocab_size=300,
        eos_token_id=EOS,
        ple_layer_ids=[2],
    )
    layer = Qwen4ExpPLELayer(config, 1, 0)
    mx.random.seed(0)
    _randomize(layer)
    return layer


def _randomize(module) -> None:
    def randomize(value):
        if isinstance(value, mx.array) and mx.issubdtype(value.dtype, mx.floating):
            return 0.05 * mx.random.normal(value.shape)
        return value

    module.update(tree_map(randomize, module.parameters()))
    mx.eval(module.parameters())


def _tiny_qwen4_model():
    model_class, _ = get_model_and_args(config=copy.deepcopy(TINY_QWEN4_MOE))
    model_config = update_module_configs(
        model_class.ModelConfig.from_dict(copy.deepcopy(TINY_QWEN4_MOE)),
        model_class,
        copy.deepcopy(TINY_QWEN4_MOE),
        ["text", "vision"],
    )
    return model_class.Model(model_config)


class TestQwen4Plan:
    @pytest.mark.parametrize("model_type", ["qwen4_moe_text", "qwen4_exp_text"])
    def test_gdn_covers_state_layers_and_ple_sits_on_layer_one(
        self, model_type: str
    ) -> None:
        args = {**QWEN4_TINY_ARGS, "model_type": model_type}
        expected_ple_spec = MambaSpec(
            shapes=((9, 64), (2,)),
            dtypes=(torch.bfloat16, torch.float32),
            block_size=16,
            page_size_padded=None,
            mamba_type=MambaAttentionBackendEnum.SHORT_CONV,
            tp_replicated=True,
        )

        plan = build_hybrid_runtime_plan(args, 8, (torch.bfloat16, torch.float32))
        gdn_state, ple_state = plan.state_kinds

        assert plan.family == QWEN4_FAMILY
        assert gdn_state.spec == GDN_STATE_KIND
        assert gdn_state.layer_indices == (0, 1, 2, 4, 5, 6)
        assert ple_state.spec == PLE_STATE_KIND
        assert ple_state.layer_indices == (1,)
        assert (
            ple_state.state_cache_spec(mamba_block_size=16, page_size_padded=None)
            == expected_ple_spec
        )

    def test_empty_ple_layer_ids_leave_only_gdn_state(self) -> None:
        plan = build_hybrid_runtime_plan(
            {**QWEN4_TINY_ARGS, "ple_layer_ids": []}, 8, (torch.bfloat16, torch.float32)
        )

        assert [kind.spec for kind in plan.state_kinds] == [GDN_STATE_KIND]

    def test_unknown_type_with_qwen4_fields_still_rejects(self) -> None:
        args = {**QWEN4_TINY_ARGS, "model_type": "qwen4_next_text"}

        with pytest.raises(NotImplementedError, match="no state family"):
            build_hybrid_runtime_plan(args, 8, (torch.bfloat16, torch.float32))

    def test_omitted_ple_key_rejects_with_the_key_name(self) -> None:
        args = {k: v for k, v in QWEN4_TINY_ARGS.items() if k != "ngram_size"}
        expected = "Qwen4 hybrid model args are missing required 'ngram_size'."

        with pytest.raises(ValueError) as excinfo:
            build_hybrid_runtime_plan(args, 8, (torch.bfloat16, torch.float32))
        assert str(excinfo.value) == expected


def _move_shards_to_disk(table, directory) -> None:
    """Stand in for a floating-point checkpoint, whose table stays on disk."""
    for index, shard in enumerate(table.shards):
        rows = np.array(shard.weight)
        path = directory / f"shard{index}.bin"
        rows.tofile(path)
        table.shards[index] = OffloadedNGramEmbedding(
            shard.weight,
            path,
            {"dtype": "F32", "data_offsets": [0, rows.nbytes], "shape": rows.shape},
            0,
        )


class TestPLEPagedWrapper:
    @pytest.mark.parametrize("table", ["in-memory", "on-disk", "on-disk-no-store"])
    def test_packed_steps_match_native_per_request_caches(
        self, tmp_path, table
    ) -> None:
        # Request 0 prefills five tokens, request 1 three (one is EOS); both then
        # decode one token, and request 1 prefills a second chunk while request 0
        # decodes, covering the per-request and the batched decode paths.
        # An in-memory table becomes one lazily gathered array; one on disk is
        # read with ids hashed on the host, from the request's last tokens
        # kept there or, without that store, from its state rows.
        steps = [
            [[3, 7, 11, 13, 17], [19, EOS, 23]],
            [[29], [31]],
            [[37], [41, 43]],
            [[EOS], [47]],
            [[53], [59]],
        ]
        layer = _tiny_ple_layer()
        if table != "in-memory":
            _move_shards_to_disk(layer.ple_embedding.ngram_embedding, tmp_path)
        host_contexts = {} if table == "on-disk" else None
        width = 64
        hidden = [
            [mx.random.normal((1, len(ids), width)) for ids in step] for step in steps
        ]
        native_caches = [ArraysCache(4), ArraysCache(4)]
        expected = [
            mx.concatenate(
                [
                    layer(h, mx.array([ids]), native_caches[request], None)
                    for request, (h, ids) in enumerate(
                        zip(step_hidden, step, strict=True)
                    )
                ],
                axis=1,
            )
            for step_hidden, step in zip(hidden, steps, strict=True)
        ]
        state_cache = PagedStateCache(
            [
                DenseStateViews([mx.zeros((2, 9, width))]),
                DenseStateViews([mx.zeros((2, 2))]),
            ]
        )
        wrapper = PLEPagedWrapper(layer, 1, 0, state_cache)
        offsets = [0, 0]
        actual = []
        for step_hidden, step in zip(hidden, steps, strict=True):
            lengths = [len(ids) for ids in step]
            set_context(
                PagedAttentionContext(
                    slot_mapping=[],
                    offsets=list(offsets),
                    cu_seqlens=[0, *np.cumsum(lengths).tolist()],
                    state_slot_mapping=[0, 1],
                    request_ids=["a", "b"],
                    ple_host_contexts=host_contexts,
                )
            )
            try:
                actual.append(
                    wrapper(
                        mx.concatenate(step_hidden, axis=1),
                        mx.array([[token for ids in step for token in ids]]),
                        None,
                        None,
                    )
                )
            finally:
                clear_context()
            offsets = [offset + n for offset, n in zip(offsets, lengths, strict=True)]

        for got, want in zip(actual, expected, strict=True):
            np.testing.assert_allclose(np.array(got), np.array(want), atol=1e-6)
        if host_contexts is not None:
            assert host_contexts[("a", 0)][0] == offsets[0]
            assert host_contexts[("a", 0)][1].tolist() == [EOS, 53]

    def test_quantized_shards_merge_into_one_table(self) -> None:
        table = ShardedEmbedding(101, 32, 2)
        table.shards = [
            nn.QuantizedEmbedding.from_embedding(shard, group_size=32, bits=4)
            for shard in table.shards
        ]
        ids = mx.array([[0, 1, table.shard_offsets[1] - 1, table.shard_offsets[1]]])
        ids = mx.concatenate([ids, ids[:, ::-1] * 0 + table.shard_offsets[-1] - 1])
        expected = np.array(table(ids))

        assert _merge_resident_shards(table)

        assert not table.shards
        np.testing.assert_array_equal(np.array(table(ids)), expected)

    def test_paged_requests_match_mlx_vlm_through_chunks_decode_and_reuse(
        self,
    ) -> None:
        mx.random.seed(7)
        reference = _tiny_qwen4_model()
        _randomize(reference)
        paged = _tiny_qwen4_model()
        paged.update(reference.parameters())
        reference_lm, paged_lm = reference.language_model, paged.language_model
        plan = build_hybrid_runtime_plan(
            asdict(paged_lm.args), 8, (torch.float32, torch.float32)
        )
        runtime = HybridPagedAttentionRuntime(hybrid_plan=plan, dtype=mx.float32)
        initialize_hybrid_runtime(
            runtime, 40, block_size=16, num_kv_heads=2, head_dim=64, index_key_dim=32
        )
        patched = runtime.patch_model(paged_lm.model)
        num_kv_groups = len(runtime.kv_scheduler_group_indices())
        num_state_groups = len(runtime.state_scheduler_group_indices())
        requests = ("a", "b", "c")
        # The scheduler gives every cache group its own blocks.
        kv_blocks = {
            req: [[3 * (3 * g + r) + i for i in range(3)] for g in range(num_kv_groups)]
            for r, req in enumerate(requests)
        }
        state_blocks = {
            req: [18 + r * num_state_groups + g for g in range(num_state_groups)]
            for r, req in enumerate(requests)
        }
        # c's PLE state reuses the block a's layer 2 GDN held; that layer runs
        # after PLE on layer 1.
        ple_group = runtime.state_caches[1].layer_group_ordinal(0)
        gdn_group = runtime.state_caches[0].layer_group_ordinal(2)
        state_blocks["c"][ple_group] = state_blocks["a"][gdn_group]
        ids = list(range(9, 60))
        # (requests, token segments, decode requests); a finishes after these.
        steps_with_a = [
            (("a", "b"), (ids[:7], ids[7:12]), 0),
            (("a", "b"), (ids[12:13], ids[13:14]), 2),
            (("a", "b"), (ids[14:15], ids[15:21]), 1),
            (("a", "b"), (ids[21:22], ids[22:23]), 2),
        ]
        steps_after_a = [
            (("b", "c"), (ids[23:24], ids[24:30]), 1),
            (("b", "c"), (ids[30:31], ids[31:32]), 2),
            (("b", "c"), (ids[32:33], ids[33:34]), 2),
        ]
        reference_caches = {req: reference_lm.make_cache() for req in requests}
        expected = [
            (
                req,
                np.array(
                    reference_lm.lm_head(
                        reference_lm.model(
                            mx.array([tokens]), cache=reference_caches[req]
                        )
                    )
                ),
            )
            for step_requests, segments, _ in (*steps_with_a, *steps_after_a)
            for req, tokens in zip(step_requests, segments, strict=True)
        ]
        offsets = dict.fromkeys(requests, 0)

        def run_paged_step(step_requests, segments, num_decode):
            positions = [
                (req, pos)
                for req, tokens in zip(step_requests, segments, strict=True)
                for pos in range(offsets[req], offsets[req] + len(tokens))
            ]
            groups = tuple(
                PagedKVGroupContext(
                    slot_mapping=[
                        kv_blocks[req][g][pos // 16] * 16 + pos % 16
                        for req, pos in positions
                    ],
                    block_tables=[kv_blocks[req][g] for req in step_requests],
                    block_size=16,
                )
                for g in range(num_kv_groups)
            )
            ctx = PagedAttentionContext(
                slot_mapping=groups[0].slot_mapping,
                block_tables=groups[0].block_tables,
                kv_groups=groups,
                context_lens=[
                    offsets[req] + len(tokens)
                    for req, tokens in zip(step_requests, segments, strict=True)
                ],
                offsets=[offsets[req] for req in step_requests],
                cu_seqlens=list(accumulate(map(len, segments), initial=0)),
                num_decode_requests=num_decode,
            )
            runtime.populate_step_context(
                req_ids=list(step_requests),
                ctx=ctx,
                state_block_ids=[
                    [[block] for block in state_blocks[req]] for req in step_requests
                ],
                step_positions=[
                    (offsets[req], len(tokens))
                    for req, tokens in zip(step_requests, segments, strict=True)
                ],
            )
            set_context(ctx)
            try:
                logits = paged_lm.lm_head(
                    paged_lm.model(
                        mx.array(
                            [[token for segment in segments for token in segment]]
                        ),
                        cache=[OffsetCache(max(ctx.offsets)) for _ in range(8)],
                    )
                )
                outputs = [logits]
                runtime.extend_forward_eval_outputs(outputs)
                mx.eval(*outputs)
            finally:
                clear_context()
            for req, tokens in zip(step_requests, segments, strict=True):
                offsets[req] += len(tokens)
            return [
                np.array(logits[:, start:end])
                for start, end in pairwise(ctx.cu_seqlens)
            ]

        actual = [out for step in steps_with_a for out in run_paged_step(*step)]
        runtime.release_requests({"a"})
        actual += [out for step in steps_after_a for out in run_paged_step(*step)]

        assert patched == 9
        for (req, want), got in zip(expected, actual, strict=True):
            np.testing.assert_allclose(got, want, atol=2e-3, err_msg=req)


def run_verify_schedule(
    reference_lm, paged_lm, runtime
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Prefill two requests, then run verify spans of 1 + 3 drafts with partial
    accepts. Returns, per request, the logits of the kept rows and the plain
    (unpaged) model's logits for the same accepted stream.
    """
    from vllm_metal.attention.impls.gdn_lazy import GDNLazyKernels
    from vllm_metal.attention.impls.gdn_spec import apply_spec_decode_acceptance
    from vllm_metal.attention.impls.ple import apply_ple_spec_acceptance
    from vllm_metal.attention.impls.qwen4_fast import apply_fast_verify_acceptance

    num_kv_groups = len(runtime.kv_scheduler_group_indices())
    num_state_groups = len(runtime.state_scheduler_group_indices())
    requests = ("a", "b")
    kv_blocks = {
        req: [[3 * (2 * g + r) + i for i in range(3)] for g in range(num_kv_groups)]
        for r, req in enumerate(requests)
    }
    state_blocks = {
        req: [
            6 * num_kv_groups + r * num_state_groups + g
            for g in range(num_state_groups)
        ]
        for r, req in enumerate(requests)
    }
    # Each request's true token stream; drafts are right or wrong at will.
    truth = {"a": list(range(9, 49)), "b": list(range(60, 100))}
    offsets = dict.fromkeys(requests, 0)

    def run_step(segments, num_decode):
        positions = [
            (req, pos)
            for req, tokens in segments
            for pos in range(offsets[req], offsets[req] + len(tokens))
        ]
        groups = tuple(
            PagedKVGroupContext(
                slot_mapping=[
                    kv_blocks[req][g][pos // 16] * 16 + pos % 16
                    for req, pos in positions
                ],
                block_tables=[kv_blocks[req][g] for req, _ in segments],
                block_size=16,
            )
            for g in range(num_kv_groups)
        )
        ctx = PagedAttentionContext(
            slot_mapping=groups[0].slot_mapping,
            block_tables=groups[0].block_tables,
            kv_groups=groups,
            context_lens=[offsets[req] + len(tokens) for req, tokens in segments],
            offsets=[offsets[req] for req, _ in segments],
            cu_seqlens=list(
                accumulate((len(tokens) for _, tokens in segments), initial=0)
            ),
            num_decode_requests=num_decode,
        )
        runtime.populate_step_context(
            req_ids=[req for req, _ in segments],
            ctx=ctx,
            state_block_ids=[
                [[block] for block in state_blocks[req]] for req, _ in segments
            ],
            step_positions=[(offsets[req], len(tokens)) for req, tokens in segments],
        )
        for state_cache in runtime.state_caches:
            state_cache.spec_verify_stash = None
            state_cache.ple_verify_stash = None
            state_cache.fast_verify_stash = None
        set_context(ctx)
        try:
            logits = paged_lm.lm_head(
                paged_lm.model(
                    mx.array([[t for _, tokens in segments for t in tokens]]),
                    cache=[OffsetCache(max(ctx.offsets)) for _ in range(8)],
                )
            )
            outputs = [logits]
            runtime.extend_forward_eval_outputs(outputs)
            mx.eval(*outputs)
        finally:
            clear_context()
        return [
            np.array(logits[0, start:end].astype(mx.float32))
            for start, end in pairwise(ctx.cu_seqlens)
        ]

    def accept(committed):
        for state_cache in runtime.state_caches:
            if state_cache.spec_verify_stash is not None:
                apply_spec_decode_acceptance(
                    state_cache, GDNLazyKernels.shared(), committed
                )
            if state_cache.ple_verify_stash is not None:
                apply_ple_spec_acceptance(state_cache, committed)
            if state_cache.fast_verify_stash is not None:
                apply_fast_verify_acceptance(state_cache, committed)
        runtime.materialize_pending_state()

    # Prefill, then verify spans of 1 + 3 drafts. Each entry: how many
    # drafts are right (the next one is wrong).
    prompt = {"a": 7, "b": 5}
    run_step([(req, truth[req][: prompt[req]]) for req in requests], 0)
    for req in requests:
        offsets[req] = prompt[req]
    got: dict[str, list[np.ndarray]] = {req: [] for req in requests}
    schedule = [(0, 3), (1, 0), (3, 2), (2, 1), (0, 0), (3, 3), (1, 2)]
    for accepted in schedule:
        segments = []
        for req, right in zip(requests, accepted, strict=True):
            pos = offsets[req]
            span = truth[req][pos : pos + 1 + right]
            span += [500 - k for k in range(3 - right)]  # wrong drafts
            segments.append((req, span))
        rows = run_step(segments, len(segments))
        committed = [right + 1 for right in accepted]
        accept(committed)
        for (req, _), keep, out in zip(segments, committed, rows, strict=True):
            got[req].extend(out[:keep])
            offsets[req] += keep

    result = {}
    for req in requests:
        cache = reference_lm.make_cache()
        stream = truth[req][: offsets[req]]
        want = np.array(
            reference_lm.lm_head(
                reference_lm.model(mx.array([stream]), cache=cache)
            ).astype(mx.float32)
        )[0, prompt[req] :]
        result[req] = (np.stack(got[req]), want)
    return result


class TestQwen4SpecVerify:
    """Verify spans with partial accepts leave GDN, PLE and QSA state exact."""

    def test_partial_accepts_match_plain_decoding(self) -> None:
        mx.random.seed(11)
        reference = _tiny_qwen4_model()
        _randomize(reference)
        paged = _tiny_qwen4_model()
        paged.update(reference.parameters())
        reference_lm, paged_lm = reference.language_model, paged.language_model
        plan = build_hybrid_runtime_plan(
            asdict(paged_lm.args), 8, (torch.float32, torch.float32)
        )
        runtime = HybridPagedAttentionRuntime(hybrid_plan=plan, dtype=mx.float32)
        initialize_hybrid_runtime(
            runtime, 40, block_size=16, num_kv_heads=2, head_dim=64, index_key_dim=32
        )
        runtime.patch_model(paged_lm.model)
        results = run_verify_schedule(reference_lm, paged_lm, runtime)
        for req, (got, want) in results.items():
            np.testing.assert_allclose(got, want, atol=2e-3, err_msg=req)


class _FakeGDN(nn.Module):
    num_k_heads = 1
    num_v_heads = 1

    def __init__(self) -> None:
        super().__init__()
        self.in_proj_qkv = nn.Linear(4, 4)
        self.conv1d = nn.Conv1d(4, 4, 2)


class _FakeSDPA(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.q_proj = nn.Linear(4, 4)
        self.k_proj = nn.Linear(4, 4)
        self.v_proj = nn.Linear(4, 4)
        self.o_proj = nn.Linear(4, 4)


class _Layer(nn.Module):
    def __init__(self, layer_idx: int) -> None:
        super().__init__()
        if (layer_idx + 1) % 4:
            self.linear_attn = _FakeGDN()
        else:
            self.self_attn = _FakeSDPA()


class TestQwen4Runtime:
    def test_layer_one_wraps_gdn_and_ple_into_their_own_caches(self) -> None:
        plan = build_hybrid_runtime_plan(
            QWEN4_TINY_ARGS, 4, (torch.float32, torch.float32)
        )
        runtime = HybridPagedAttentionRuntime(hybrid_plan=plan, dtype=mx.float32)
        initialize_hybrid_runtime(runtime, 8)
        model = nn.Module()
        model.layers = [_Layer(i) for i in range(4)]
        model.layers[1].ple = _tiny_ple_layer()

        patched = runtime.patch_model(model)
        gdn_cache, ple_cache = runtime.state_caches

        assert patched == 5
        assert {"layers.1.linear_attn", "layers.1.ple"} <= set(runtime.storage.specs)
        assert isinstance(model.layers[1].linear_attn, GDNPagedAttentionWrapper)
        assert model.layers[1].linear_attn._gdn_state_cache is gdn_cache
        assert model.layers[1].linear_attn._gdn_cache_idx == 1
        assert isinstance(model.layers[1].ple, PLEPagedWrapper)
        assert model.layers[1].ple._state_cache is ple_cache
        assert model.layers[1].ple._cache_idx == 0
        assert isinstance(model.layers[3].self_attn, SDPAPagedAttentionWrapper)
        assert ple_cache.conv_states[0].shape[1:] == (9, 64)
        assert ple_cache.recurrent_states[0].shape[1:] == (2,)


class TestQSAPaged:
    """Rows past the indexer budget attend only the blocks the indexer picks.

    The tiny model's budget is 16 tokens: contexts past 19 tokens are sparse.
    """

    @staticmethod
    def _run(
        runtime,
        reference_lm,
        paged_lm,
        tokens,
        steps,
        kv_blocks,
        state_rows,
        prompt_positions=None,
    ):
        """Logits of mlx-vlm and of the paged runtime, per request and step.

        ``prompt_positions`` maps a multimodal request to its ``(positions
        (3, prompt_len), delta)``; the runner's multimodal forward hands those
        to the model and to the paged context.

        ``steps`` are ``(requests, token counts, decode requests)``; a request
        first seen with a block table that another request filled starts at the
        length of that shared prefix (``state_rows`` holds its checkpoint).
        """
        num_kv_groups = len(runtime.kv_scheduler_group_indices())
        prompt_positions = prompt_positions or {}

        def rope_positions(req, start, n):
            idx = np.arange(start, start + n)
            if req not in prompt_positions:
                return np.broadcast_to(idx, (3, n))
            prompt, delta = prompt_positions[req]
            out = np.broadcast_to(idx + delta, (3, n)).copy()
            inside = idx < prompt.shape[1]
            out[:, inside] = prompt[:, idx[inside]]
            return out

        def position_ids(req, start, n):
            return mx.array(rope_positions(req, start, n)[:, None, :], dtype=mx.int32)

        starts = {req: start for req, (start, _) in tokens.items()}
        offsets = dict(starts)
        reference_caches = {}
        reference_offsets = dict(starts)
        expected = []
        for step_requests, counts, _ in steps:
            for req, n in zip(step_requests, counts, strict=True):
                ids = tokens[req][1]
                if req not in reference_caches:
                    reference_caches[req] = reference_lm.make_cache()
                    if starts[req]:
                        reference_lm.model(
                            mx.array([ids[: starts[req]]]),
                            cache=reference_caches[req],
                            position_ids=position_ids(req, 0, starts[req]),
                        )
                start = reference_offsets[req]
                reference_offsets[req] += n
                expected.append(
                    np.array(
                        reference_lm.lm_head(
                            reference_lm.model(
                                mx.array([ids[start : start + n]]),
                                cache=reference_caches[req],
                                position_ids=position_ids(req, start, n),
                            )
                        ).astype(mx.float32)
                    )
                )

        actual = []
        for step_requests, counts, num_decode in steps:
            segments = [
                tokens[req][1][offsets[req] : offsets[req] + n]
                for req, n in zip(step_requests, counts, strict=True)
            ]
            positions = [
                (req, pos)
                for req, n in zip(step_requests, counts, strict=True)
                for pos in range(offsets[req], offsets[req] + n)
            ]
            groups = tuple(
                PagedKVGroupContext(
                    slot_mapping=[
                        kv_blocks[req][g][pos // 16] * 16 + pos % 16
                        for req, pos in positions
                    ],
                    block_tables=[kv_blocks[req][g] for req in step_requests],
                    block_size=16,
                )
                for g in range(num_kv_groups)
            )
            ctx = PagedAttentionContext(
                slot_mapping=groups[0].slot_mapping,
                block_tables=groups[0].block_tables,
                kv_groups=groups,
                context_lens=[
                    offsets[req] + n
                    for req, n in zip(step_requests, counts, strict=True)
                ],
                offsets=[offsets[req] for req in step_requests],
                cu_seqlens=list(accumulate(counts, initial=0)),
                num_decode_requests=num_decode,
                num_decode_tokens=num_decode,
                max_decode_context_len=max(
                    (offsets[req] + 1 for req in step_requests[:num_decode]), default=0
                ),
            )
            runtime.populate_step_context(
                req_ids=list(step_requests),
                ctx=ctx,
                state_block_ids=[state_rows[req] for req in step_requests],
                step_positions=[
                    (offsets[req], n)
                    for req, n in zip(step_requests, counts, strict=True)
                ],
            )
            packed_positions = None
            if prompt_positions:
                # As the runner's multimodal forward does for the whole step.
                per_request = [
                    position_ids(req, offsets[req], n)
                    for req, n in zip(step_requests, counts, strict=True)
                ]
                ctx.segment_positions = [
                    pos if req in prompt_positions else None
                    for req, pos in zip(step_requests, per_request, strict=True)
                ]
                ctx.request_positions = [
                    prompt_positions.get(req) for req in step_requests
                ]
                packed_positions = mx.concatenate(per_request, axis=2)
            set_context(ctx)
            try:
                input_ids = mx.array([[t for segment in segments for t in segment]])
                # The runner feeds a decode-only step as one row per request,
                # except through the multimodal forward.
                batch_rows = (
                    runtime.decode_rows_as_batch
                    and num_decode == len(positions)
                    and not prompt_positions
                )
                if batch_rows:
                    input_ids = input_ids.reshape(-1, 1)
                logits = paged_lm.lm_head(
                    paged_lm.model(
                        input_ids,
                        cache=[OffsetCache(max(ctx.offsets)) for _ in range(8)],
                        **(
                            {"position_ids": packed_positions}
                            if packed_positions is not None
                            else {}
                        ),
                    )
                )
                if batch_rows:
                    logits = logits.reshape(1, len(positions), -1)
                logits = logits.astype(mx.float32)
                outputs = [logits]
                runtime.extend_forward_eval_outputs(outputs)
                mx.eval(*outputs)
            finally:
                clear_context()
            runtime.materialize_pending_state()
            assert ctx.qsa_plans
            for req, n in zip(step_requests, counts, strict=True):
                offsets[req] += n
            actual += [
                np.array(logits[:, start:end])
                for start, end in pairwise(ctx.cu_seqlens)
            ]
        return expected, actual

    @staticmethod
    def _models(*, prefix_caching: bool):
        mx.random.seed(11)
        reference = _tiny_qwen4_model()
        _randomize(reference)
        paged = _tiny_qwen4_model()
        paged.update(reference.parameters())
        reference_lm, paged_lm = reference.language_model, paged.language_model
        plan = build_hybrid_runtime_plan(
            asdict(paged_lm.args), 8, (torch.float32, torch.float32)
        )
        runtime = HybridPagedAttentionRuntime(
            hybrid_plan=plan, dtype=mx.float32, prefix_caching=prefix_caching
        )
        initialize_hybrid_runtime(
            runtime,
            128,
            block_size=16,
            num_kv_heads=2,
            head_dim=64,
            index_key_dim=32,
            prefix_caching=prefix_caching,
        )
        runtime.patch_model(paged_lm.model)
        return runtime, reference_lm, paged_lm

    @pytest.mark.parametrize("score_kernel_rows", [64, 0])
    def test_long_requests_match_mlx_vlm_through_chunks_and_decode(
        self, monkeypatch, score_kernel_rows
    ) -> None:
        # Decode-sized steps score blocks in one kernel; prefill-sized ones
        # with a matrix product. Zero sends every step down the second path.
        monkeypatch.setattr(qsa, "_SCORE_KERNEL_MAX_ROWS", score_kernel_rows)
        runtime, reference_lm, paged_lm = self._models(prefix_caching=False)
        num_kv_groups = len(runtime.kv_scheduler_group_indices())
        num_state_groups = len(runtime.state_scheduler_group_indices())
        requests = ("long", "short", "late")
        pages = 8
        kv_blocks = {
            req: [
                [pages * (len(requests) * g + r) + i for i in range(pages)]
                for g in range(num_kv_groups)
            ]
            for r, req in enumerate(requests)
        }
        first_state = pages * len(requests) * num_kv_groups
        state_rows = {
            req: [
                [first_state + r * num_state_groups + g]
                for g in range(num_state_groups)
            ]
            for r, req in enumerate(requests)
        }
        rng = np.random.default_rng(3)
        tokens = {req: (0, rng.integers(9, 500, size=120).tolist()) for req in requests}
        # Steps split blocks of four, mix dense and sparse rows, and decode both.
        steps = [
            (("long", "short"), (30, 5), 0),
            (("long", "short"), (41, 1), 0),
            (("short", "long", "late"), (1, 1, 22), 2),
            (("long", "short", "late"), (1, 1, 1), 3),
            (("long", "late"), (1, 37), 1),
            (("long", "late"), (1, 1), 2),
            (("late", "long"), (1, 1), 2),
            (("late", "long"), (1, 1), 2),
        ]
        expected, actual = self._run(
            runtime, reference_lm, paged_lm, tokens, steps, kv_blocks, state_rows
        )
        for want, got in zip(expected, actual, strict=True):
            np.testing.assert_allclose(got, want, atol=2e-3)

    @pytest.mark.parametrize("score_kernel_rows", [64, 0])
    def test_image_positions_reach_the_block_keys(
        self, monkeypatch, score_kernel_rows
    ) -> None:
        """A multimodal request's block keys are rotated with the position of
        each block's first token: an image grid's positions, not token indices.

        The prompt is ten text tokens, a 6 by 8 image and more text, 100 tokens
        in all; what the request generates continues after the prompt's last
        position. It shares its steps with a text request.
        """
        monkeypatch.setattr(qsa, "_SCORE_KERNEL_MAX_ROWS", score_kernel_rows)
        runtime, reference_lm, paged_lm = self._models(prefix_caching=False)
        num_kv_groups = len(runtime.kv_scheduler_group_indices())
        num_state_groups = len(runtime.state_scheduler_group_indices())
        requests = ("image", "text")
        pages = 8
        kv_blocks = {
            req: [
                [pages * (len(requests) * g + r) + i for i in range(pages)]
                for g in range(num_kv_groups)
            ]
            for r, req in enumerate(requests)
        }
        first_state = pages * len(requests) * num_kv_groups
        state_rows = {
            req: [
                [first_state + r * num_state_groups + g]
                for g in range(num_state_groups)
            ]
            for r, req in enumerate(requests)
        }
        rows, cols = np.divmod(np.arange(48), 8)
        image = np.stack([np.full(48, 10), 10 + rows, 10 + cols])
        tail = np.broadcast_to(18 + np.arange(42), (3, 42))
        head = np.broadcast_to(np.arange(10), (3, 10))
        prompt = np.concatenate([head, image, tail], axis=1)
        delta = int(prompt[0, -1]) + 1 - prompt.shape[1]
        rng = np.random.default_rng(5)
        tokens = {req: (0, rng.integers(9, 500, size=120).tolist()) for req in requests}
        # The image request turns sparse inside the image, completes blocks
        # across steps, and decodes past its prompt.
        steps = [
            (("image", "text"), (15, 30), 0),
            (("image", "text"), (22, 1), 0),
            (("text", "image"), (1, 41), 1),
            (("image", "text"), (22, 30), 0),
            (("image", "text"), (1, 1), 2),
            (("text", "image"), (1, 1), 2),
            (("image",), (1,), 1),
            (("image", "text"), (1, 1), 2),
        ]
        expected, actual = self._run(
            runtime,
            reference_lm,
            paged_lm,
            tokens,
            steps,
            kv_blocks,
            state_rows,
            prompt_positions={"image": (prompt, delta)},
        )
        for want, got in zip(expected, actual, strict=True):
            np.testing.assert_allclose(got, want, atol=2e-3)

    def test_image_rows_without_prompt_positions_are_refused(self) -> None:
        ctx = PagedAttentionContext(
            slot_mapping=[0],
            block_tables=[[0]],
            context_lens=[1],
            offsets=[0],
            cu_seqlens=[0, 1],
        )
        ctx.segment_positions = [mx.zeros((3, 1, 1), dtype=mx.int32)]
        with pytest.raises(NotImplementedError, match="prompt positions"):
            qsa.build_step_plan(ctx, [[0]], 16, ratio=4, block_topk=4)

    def test_decode_grows_past_the_budget_and_a_cached_prefix_is_reused(self) -> None:
        """A request that decodes from dense into sparse rows pools the blocks
        its dense steps completed, and so does a request that restores that
        request's first page, checkpointed by a decode step, from the prefix
        cache."""
        runtime, reference_lm, paged_lm = self._models(prefix_caching=True)
        num_kv_groups = len(runtime.kv_scheduler_group_indices())
        num_state_groups = len(runtime.state_scheduler_group_indices())
        pages = 4
        kv_blocks = {
            "grow": [
                [pages * 2 * g + i for i in range(pages)] for g in range(num_kv_groups)
            ]
        }
        # "fork" shares the first page of "grow" in every group.
        kv_blocks["fork"] = [
            [table[0], *(pages * 2 * g + pages + i for i in range(1, pages))]
            for g, table in enumerate(kv_blocks["grow"])
        ]
        first_state = pages * 2 * num_kv_groups
        state_rows = {
            "grow": [
                [first_state + 3 * g, first_state + 3 * g + 1]
                for g in range(num_state_groups)
            ]
        }
        state_rows["fork"] = [
            [row[0], first_state + 3 * g + 2]
            for g, row in enumerate(state_rows["grow"])
        ]
        rng = np.random.default_rng(5)
        grow = rng.integers(9, 500, size=40).tolist()
        fork = grow[:16] + rng.integers(9, 500, size=24).tolist()
        tokens = {"grow": (0, grow), "fork": (16, fork)}
        steps = [
            (("grow",), (14,), 0),
            (("grow",), (1,), 1),
            (("grow",), (1,), 1),  # ends the page: its state is the checkpoint
            (("grow", "fork"), (1, 2), 1),
            *[(("grow", "fork"), (1, 1), 2)] * 3,  # both cross the budget
            *[(("fork", "grow"), (1, 1), 2)] * 6,
        ]
        expected, actual = self._run(
            runtime, reference_lm, paged_lm, tokens, steps, kv_blocks, state_rows
        )
        for want, got in zip(expected, actual, strict=True):
            np.testing.assert_allclose(got, want, atol=2e-3)

    def test_a_request_resumed_on_other_pages_pools_its_blocks_again(self) -> None:
        # A preempted request recomputes its prompt on new pages under the
        # same id: the block keys stored for the old pages do not count.
        runtime, reference_lm, paged_lm = self._models(prefix_caching=False)
        num_kv_groups = len(runtime.kv_scheduler_group_indices())
        num_state_groups = len(runtime.state_scheduler_group_indices())
        pages = 4
        state_rows = {
            "r": [[pages * 2 * num_kv_groups + g] for g in range(num_state_groups)]
        }
        tokens = {"r": (0, np.random.default_rng(9).integers(9, 500, size=40).tolist())}
        steps = [(("r",), (18,), 0), *[(("r",), (1,), 1)] * 8]
        for first_page in (0, pages):
            kv_blocks = {
                "r": [
                    [pages * 2 * g + first_page + i for i in range(pages)]
                    for g in range(num_kv_groups)
                ]
            }
            expected, actual = self._run(
                runtime, reference_lm, paged_lm, tokens, steps, kv_blocks, state_rows
            )
            for want, got in zip(expected, actual, strict=True):
                np.testing.assert_allclose(got, want, atol=2e-3)


class TestPackedDecodeRows:
    def test_decode_rows_fold_into_one_call_per_block(self, monkeypatch) -> None:
        """mlx-vlm runs a short ``(1, L)`` block once per position, and a lone
        token through an unpaged forward; packed decode rows take neither."""
        import mlx_vlm.models.linear as mlx_vlm_linear

        monkeypatch.setattr(mlx_vlm_linear, "tokenwise", mlx_vlm_linear.tokenwise)
        language_model = _tiny_qwen4_model().language_model
        assert language_model._supports_batch_invariant_decode()

        prepare_packed_decode(language_model)

        assert not language_model._supports_batch_invariant_decode()
        shapes = []

        def operation(x: mx.array, indices: mx.array) -> tuple[mx.array, mx.array]:
            shapes.append((x.shape, indices.shape))
            return x * 2, indices + 1

        x = mx.arange(24, dtype=mx.float32).reshape(1, 6, 4)
        indices = mx.arange(12).reshape(1, 6, 2)
        doubled, shifted = mlx_vlm_linear.tokenwise(operation, x, indices)
        assert shapes == [((6, 1, 4), (6, 1, 2))]
        np.testing.assert_array_equal(np.array(doubled), np.array(x) * 2)
        np.testing.assert_array_equal(np.array(shifted), np.array(indices) + 1)

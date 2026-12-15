# SPDX-License-Identifier: Apache-2.0
"""Qwen4 with its experts in pools and its n-gram table on disk.

Every comparison is with the same model held in memory, on the paged runtime
the server uses. Offloading only changes where weights are, so wherever both
run the same kernels the results must be bit-identical.
"""

from __future__ import annotations

import copy
import ctypes
import json
import os
from types import SimpleNamespace

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest
from mlx.utils import tree_flatten
from mlx_vlm.utils import load_model

from tests.attention import test_qwen4_fast as fast_tests
from tests.attention.test_qwen4_hybrid import run_verify_schedule
from vllm_metal import expert_copy
from vllm_metal.attention.impls import qwen4_fast
from vllm_metal.expert_pool import PooledSwitchGLU, pool_experts
from vllm_metal.ngram_offload import MappedNGramTable, map_ngram_tables
from vllm_metal.v1.model_lifecycle import ModelLifecycle

pytestmark = pytest.mark.skipif(
    not mx.metal.is_available(), reason="the pools share memory with the GPU"
)

LAYERS = 4
resident_model = fast_tests._small_quantized_model


def _quantize_table(model: nn.Module) -> None:
    for layer in model.language_model.model.layers:
        if getattr(layer, "ple", None) is not None:
            table = layer.ple.ple_embedding.ngram_embedding
            table.shards = [s.to_quantized(32, 4) for s in table.shards]


def _resident() -> nn.Module:
    model = resident_model()
    _quantize_table(model)
    model.set_dtype(mx.bfloat16)
    mx.eval(model.parameters())
    return model


def _layer_bytes(model: nn.Module) -> int:
    switch = model.language_model.model.layers[0].mlp.switch_mlp
    return sum(value.nbytes for _, value in tree_flatten(switch.parameters()))


@pytest.fixture(scope="module")
def checkpoint(tmp_path_factory):
    directory = tmp_path_factory.mktemp("qwen4")
    model = _resident()
    weights = dict(tree_flatten(model.parameters()))
    mx.save_safetensors(str(directory / "model.safetensors"), weights)
    config = copy.deepcopy(fast_tests.SMALL_QWEN4_MOE)
    quantization: dict = {"group_size": 64, "bits": 4}
    for path, module in model.named_modules():
        if hasattr(module, "to_quantized"):
            quantization[path] = False
        elif hasattr(module, "bits"):
            quantization[path] = {
                "group_size": module.group_size,
                "bits": module.bits,
            }
    config["quantization"] = quantization
    (directory / "config.json").write_text(json.dumps(config))
    return directory


def _offloaded(directory, slots: int):
    """A model whose own expert and table weights are wrong, so that only the
    files can give the right answer."""
    model = _resident()
    for layer in model.language_model.model.layers:
        for name in ("gate_proj", "up_proj", "down_proj"):
            projection = layer.mlp.switch_mlp[name]
            projection.weight = mx.zeros_like(projection.weight)
        if getattr(layer, "ple", None) is not None:
            for shard in layer.ple.ple_embedding.ngram_embedding.shards:
                shard.weight = mx.zeros_like(shard.weight)
    experts = model.language_model.model.layers[0].mlp.num_experts
    cache_bytes = slots * LAYERS * _layer_bytes(model) // experts
    pools = pool_experts(model, directory, cache_bytes)
    assert map_ngram_tables(model, directory) > 0
    return model, pools


def _num_experts() -> int:
    return fast_tests.SMALL_QWEN4_MOE["text_config"]["num_experts"]


def _run_decode(monkeypatch, paged: nn.Module, **options):
    """The fast tests' schedule of prefills and decodes on ``paged``."""
    models = iter([paged, _resident()])
    monkeypatch.setattr(fast_tests, "_small_quantized_model", lambda: next(models))
    return fast_tests._decode_logits(**options)


@pytest.mark.parametrize("fast", [False, True])
@pytest.mark.parametrize("adapters", [False, True])
@pytest.mark.parametrize("slots", ["fewest", "some", "all"])
def test_paged_steps_match_the_resident_model(
    checkpoint, monkeypatch, fast, adapters, slots
) -> None:
    """Prefills, decodes and mixed steps of three requests. With adapters, one
    request uses one everywhere, one only on the shared expert, one none, so
    each step mixes adapter and base rows."""
    count = {"fewest": 1, "some": _num_experts() // 2, "all": _num_experts()}[slots]
    want = _run_decode(monkeypatch, _resident(), fast=fast, gdn_adapters=adapters)
    model, pools = _offloaded(checkpoint, count)
    got = _run_decode(monkeypatch, model, fast=fast, gdn_adapters=adapters)
    pools.close()

    for want_logits, got_logits in zip(want, got, strict=True):
        np.testing.assert_array_equal(got_logits, want_logits)
    assert pools.misses > 0
    # A step of three requests can need more experts than "some" has room for.
    assert (pools.whole_layer_calls > 0) == (slots != "all")


def test_adapter_on_the_shared_expert_mixes_with_base_rows(checkpoint) -> None:
    """The MoE block itself, with its shared expert and router wrapped."""
    want_layer = _resident().language_model.model.layers[0]
    model, pools = _offloaded(checkpoint, _num_experts() // 2)
    got_layer = model.language_model.model.layers[0]
    everywhere, shared = (
        fast_tests.ADAPTER_EVERYWHERE,
        fast_tests.ADAPTER_SHARED_EXPERT,
    )
    mx.random.seed(31)
    for rows in [(0, 0, 0), (shared, 0, shared), (everywhere, 0, shared), (shared,)]:
        hyper = (2 * mx.random.normal((len(rows), 1, 1024))).astype(mx.bfloat16)
        x = mx.random.normal((len(rows), 1, 256)).astype(mx.bfloat16)
        inj = mx.random.normal((len(rows), 4)).astype(mx.bfloat16)
        outputs = []
        for layer in (want_layer, got_layer):
            if not hasattr(layer, "_test_punica"):
                punica = fast_tests._wrap_with_adapters(layer)
                object.__setattr__(layer, "_test_punica", punica)
            fast_tests._use_adapters(layer._test_punica, rows)
            moe = qwen4_fast._MoE(layer.mlp, 4)
            assert moe.fused
            outputs.append((moe(x, hyper, inj), layer.mlp(x)))
        for want, got in zip(*outputs, strict=True):
            assert mx.array_equal(want, got)
    pools.close()


@pytest.mark.parametrize("slots", [1, 4])
def test_verify_spans_with_rejected_drafts(checkpoint, monkeypatch, slots) -> None:
    """MTP's verify steps roll back request state; the pools hold none."""

    def run(paged: nn.Module):
        models = iter([paged, _resident()])
        monkeypatch.setattr(fast_tests, "_small_quantized_model", lambda: next(models))
        with pytest.MonkeyPatch.context() as patch:
            patch.setenv("VLLM_METAL_QWEN4_FAST_DECODE", "1")
            runtime, reference_lm, paged_lm = fast_tests._paged_models()
        try:
            return run_verify_schedule(reference_lm, paged_lm, runtime)
        finally:
            qwen4_fast.set_enabled(False)

    want = run(_resident())
    model, pools = _offloaded(checkpoint, slots)
    got = run(model)
    pools.close()
    for request, (logits, _) in want.items():
        np.testing.assert_array_equal(got[request][0], logits)


def test_the_served_checkpoint_layout_loads_without_its_experts(checkpoint) -> None:
    """The loader's own path: lazily through mlx-vlm, then experts and table
    stay on disk and everything else is loaded."""
    reference = _resident()
    model = load_model(checkpoint, lazy=True)
    cache_bytes = LAYERS * _layer_bytes(reference) // 2
    pools = ModelLifecycle._offload_qwen4(model, checkpoint, cache_bytes)

    layers = model.language_model.model.layers
    assert all(type(layer.mlp.switch_mlp) is PooledSwitchGLU for layer in layers)
    tables = [
        layer.ple.ple_embedding.ngram_embedding
        for layer in layers
        if getattr(layer, "ple", None) is not None
    ]
    assert tables and all(type(table) is MappedNGramTable for table in tables)
    tokens = mx.array([[5, 9, 13, 17, 21, 25, 29, 33, 37, 41, 45]])
    want = reference.language_model(tokens).logits
    got = model.language_model(tokens).logits
    assert mx.array_equal(want, got)
    pools.close()


def test_table_rows_match_the_resident_table(checkpoint) -> None:
    reference, model = _resident(), _resident()
    map_ngram_tables(model, checkpoint)
    for want, got in zip(
        reference.language_model.model.layers,
        model.language_model.model.layers,
        strict=True,
    ):
        if getattr(want, "ple", None) is None:
            continue
        want = want.ple.ple_embedding.ngram_embedding
        got = got.ple.ple_embedding.ngram_embedding
        total = want.shard_offsets[-1]
        rows = np.random.default_rng(0).integers(0, total, (1, 700, 4))
        rows[0, 0] = [0, total - 1, want.shard_offsets[1] - 1, want.shard_offsets[1]]
        rows = mx.array(rows)
        assert mx.array_equal(want(rows), got(rows))
        with pytest.raises(IndexError):
            got(mx.array([total]))


class TestPool:
    def _switch(self, checkpoint, slots: int):
        model, pools = _offloaded(checkpoint, slots)
        return model.language_model.model.layers[0].mlp.switch_mlp, pools

    def test_evicts_the_least_used_expert(self, checkpoint) -> None:
        switch, pools = self._switch(checkpoint, 3)
        pool = switch._pool
        for experts in ([0, 1], [0, 2], [0, 1], [0, 1]):
            switch.end(switch.begin(mx.array([experts], dtype=mx.uint32)))
        # 2 was used once, 0 and 1 more often, though 2 is not the oldest load.
        switch.end(switch.begin(mx.array([[0, 3]], dtype=mx.uint32)))
        assert sorted(pool.expert_in.tolist()) == [0, 1, 3]
        assert (pools.hits, pools.misses) == (6, 4)
        pools.close()

    def test_failed_copy_is_retried(self, checkpoint, monkeypatch) -> None:
        switch, pools = self._switch(checkpoint, 2)
        indices = mx.array([[0, 1]], dtype=mx.uint32)

        def fail(rows) -> None:
            raise MemoryError

        with monkeypatch.context() as patch:
            patch.setattr(pools.copier, "start", fail)
            with pytest.raises(MemoryError):
                switch.begin(indices)
        assert switch._pool.expert_in.tolist() == [-1, -1]
        slots = np.array(switch.begin(indices))[0]
        want = _resident().language_model.model.layers[0].mlp.switch_mlp
        for expert, slot in enumerate(slots.tolist()):
            assert mx.array_equal(
                switch.up_proj.weight[slot], want.up_proj.weight[expert]
            )
        pools.close()

    def test_truncated_checkpoint_fails_at_load(self, checkpoint, tmp_path) -> None:
        for file in checkpoint.iterdir():
            (tmp_path / file.name).write_bytes(file.read_bytes())
        model, pools = _offloaded(checkpoint, 1)
        pools.close()
        path = tmp_path / "model.safetensors"
        os.truncate(path, path.stat().st_size // 2)
        with pytest.raises(ValueError, match="inside an expert"):
            pool_experts(_resident(), tmp_path, _layer_bytes(_resident()) * LAYERS)

    def test_slots_promised_before_the_routing_is_known(self, checkpoint) -> None:
        model, pools = _offloaded(checkpoint, 3)
        switches = [x.mlp.switch_mlp for x in model.language_model.model.layers]
        first, second, last = switches[0], switches[1], switches[-1]
        indices = mx.array([[[1, 2]]], dtype=mx.uint32)

        slots = first.begin_later(indices)
        assert first._pool.expert_in.tolist() == [-1, -1, -1]
        second.begin_later(indices)
        loaded = first._pool.expert_in[np.array(slots)]
        assert loaded.tolist() == [[[1, 2]]]
        # Any other call fills in what is still promised as well.
        first.begin(indices)
        assert sorted(second._pool.expert_in.tolist()) == [-1, 1, 2]
        # No layer follows the last one, and more ids than slots may need a
        # whole layer, so both wait.
        last.begin_later(indices)
        assert sorted(last._pool.expert_in.tolist()) == [-1, 1, 2]
        second.begin_later(mx.array([[[1, 2]], [[0, 3]]], dtype=mx.uint32))
        assert pools._later is None and pools.whole_layer_calls == 1
        pools.close()

    def test_unfinished_kernels_keep_the_weights_they_were_given(
        self, checkpoint
    ) -> None:
        """Nothing evaluates the first call's output before the second call
        wants its slots."""
        switch, pools = self._switch(checkpoint, 2)
        want = _resident().language_model.model.layers[0].mlp.switch_mlp
        mx.random.seed(0)
        x = mx.random.normal((1, 1, 256)).astype(mx.bfloat16)
        calls = [mx.array([[pair]], dtype=mx.uint32) for pair in ([0, 1], [2, 3])]
        got = [switch(x, call) for call in calls]
        for call, output in zip(calls, got, strict=True):
            assert mx.array_equal(want(x, call), output)
        pools.close()

    def test_cache_below_one_expert_per_layer_is_rejected(self, checkpoint) -> None:
        with pytest.raises(ValueError, match="too small"):
            pool_experts(_resident(), checkpoint, 1)


class TestCopier:
    def _copy(self, copier: expert_copy.Copier, path) -> None:
        source = np.random.default_rng(0).integers(0, 256, 3 << 20, np.uint8)
        path.write_bytes(source.tobytes())
        source = copier.map(path)
        assert copier.map(path) is source
        # Drop it from memory, so that the copy has to read the file.
        sync = ctypes.CDLL(None).msync
        sync.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
        invalidate = 2  # MS_INVALIDATE
        assert sync(source.ctypes.data, source.size, invalidate) == 0
        target = np.zeros_like(source)
        # (from, to, size): less, exactly and more than one piece of the copy.
        pieces = [(5, 1 << 20, 100), (1 << 18, 0, 1 << 18), (700001, 1 << 21, 900001)]
        # Two that continue each other, and one that does so only in the source.
        pieces += [(0, 1 << 19, 1000), (1000, (1 << 19) + 1000, 300000)]
        pieces += [(301000, (1 << 19) + 301001, 50)]
        want = target.copy()
        for at, to, size in pieces:
            want[to : to + size] = source[at : at + size]
        rows = np.array(pieces) + [source.ctypes.data, target.ctypes.data, 0]
        handles = [copier.start(rows), copier.start(rows[:0])]
        for handle in handles:
            copier.finish(handle)
        np.testing.assert_array_equal(target, want)
        copier.close()

    def test_python_threads(self, tmp_path) -> None:
        copier = expert_copy.Copier(tmp_path / "missing.dylib")
        self._copy(copier, tmp_path / "file")

    def test_native(self, tmp_path) -> None:
        library = expert_copy.build(tmp_path / "copy.dylib")
        copier = expert_copy.Copier(library)
        assert copier._library is not None
        self._copy(copier, tmp_path / "file")


def _platform_config(**fields) -> SimpleNamespace:
    config = {
        "model_config": SimpleNamespace(
            runner_type="generate",
            hf_text_config=SimpleNamespace(model_type="qwen4_exp_text"),
        ),
        "parallel_config": SimpleNamespace(pipeline_parallel_size=1),
        "lora_config": None,
        "speculative_config": None,
    }
    return SimpleNamespace(**(config | fields))


def test_platform_takes_adapters_and_mtp_for_qwen4_only() -> None:
    from vllm_metal.platform import MetalPlatform

    check = MetalPlatform._check_moe_expert_offload_config
    mtp = SimpleNamespace(method="mtp")
    check(
        _platform_config(lora_config=SimpleNamespace(), speculative_config=mtp), "mlx"
    )
    with pytest.raises(NotImplementedError, match="speculative"):
        check(
            _platform_config(speculative_config=SimpleNamespace(method="ngram")), "mlx"
        )

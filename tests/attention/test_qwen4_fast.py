# SPDX-License-Identifier: Apache-2.0
"""Qwen4 fast decode path against the reference path it replaces.

The fast kernels round like the reference where that is cheap but sum in a
different order, so results are compared within a few bfloat16 steps of the
largest reference magnitude rather than exactly.
"""

from __future__ import annotations

import copy
from dataclasses import asdict

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest
import torch
from mlx_vlm.utils import get_model_and_args, update_module_configs

from tests.attention.test_qwen4_hybrid import TINY_QWEN4_MOE, TestQSAPaged, _randomize
from tests.stub_runner import initialize_hybrid_runtime
from vllm_metal.attention.impls import qwen4_fast
from vllm_metal.attention.runtime.factory import build_hybrid_runtime_plan
from vllm_metal.attention.runtime.hybrid import HybridPagedAttentionRuntime

pytestmark = pytest.mark.skipif(
    not mx.metal.is_available(), reason="the fast path is Metal kernels"
)

# One bfloat16 step at magnitude m is m * 2**-7.
BF16_STEP = 2.0**-7

# Sized so that every fused kernel's layout constraints hold.
SMALL_QWEN4_MOE = copy.deepcopy(TINY_QWEN4_MOE)
SMALL_QWEN4_MOE["text_config"].update(
    {
        "hidden_size": 256,
        "num_hidden_layers": 4,
        "layer_types": ["linear_attention"] * 3 + ["full_attention"],
        "hc_lowrank": 128,
        "moe_intermediate_size": 256,
        "shared_expert_intermediate_size": 128,
        "norm_topk_prob": True,
        "output_gate_type": "sigmoid",
        "ple_embed_dim": 256,
    }
)
SMALL_QWEN4_MOE["vision_config"]["out_hidden_size"] = 256


def _small_quantized_model():
    """A bfloat16 Qwen4 quantized like the served checkpoint.

    Experts are 4-bit, the other projections 8-bit, and the router stays a
    dense linear. The same seed gives the same weights on every call.
    """
    mx.random.seed(5)
    config = copy.deepcopy(SMALL_QWEN4_MOE)
    model_class, _ = get_model_and_args(config=copy.deepcopy(config))
    model_config = update_module_configs(
        model_class.ModelConfig.from_dict(copy.deepcopy(config)),
        model_class,
        copy.deepcopy(config),
        ["text", "vision"],
    )
    model = model_class.Model(model_config)
    _randomize(model)

    def predicate(path: str, module: nn.Module):
        if not hasattr(module, "to_quantized") or not path.startswith("model.layers"):
            return False
        if path.endswith("mlp.gate") or "ple_embedding" in path:
            return False
        return {"group_size": 64, "bits": 4 if "switch_mlp" in path else 8}

    nn.quantize(model.language_model, class_predicate=predicate)
    # Spread the router logits: with near-ties a rounding difference picks
    # another expert, which is a legitimate but large change of the output.
    for decoder_layer in model.language_model.model.layers:
        decoder_layer.mlp.gate.weight = 30 * decoder_layer.mlp.gate.weight
    model.set_dtype(mx.bfloat16)
    model.eval()
    mx.eval(model.parameters())
    return model


def _assert_close(got: mx.array, want: mx.array, steps: float) -> None:
    want32 = np.array(want.astype(mx.float32))
    got32 = np.array(got.astype(mx.float32)).reshape(want32.shape)
    np.testing.assert_allclose(
        got32, want32, rtol=0, atol=steps * BF16_STEP * float(np.abs(want32).max())
    )


@pytest.fixture(scope="module")
def layer():
    return _small_quantized_model().language_model.model.layers[0]


@pytest.mark.parametrize("rows", [1, 5])
@pytest.mark.parametrize(
    "residual", [qwen4_fast._GatedResidual, qwen4_fast._FusedResidual]
)
def test_gated_residual_matches_reference(layer, rows, residual) -> None:
    module = layer.attn_hyper_connection
    assert residual.supported(module)
    mx.random.seed(rows)
    x = (2 * mx.random.normal((rows, 1, 1024))).astype(mx.bfloat16)
    want_mixed, _, want_gate = module(x)

    mixed, inj = residual(module, module.hc_norm.eps)(x)

    _assert_close(mixed, want_mixed, steps=2)
    gate = 2 * mx.sigmoid(inj.astype(mx.float32) / module.hc_count)
    _assert_close(gate, want_gate, steps=2)


@pytest.mark.parametrize("rows", [1, 5])
def test_inject_matches_reference(rows) -> None:
    mx.random.seed(rows)
    branch = mx.random.normal((rows, 1, 256)).astype(mx.bfloat16)
    x = mx.random.normal((rows, 1, 1024)).astype(mx.bfloat16)
    inj = mx.random.normal((rows, 4)).astype(mx.bfloat16)
    gate = 2 * mx.sigmoid(inj / 4)
    want = x + (branch[..., None, :] * gate[:, None, :, None]).reshape(x.shape)

    got = qwen4_fast._Inject(4, 256)(branch, x, inj)

    _assert_close(got, want, steps=1)


@pytest.mark.parametrize("rows", [1, 5])
@pytest.mark.parametrize("fused", [False, True])
def test_moe_block_matches_reference(layer, rows, fused) -> None:
    """Router, routed experts, shared expert and injection in one call."""
    module = layer.mlp
    assert qwen4_fast._MoE.supported(module)
    moe = qwen4_fast._MoE(module, 4)
    assert moe.fused
    moe.fused = fused
    mx.random.seed(10 + rows)
    x = mx.random.normal((rows, 1, 256)).astype(mx.bfloat16)
    hyper = mx.random.normal((rows, 1, 1024)).astype(mx.bfloat16)
    inj = mx.random.normal((rows, 4)).astype(mx.bfloat16)
    gate = 2 * mx.sigmoid(inj / 4)
    want = hyper + (module(x)[..., None, :] * gate[:, None, :, None]).reshape(
        hyper.shape
    )

    got = moe(x, hyper, inj)

    _assert_close(got, want, steps=3)


def _paged_models():
    paged = _small_quantized_model()
    reference = _small_quantized_model()
    paged_lm = paged.language_model
    plan = build_hybrid_runtime_plan(
        asdict(paged_lm.args), 4, (torch.bfloat16, torch.float32)
    )
    runtime = HybridPagedAttentionRuntime(
        hybrid_plan=plan, dtype=mx.bfloat16, prefix_caching=False
    )
    initialize_hybrid_runtime(
        runtime, 64, block_size=16, num_kv_heads=2, head_dim=64, index_key_dim=32
    )
    runtime.patch_model(paged_lm.model)
    qwen4_fast.install(paged_lm.model)
    return runtime, reference.language_model, paged_lm


def _decode_logits(fast: bool, *, check_plans: bool = True) -> list[np.ndarray]:
    runtime, reference_lm, paged_lm = _paged_models()
    qwen4_fast.set_enabled(fast)
    try:
        requests = ("a", "b", "c")
        num_kv_groups = len(runtime.kv_scheduler_group_indices())
        num_state_groups = len(runtime.state_scheduler_group_indices())
        first_kv = len(requests) * num_state_groups
        state_rows = {
            req: [[r * num_state_groups + g] for g in range(num_state_groups)]
            for r, req in enumerate(requests)
        }
        kv_blocks = {
            req: [
                [first_kv + 2 * (len(requests) * g + r) + i for i in range(2)]
                for g in range(num_kv_groups)
            ]
            for r, req in enumerate(requests)
        }
        rng = np.random.default_rng(3)
        tokens = {req: (0, rng.integers(9, 500, size=30).tolist()) for req in requests}
        steps = [
            (("a", "b"), (9, 5), 0),
            (("a", "b", "c"), (1, 1, 7), 2),
            (("a", "b", "c"), (1, 1, 1), 3),
            (("c", "a", "b"), (1, 1, 1), 3),
            (("b",), (1,), 1),
            (("a", "c"), (1, 1), 2),
        ]
        _, actual = TestQSAPaged._run(
            runtime, reference_lm, paged_lm, tokens, steps, kv_blocks, state_rows
        )
        if fast and check_plans:
            for decoder_layer in paged_lm.model.layers:
                plan = decoder_layer.__dict__["_q4_fast_plan"]
                assert isinstance(plan.attn_residual, qwen4_fast._FusedResidual)
                assert plan.moe.fused
                if decoder_layer.is_linear:
                    assert decoder_layer.linear_attn._q4_fast_plan is not None
        return actual
    finally:
        qwen4_fast.set_enabled(False)


def test_paged_decode_steps_match_the_reference_path() -> None:
    """Decode-only steps stay within rounding noise of the reference path
    through four layers and changing row sets; steps holding a prefill
    segment are untouched.

    bfloat16 rounding differences grow to a few percent of the largest logit
    over four layers (measured 1 to 5 percent), hence the ten percent bound;
    the kernel tests above hold each kernel to a few bfloat16 steps.
    """
    want = _decode_logits(fast=False)
    got = _decode_logits(fast=True)
    for want_logits, got_logits in zip(want, got, strict=True):
        scale = float(np.abs(want_logits).max())
        np.testing.assert_allclose(got_logits, want_logits, rtol=0, atol=0.1 * scale)
    # The first two steps hold a prefill segment: both runs took the same code.
    for want_logits, got_logits in zip(want[:5], got[:5], strict=True):
        np.testing.assert_array_equal(got_logits, want_logits)
    assert any(not np.array_equal(w, g) for w, g in zip(want[5:], got[5:], strict=True))

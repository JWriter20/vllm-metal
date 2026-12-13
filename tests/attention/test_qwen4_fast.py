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

from tests.attention.test_qwen4_hybrid import (
    TINY_QWEN4_MOE,
    TestQSAPaged,
    _randomize,
    run_verify_schedule,
)
from tests.stub_runner import initialize_hybrid_runtime
from vllm_metal.attention.impls import qwen4_fast
from vllm_metal.attention.runtime.factory import build_hybrid_runtime_plan
from vllm_metal.attention.runtime.hybrid import HybridPagedAttentionRuntime
from vllm_metal.v1.lora import (
    LoRAMapping,
    MLXQuantizedLinearWithLoRA,
    PunicaWrapperMLX,
)
from vllm_metal.v1.lora.layers import MLXLinearWithLoRA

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


def test_switch_is_off_by_default(monkeypatch) -> None:
    from vllm_metal import envs

    monkeypatch.delenv("VLLM_METAL_QWEN4_FAST_DECODE", raising=False)
    monkeypatch.delenv("VLLM_METAL_QWEN4_FAST_DECODE_CHECK", raising=False)
    assert envs.VLLM_METAL_QWEN4_FAST_DECODE is False
    assert envs.VLLM_METAL_QWEN4_FAST_DECODE_CHECK is False


def _assert_close(got: mx.array, want: mx.array, steps: float) -> None:
    want32 = np.array(want.astype(mx.float32))
    got32 = np.array(got.astype(mx.float32)).reshape(want32.shape)
    np.testing.assert_allclose(
        got32, want32, rtol=0, atol=steps * BF16_STEP * float(np.abs(want32).max())
    )


@pytest.fixture(scope="module")
def layer():
    return _small_quantized_model().language_model.model.layers[0]


def _run_residual(
    residual: qwen4_fast._Residual, tier: str, x: mx.array, inject=None
) -> tuple:
    linears = qwen4_fast._residual_linears(residual.module)
    if tier == "fused":
        return residual.fused(x, inject)
    if inject is not None:
        x = residual.inject(inject[0], x, inject[1])
    return (*residual.glue(x, linears, qwen4_fast._lora_parts(linears)), x)


@pytest.mark.parametrize("rows", [1, 5])
@pytest.mark.parametrize("tier", ["glue", "fused"])
@pytest.mark.parametrize("inject", [False, True])
def test_gated_residual_matches_reference(layer, rows, tier, inject) -> None:
    """With ``inject`` the residual first adds the previous branch's injection
    to its input and returns that sum as the new hidden state."""
    module = layer.attn_hyper_connection
    residual = qwen4_fast._Residual(module, module.hc_norm.eps)
    assert residual.fused is not None
    mx.random.seed(rows)
    x = (2 * mx.random.normal((rows, 1, 1024))).astype(mx.bfloat16)
    pending = None
    want_hidden = x
    if inject:
        branch = mx.random.normal((rows, 1, 256)).astype(mx.bfloat16)
        logits = mx.random.normal((rows, 4)).astype(mx.bfloat16)
        pending = (branch, logits)
        gate = 2 * mx.sigmoid(logits / 4)
        want_hidden = x + (branch[..., None, :] * gate[:, None, :, None]).reshape(
            x.shape
        )
    want_mixed, _, want_gate = module(want_hidden)

    mixed, inj, hidden = _run_residual(residual, tier, x, pending)

    _assert_close(hidden, want_hidden, steps=1)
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


@pytest.mark.parametrize("rows", [1, 3])
def test_head_layer_call_matches_the_layer(rows) -> None:
    """The MTP head's decoder layer on the fast blocks matches its own call.

    A full-attention layer with its own (non-paged) cache: a context chunk,
    then ``rows`` new tokens of the same request.
    """
    lm = _small_quantized_model().language_model
    index = next(i for i, layer in enumerate(lm.model.layers) if not layer.is_linear)
    decoder_layer = lm.model.layers[index]
    width = lm.args.hc_count * lm.args.hidden_size
    context = mx.random.normal((1, 8, width)).astype(mx.bfloat16)
    new = mx.random.normal((1, rows, width)).astype(mx.bfloat16)
    ids = mx.zeros((1, 8 + rows), dtype=mx.int32)

    def run(fast: bool) -> mx.array:
        cache = lm.make_cache()[index]
        positions = mx.arange(8)[None]
        decoder_layer(context, ids[:, :8], None, cache, positions)
        positions = (8 + mx.arange(rows))[None]
        mask = "causal" if rows > 1 else None
        if not fast:
            return decoder_layer(new, ids[:, 8:], mask, cache, positions)
        qwen4_fast.set_enabled(True)
        try:
            out = qwen4_fast.head_layer_call(decoder_layer, new, mask, cache, positions)
        finally:
            qwen4_fast.set_enabled(False)
        assert out is not None
        return out

    _assert_close(run(True), run(False), 8)


def _gdn_step_reference(inner, projected, conv_state, recurrent_state):
    """One GDN decode step in float32 MLX ops, the order of mlx-vlm's layer."""
    kd, vd = inner.key_dim, inner.value_dim
    hk, hv = inner.num_k_heads, inner.num_v_heads
    dk, dv = inner.head_k_dim, inner.head_v_dim
    rows = projected.shape[0]
    conv_dim = 2 * kd + vd
    p = projected.astype(mx.float32)
    mixed = p[:, :conv_dim]
    z = p[:, conv_dim : conv_dim + vd]
    b = p[:, conv_dim + vd : conv_dim + vd + hv]
    a = p[:, conv_dim + vd + hv :]
    window = mx.concatenate([conv_state.astype(mx.float32), mixed[:, None]], axis=1)
    weight = inner.conv1d.weight.astype(mx.float32)[:, :, 0].T
    conv = nn.silu(mx.sum(window * weight[None], axis=1))
    q = conv[:, :kd].reshape(rows, hk, dk)
    k = conv[:, kd : 2 * kd].reshape(rows, hk, dk)
    v = conv[:, 2 * kd :].reshape(rows, hv, dv)
    q = q * mx.rsqrt(mx.sum(q * q, axis=-1, keepdims=True) + 1e-6) * dk**-0.5
    k = k * mx.rsqrt(mx.sum(k * k, axis=-1, keepdims=True) + 1e-6)
    repeat = hv // hk
    q, k = mx.repeat(q, repeat, axis=1), mx.repeat(k, repeat, axis=1)
    g = mx.exp(
        -mx.exp(inner.A_log.astype(mx.float32))
        * nn.softplus(a + inner.dt_bias.astype(mx.float32))
    )
    beta = mx.sigmoid(b)
    state = recurrent_state.astype(mx.float32) * g[..., None, None]
    kv_mem = mx.sum(state * k[:, :, None, :], axis=-1)
    delta = (v - kv_mem) * beta[..., None]
    state = state + delta[..., None] * k[:, :, None, :]
    y = mx.sum(state * q[:, :, None, :], axis=-1)
    y = y * mx.rsqrt(mx.mean(y * y, axis=-1, keepdims=True) + inner.norm.eps)
    y = y * inner.norm.weight.astype(mx.float32)
    out = (y * mx.sigmoid(z.reshape(rows, hv, dv))).reshape(rows, vd)
    new_conv = window[:, 1:]
    return out, new_conv, state


@pytest.mark.parametrize("rows", [1, 3])
def test_gdn_step_kernel_matches_reference(rows) -> None:
    """The single GDN decode kernel: conv with state, q/k L2 norm, decay and
    rate, recurrent update and gated RMS norm, plus both state updates, read
    from state pools at arbitrary slots."""
    gdn = next(
        layer.linear_attn
        for layer in _small_quantized_model().language_model.model.layers
        if layer.is_linear
    )
    plan = qwen4_fast._GDNPlan(gdn)
    hk, hv, dk, dv, kd, vd, conv, width = plan.dims
    ks = gdn.conv_kernel_size
    mx.random.seed(40 + rows)
    projected = mx.random.normal((1, rows, width)).astype(mx.bfloat16)
    conv_pool = mx.random.normal((6, ks - 1, conv)).astype(mx.bfloat16)
    rec_pool = 0.3 * mx.random.normal((6, hv, dv, dk))
    slots = mx.array([4, 1, 3][:rows], dtype=mx.int32)

    out, conv_rows, rec_rows = plan.step(
        inputs=[
            projected,
            conv_pool,
            gdn.conv1d.weight,
            slots,
            rec_pool,
            slots,
            gdn.A_log,
            gdn.dt_bias,
            gdn.norm.weight,
        ],
        template=[("T", mx.bfloat16), ("CT", mx.bfloat16), ("RT", mx.float32)],
        grid=(32, 32, rows * hv),
        threadgroup=(32, 32, 1),
        output_shapes=[(1, rows, vd), (rows, ks - 1, conv), (rows, hv, dv, dk)],
        output_dtypes=[mx.bfloat16, mx.bfloat16, mx.float32],
    )

    want_out, want_conv, want_state = _gdn_step_reference(
        gdn, projected[0], conv_pool[slots], rec_pool[slots]
    )
    _assert_close(out[0], want_out, steps=4)
    np.testing.assert_array_equal(
        np.array(conv_rows.astype(mx.float32)), np.array(want_conv)
    )
    _assert_close(rec_rows, want_state, steps=2)


ADAPTER_EVERYWHERE, ADAPTER_SHARED_EXPERT = 11, 12


def _wrap_with_adapters(
    layer, punica=None, *, both_everywhere: bool = False, scale: float = 0.3
) -> PunicaWrapperMLX:
    """Wrap every linear of ``layer`` as a served model has them.

    One adapter has weights on every linear, the other only on the shared
    expert, like the production adapters, which leave the residuals alone.
    """
    if punica is None:
        punica = PunicaWrapperMLX(
            max_num_batched_tokens=16, max_batches=16, max_loras=2
        )
        mx.random.seed(21)

    def wrap(path: str, module: nn.Module) -> None:
        for name, child in list(module.children().items()):
            if not isinstance(child, nn.Module):
                continue
            child_path = f"{path}.{name}"
            if isinstance(child, nn.QuantizedLinear):
                wrapped = MLXQuantizedLinearWithLoRA(child, 2, 4, mx.bfloat16)
            elif type(child) is nn.Linear:
                wrapped = MLXLinearWithLoRA(child, 2, 4, mx.bfloat16)
            else:
                wrap(child_path, child)
                continue
            wrapped.set_mapping(punica)
            targeted = both_everywhere or "shared_expert." in child_path
            slots = [0] + ([1] if targeted else [])
            for slot in slots:
                wrapped.set_lora(
                    slot,
                    scale * mx.random.normal((4, wrapped.input_size)),
                    scale * mx.random.normal((wrapped.output_size, 4)),
                )
            module[name] = wrapped

    wrap("layer", layer)
    return punica


def _use_adapters(punica: PunicaWrapperMLX, rows: tuple[int, ...]) -> None:
    punica.update_metadata(
        LoRAMapping(index_mapping=rows, prompt_mapping=rows),
        lora_index_to_id=[ADAPTER_EVERYWHERE, ADAPTER_SHARED_EXPERT],
    )


@pytest.mark.parametrize(
    ("rows", "residual_fused", "moe_fused"),
    [
        ((0, 0, 0), True, True),
        ((ADAPTER_SHARED_EXPERT, 0, ADAPTER_SHARED_EXPERT), True, True),
        ((ADAPTER_SHARED_EXPERT, ADAPTER_SHARED_EXPERT, 0), True, True),
        ((ADAPTER_SHARED_EXPERT,), True, True),
        (
            (ADAPTER_EVERYWHERE, 0, ADAPTER_SHARED_EXPERT, ADAPTER_EVERYWHERE),
            False,
            False,
        ),
        ((ADAPTER_EVERYWHERE,), False, False),
    ],
)
def test_blocks_add_each_rows_adapter(rows, residual_fused, moe_fused) -> None:
    """Rows of one step may use different adapters or none: a block leaves
    its fused tier exactly when one of the step's adapters has weights on a
    matrix its kernels cannot add a delta to, and either way matches the
    wrapped reference modules. The MoE kernels take the shared expert's
    deltas; an adapter on the router sends the block to MLX's matmuls."""
    layer = _small_quantized_model().language_model.model.layers[0]
    punica = _wrap_with_adapters(layer)
    _use_adapters(punica, rows)
    module = layer.attn_hyper_connection
    residual = qwen4_fast._Residual(module, module.hc_norm.eps)
    moe = qwen4_fast._MoE(layer.mlp, 4)
    assert residual.fused is not None and moe.fused
    mx.random.seed(31)
    hyper = (2 * mx.random.normal((len(rows), 1, 1024))).astype(mx.bfloat16)
    x = mx.random.normal((len(rows), 1, 256)).astype(mx.bfloat16)
    inj = mx.random.normal((len(rows), 4)).astype(mx.bfloat16)

    linears = qwen4_fast._residual_linears(module)
    assert qwen4_fast._lora_parts((*linears, module.input_mix_weight_up)) != (
        residual_fused
    )
    shared = layer.mlp.shared_expert
    assert qwen4_fast._lora_parts((shared.gate_proj, shared.down_proj)) != (
        rows == (0, 0, 0)
    )
    assert (
        qwen4_fast._lora_parts((layer.mlp.gate, layer.mlp.shared_expert_gate))
        != moe_fused
    )
    want_mixed, _, want_gate = module(hyper)
    mixed, got_inj, _ = residual(hyper)
    _assert_close(mixed, want_mixed, steps=2)
    _assert_close(2 * mx.sigmoid(got_inj.astype(mx.float32) / 4), want_gate, steps=2)

    gate = 2 * mx.sigmoid(inj / 4)
    want = hyper + (layer.mlp(x)[..., None, :] * gate[:, None, :, None]).reshape(
        hyper.shape
    )
    _assert_close(moe(x, hyper, inj), want, steps=3)
    if len(rows) > 1 and rows[0] != rows[1]:
        # The adapter did change its rows, and only those.
        _use_adapters(punica, (0,) * len(rows))
        plain = np.array(layer.mlp(x).astype(mx.float32))
        _use_adapters(punica, rows)
        with_adapter = np.array(layer.mlp(x).astype(mx.float32))
        assert not np.allclose(plain[0], with_adapter[0], atol=1e-3)
        np.testing.assert_array_equal(plain[1], with_adapter[1])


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
    return runtime, reference.language_model, paged_lm


REQUEST_ADAPTERS = {"a": ADAPTER_EVERYWHERE, "b": 0, "c": ADAPTER_SHARED_EXPERT}


def _route_gdn_adapters(runtime, paged_lm) -> None:
    """Wrap the GDN projections and give each request its adapter per step."""
    punica = None
    for decoder_layer in paged_lm.model.layers:
        if decoder_layer.is_linear:
            punica = _wrap_with_adapters(
                decoder_layer.linear_attn._inner,
                punica,
                both_everywhere=True,
                scale=0.1,
            )
    populate = runtime.populate_step_context

    def populate_with_adapters(*, req_ids, ctx, **kwargs):
        counts = np.diff(ctx.cu_seqlens)
        _use_adapters(
            punica,
            tuple(
                REQUEST_ADAPTERS[req]
                for req, count in zip(req_ids, counts, strict=True)
                for _ in range(count)
            ),
        )
        return populate(req_ids=req_ids, ctx=ctx, **kwargs)

    runtime.populate_step_context = populate_with_adapters


def _decode_logits(
    fast: bool, *, check_plans: bool = True, gdn_adapters: bool = False
) -> list[np.ndarray]:
    with pytest.MonkeyPatch.context() as patch:
        if fast:
            patch.setenv("VLLM_METAL_QWEN4_FAST_DECODE", "1")
        runtime, reference_lm, paged_lm = _paged_models()
    if gdn_adapters:
        _route_gdn_adapters(runtime, paged_lm)
    assert qwen4_fast.enabled() == fast
    layer_class = type(paged_lm.model.layers[0])
    assert getattr(layer_class, "_q4_fast", False) == fast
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
                assert plan.attn_residual.fused is not None
                assert plan.moe.fused
                if decoder_layer.is_linear:
                    gdn = decoder_layer.linear_attn.__dict__["_q4_fast_gdn"]
                    assert isinstance(gdn, qwen4_fast._GDNPlan)
                else:
                    assert (plan.attention is not None) == qwen4_fast._fuse_attention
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


def test_fused_attention_matches_the_paged_attention_path(monkeypatch) -> None:
    """The full-attention layer's merged projection and its norm/RoPE/gate
    kernel give the logits of the paged SDPA path within a few bfloat16 steps,
    on dense and sparse (past the indexer budget) decode rows alike."""
    monkeypatch.setattr(qwen4_fast, "_fuse_attention", False)
    want = _decode_logits(fast=True)
    monkeypatch.setattr(qwen4_fast, "_fuse_attention", True)
    got = _decode_logits(fast=True)
    for want_logits, got_logits in zip(want, got, strict=True):
        scale = float(np.abs(want_logits).max())
        np.testing.assert_allclose(got_logits, want_logits, rtol=0, atol=0.02 * scale)
    for want_logits, got_logits in zip(want[:5], got[:5], strict=True):
        np.testing.assert_array_equal(got_logits, want_logits)


def test_gdn_decode_adds_each_rows_adapter() -> None:
    """Adapter deltas on the GDN projections, a different adapter or none per
    request: the fast GDN step adds them on the right slice of its merged
    projection and on the output projection, as the reference path does."""
    plain = _decode_logits(fast=False)
    want = _decode_logits(fast=False, gdn_adapters=True)
    got = _decode_logits(fast=True, gdn_adapters=True)
    for want_logits, got_logits in zip(want, got, strict=True):
        scale = float(np.abs(want_logits).max())
        np.testing.assert_allclose(got_logits, want_logits, rtol=0, atol=0.1 * scale)
    # The adapters matter: without them the rows that use one give logits
    # further away than the bound above.
    changed = [
        float(np.abs(w - p).max() / np.abs(p).max())
        for w, p in zip(want[5:], plain[5:], strict=True)
    ]
    assert sum(change > 0.1 for change in changed) >= 4, changed


def test_verify_steps_with_partial_accepts_match_plain_decoding() -> None:
    """Verify steps on the fast path (per-depth GDN states, acceptance picks
    the accepted depth) give the same kept rows as the reference verify path
    and as plain decoding of the accepted stream, within bfloat16 noise; a
    wrong state after a partial accept moves the logits far past that.
    """

    def run(fast: bool):
        with pytest.MonkeyPatch.context() as patch:
            if fast:
                patch.setenv("VLLM_METAL_QWEN4_FAST_DECODE", "1")
            runtime, reference_lm, paged_lm = _paged_models()
        try:
            before = dict(qwen4_fast._counts) if fast else {}
            results = run_verify_schedule(reference_lm, paged_lm, runtime)
            if fast:
                assert qwen4_fast._counts.get("fast GDN verify", 0) > before.get(
                    "fast GDN verify", 0
                )
            return results
        finally:
            qwen4_fast.set_enabled(False)

    slow, fast = run(False), run(True)
    for req, (got, want) in fast.items():
        scale = float(np.abs(want).max())
        np.testing.assert_allclose(got, want, rtol=0, atol=0.1 * scale, err_msg=req)
        np.testing.assert_allclose(
            got, slow[req][0], rtol=0, atol=0.1 * scale, err_msg=req
        )

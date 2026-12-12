# SPDX-License-Identifier: Apache-2.0
"""Qwen4 fast decode path (opt-in, ``VLLM_METAL_QWEN4_FAST_DECODE``).

A decode step of Qwen4 is bound by the number of kernel launches, not by
weight reads: the reference forward issues roughly 100 small launches per
layer. This module replaces the per-layer glue of decode-only steps with

- one quantized matmul per group of projections that read the same input
  (their packed weights are concatenated once, row-wise, which is exact), and
- a few ``mx.fast.metal_kernel`` kernels for the pointwise and reduction work
  in between (norms, stream mixing, routing, expert combination).

The kernels round as the reference does where that is cheap, but they are not
bit-identical to it; outputs differ by about as much as the reference differs
between batch sizes. Every step that is not a plain decode-only step, and
every layer whose weights do not have the expected layout, takes the
reference path.
"""

from __future__ import annotations

from typing import Any

import mlx.core as mx
import mlx.nn as nn

from vllm_metal.attention.patching import find_layers
from vllm_metal.v1.lora.layers import _LoRALinearBase

_enabled = False


def set_enabled(value: bool) -> None:
    """Switch the fast path on or off for installed models (tools, tests)."""
    global _enabled
    _enabled = bool(value)


def enabled() -> bool:
    return _enabled


_SIGMOID = """
inline float q4_sig(float x) {
    float y = 1.0f / (1.0f + metal::precise::exp(metal::abs(x)));
    return (x < 0.0f) ? y : 1.0f - y;
}
"""

_kernels: dict[str, Any] = {}


def _kernel(name: str, inputs: list[str], outputs: list[str], source: str) -> Any:
    kernel = _kernels.get(name)
    if kernel is None:
        kernel = _kernels[name] = mx.fast.metal_kernel(
            name=name,
            input_names=inputs,
            output_names=outputs,
            source=source,
            header=_SIGMOID + _UNPACK8,
        )
    return kernel


# RMS norm over each stream of H channels, times (1 + weight). One SIMD group
# of 32 threads per stream: a thread that walked a whole stream alone would
# take ten times longer than the matmul that waits on it.
_GROUP_NORM = """
    uint t = thread_position_in_grid.x;
    uint stream = thread_position_in_grid.y;
    uint base = stream * H + t * (H / 32);
    float s = 0.0f;
    for (uint j = 0; j < H / 32; j++) { float v = float(x[base + j]); s += v * v; }
    s = simd_sum(s);
    float scale = metal::precise::rsqrt(s / float(H) + EPS);
    uint wbase = (stream % C) * H + t * (H / 32);
    for (uint j = 0; j < H / 32; j++) {
        o[base + j] = T(float(x[base + j]) * scale * (1.0f + float(w[wbase + j])));
    }
"""

# mean over streams of sigmoid(projected) * normed.
_STREAM_MIX = """
    uint i = thread_position_in_grid.x;
    uint b = i / H;
    uint c = i % H;
    float s = 0.0f;
    for (uint g = 0; g < C; g++) {
        uint p = b * D + g * H + c;
        T m = T(q4_sig(float(u[p])));
        T v = T(float(m) * float(n[p]));
        s = float(T(s + float(v)));
    }
    o[i] = T(s / float(C));
"""

# x + branch * 2 * sigmoid(inj / C), the branch broadcast over streams.
_INJECT = """
    uint i = thread_position_in_grid.x;
    uint b = i / D;
    uint g = (i % D) / H;
    uint c = i % H;
    T gate = T(2.0f * float(T(q4_sig(float(T(float(inj[b * C + g]) / float(C)))))));
    T prod = T(float(br[b * H + c]) * float(gate));
    o[i] = T(float(x[i]) + float(prod));
"""

# The K largest of E router logits, by descending value. One thread per
# logit ranks itself: a single thread scanning for all K would hold up the
# gather that waits on the result.
_ROUTE = """
    uint i = thread_position_in_grid.x;
    uint b = i / E;
    uint e = i % E;
    float v = float(l[i]);
    uint rank = 0;
    for (uint j = 0; j < E; j++) {
        float u = float(l[b * E + j]);
        rank += uint((u > v) || (u == v && j < e));
    }
    if (rank < K) {
        inds[b * K + rank] = e;
        picked[b * K + rank] = v;
    }
"""

# silu(gate) * up for rows laid out as [gate (I) | up (I)].
_SWIGLU = """
    uint i = thread_position_in_grid.x;
    uint r = i / I;
    uint j = i % I;
    float g = float(gu[r * 2 * I + j]);
    T a = T(g * float(T(q4_sig(g))));
    o[i] = T(float(a) * float(gu[r * 2 * I + I + j]));
"""

# branch = sum_k score_k * routed_k + sigmoid(shared_gate) * shared, then
# inject. score = softmax over the picked logits, which equals the full
# softmax renormalized over the picked experts.
_MOE_INJECT = """
    uint i = thread_position_in_grid.x;
    uint b = i / D;
    uint g = (i % D) / H;
    uint c = i % H;
    float w[K];
    float total = 0.0f;
    for (uint k = 0; k < K; k++) {
        w[k] = metal::precise::exp(picked[b * K + k] - picked[b * K]);
        total += w[k];
    }
    float s = 0.0f;
    for (uint k = 0; k < K; k++) {
        T v = T(float(y[(b * K + k) * H + c]) * float(T(w[k] / total)));
        s = float(T(s + float(v)));
    }
    T sh = T(float(T(q4_sig(float(sg[b])))) * float(shared[b * H + c]));
    T branch = T(s + float(sh));
    T gate = T(2.0f * float(T(q4_sig(float(T(float(inj[b * C + g]) / float(C)))))));
    T prod = T(float(branch) * float(gate));
    o[i] = T(float(x[i]) + float(prod));
"""


# GDN decode: L2-normalized q and k, v, the decay g and the update rate beta
# from the conv output [q | k | v] and the merged projection row.
_GDN_PREP = """
    uint i = thread_position_in_grid.x;
    uint r = i / CONV;
    uint c = i % CONV;
    if (c < 2 * KD) {
        uint base = r * CONV + (c / DK) * DK;
        float s = 0.0f;
        for (uint j = 0; j < DK; j++) { float u = float(cv[base + j]); s += u * u; }
        float y = float(cv[i]) * metal::precise::rsqrt(s + 1e-6f);
        if (c < KD) { q[r * KD + c] = T(y * QSCALE); }
        else { k[r * KD + c - KD] = T(y); }
    } else {
        v[r * VD + c - 2 * KD] = cv[i];
    }
    if (c < HV) {
        T shifted = T(float(p[r * P + AOFF + c]) + float(dt[c]));
        float a = float(shifted);
        T sp = T(metal::max(a, 0.0f)
            + metal::precise::log(1.0f + metal::precise::exp(-metal::abs(a))));
        g[r * HV + c] = metal::precise::exp(
            -metal::precise::exp(float(alog[c])) * float(sp));
        beta[r * HV + c] = T(q4_sig(float(p[r * P + BOFF + c])));
    }
"""

# GDN decode: per-head RMS norm of the recurrent output, gated by sigmoid(z).
_GDN_OUT = """
    uint i = thread_position_in_grid.x;
    uint r = i / VD;
    uint c = i % VD;
    uint base = r * VD + (c / DV) * DV;
    float s = 0.0f;
    for (uint j = 0; j < DV; j++) { float u = float(y[base + j]); s += u * u; }
    T n = T(float(y[i]) * metal::precise::rsqrt(s / float(DV) + EPS)
        * float(w[c % DV]));
    o[i] = T(float(n) * q4_sig(float(p[r * P + ZOFF + c])));
"""


# 8-bit affine weights: four values per packed word.
_UNPACK8 = """
inline float4 q4_unpack8(uint word) {
    return float4(float(word & 0xffu), float((word >> 8) & 0xffu),
                  float((word >> 16) & 0xffu), float(word >> 24));
}
"""

# Gated residual, first half: the merged [down | inject] matrix (8-bit
# affine) times the normalized streams, then silu(down / C) or the raw
# injection logit. One threadgroup of 256 threads per four output rows; each
# thread takes D/256 inputs, loaded four at a time and shared by the four
# rows, and the SIMD groups' partial sums meet in threadgroup memory. MLX's
# quantized matmul walks all K = C*H inputs of a row in a few threads, which
# for this small, wide matrix costs several times the kernel-launch floor.
_RESIDUAL_DOWN = """
    threadgroup float part[8][4];
    uint t = thread_position_in_grid.x;
    uint n = thread_position_in_grid.y;
    uint b = n / NB;
    uint r0 = (n % NB) * 4;
    uint lo = t * (D / 256);
    const device vec<T, 4>* x4 = (const device vec<T, 4>*)(x + b * D + lo);
    float sq[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float sx = 0.0f;
    for (uint j = 0; j < D / 1024; j++) {
        float4 xv = float4(x4[j]);
        sx += xv.x + xv.y + xv.z + xv.w;
        for (uint k = 0; k < 4; k++) {
            uint r = metal::min(r0 + k, R - 1);
            sq[k] += metal::dot(q4_unpack8(w[(size_t(r) * D + lo) / 4 + j]), xv);
        }
    }
    uint gi = lo / GS;
    for (uint k = 0; k < 4; k++) {
        uint r = metal::min(r0 + k, R - 1);
        float acc = simd_sum(
            float(ws[r * (D / GS) + gi]) * sq[k] + float(wb[r * (D / GS) + gi]) * sx);
        if (t % 32 == 0) part[t / 32][k] = acc;
    }
    threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    uint r = r0 + t;
    if (t < 4 && r < R) {
        float total = 0.0f;
        for (uint g = 0; g < 8; g++) total += part[g][t];
        if (r < RANK) {
            T d = T(float(T(total)) / float(C));
            act[b * RANK + r] = T(float(d) * float(T(q4_sig(float(d)))));
        } else {
            inj[b * (R - RANK) + r - RANK] = T(total);
        }
    }
"""

# Gated residual, second half, one SIMD group per four output channels: the
# up projection's C rows for each channel (8-bit affine), then the stream mix.
_RESIDUAL_UP_MIX = """
    uint t = thread_position_in_grid.x;
    uint n = thread_position_in_grid.y;
    uint b = n / (H / 4);
    uint c0 = (n % (H / 4)) * 4;
    uint lo = t * (RANK / 32);
    float4 a[RANK / 128];
    float sa[RANK / 128];
    const device vec<T, 4>* a4 = (const device vec<T, 4>*)(act + b * RANK + lo);
    for (uint j = 0; j < RANK / 128; j++) {
        a[j] = float4(a4[j]);
        sa[j] = a[j].x + a[j].y + a[j].z + a[j].w;
    }
    float u[C];
    for (uint ch = 0; ch < 4; ch++) {
        for (uint g = 0; g < C; g++) {
            uint row = g * H + c0 + ch;
            float acc = 0.0f;
            for (uint j = 0; j < RANK / 128; j++) {
                uint word = w[(size_t(row) * RANK + lo) / 4 + j];
                uint gi = row * (RANK / GS) + (lo + 4 * j) / GS;
                acc += float(ws[gi]) * metal::dot(q4_unpack8(word), a[j])
                    + float(wb[gi]) * sa[j];
            }
            acc = simd_sum(acc);
            if (t == ch) u[g] = acc;
        }
    }
    if (t < 4) {
        uint c = c0 + t;
        float s = 0.0f;
        for (uint g = 0; g < C; g++) {
            T m = T(q4_sig(float(T(u[g]))));
            T v = T(float(m) * float(x[b * D + g * H + c]));
            s = float(T(s + float(v)));
        }
        o[b * H + c] = T(s / float(C));
    }
"""


def _base(module: Any) -> Any:
    return module.base_layer if isinstance(module, _LoRALinearBase) else module


def _mergeable(*modules: Any) -> bool:
    """Whether affine quantized linears can share one packed matrix."""
    first = _base(modules[0])
    for module in modules:
        base = _base(module)
        if (
            not isinstance(base, nn.QuantizedLinear)
            or getattr(base, "mode", "affine") != "affine"
            or "bias" in base
            or (base.bits, base.group_size) != (first.bits, first.group_size)
            or base.scales.shape[1] != first.scales.shape[1]
        ):
            return False
    return True


class _MergedLinear:
    """Several affine quantized linears over one input as a single matmul."""

    def __init__(self, *modules: Any) -> None:
        bases = [_base(module) for module in modules]
        self.weight, self.scales, self.biases = (
            mx.concatenate([base[key] for base in bases], axis=0)
            for key in ("weight", "scales", "biases")
        )
        mx.eval(self.weight, self.scales, self.biases)
        self.group_size = bases[0].group_size
        self.bits = bases[0].bits
        self.sources = tuple(id(base.weight) for base in bases)
        bounds = [0]
        for base in bases:
            bounds.append(bounds[-1] + base.scales.shape[0])
        self.bounds = tuple(bounds)

    def stale(self, *modules: Any) -> bool:
        return self.sources != tuple(id(_base(m).weight) for m in modules)

    def __call__(self, x: mx.array) -> mx.array:
        return mx.quantized_matmul(
            x,
            self.weight,
            self.scales,
            self.biases,
            transpose=True,
            group_size=self.group_size,
            bits=self.bits,
        )


def _lora_parts(modules: tuple[Any, ...]) -> bool:
    """Whether any of the linears carries an adapter delta on this step."""
    for module in modules:
        if isinstance(module, _LoRALinearBase):
            wrapper = module.punica_wrapper
            if wrapper is not None and not wrapper.no_lora:
                return True
    return False


def _with_lora(
    merged: _MergedLinear, modules: tuple[Any, ...], x: mx.array, y: mx.array
) -> mx.array:
    """Add each wrapped linear's adapter delta on its slice of ``y``."""
    parts = []
    for module, start, end in zip(
        modules, merged.bounds, merged.bounds[1:], strict=True
    ):
        part = y[..., start:end]
        if isinstance(module, _LoRALinearBase):
            part = module.add_lora(x, part)
        parts.append(part)
    return mx.concatenate(parts, axis=-1)


class _GatedResidual:
    """Stream norm, low-rank stream mixing and the injection logits."""

    def __init__(self, module: Any, eps: float) -> None:
        self.module = module
        self.hc_count = module.hc_count
        self.hidden = module.hidden_size
        self.has_inject = "block_inject_weight" in module
        linears = [module.input_mix_weight_down]
        if self.has_inject:
            linears.append(module.block_inject_weight)
        self.merged = _MergedLinear(*linears)
        self.rank = self.merged.bounds[1]
        c, h = self.hc_count, self.hidden
        consts = f"const uint H = {h}; const uint C = {c}; const uint D = {c * h};"
        self.norm = _kernel(
            f"q4_group_norm_{c}_{h}",
            ["x", "w"],
            ["o"],
            consts + f"const float EPS = {float(eps)!r}f;" + _GROUP_NORM,
        )
        self.mix = _kernel(
            f"q4_stream_mix_{c}_{h}", ["u", "n"], ["o"], consts + _STREAM_MIX
        )
        self.activate = mx.compile(lambda p: nn.silu(p / c))

    @staticmethod
    def supported(module: Any) -> bool:
        linears = [module.input_mix_weight_down]
        if "block_inject_weight" in module:
            linears.append(module.block_inject_weight)
        return (
            _mergeable(*linears)
            and isinstance(module.input_mix_weight_up, nn.QuantizedLinear)
            and module.hidden_size % 32 == 0
        )

    def __call__(self, x: mx.array) -> tuple[mx.array, mx.array | None]:
        rows = x.shape[0]
        template = [("T", x.dtype)]
        d = self.hc_count * self.hidden
        normed = self.norm(
            inputs=[x, self.module.hc_norm.weight],
            template=template,
            grid=(32, rows * self.hc_count, 1),
            threadgroup=(32, 1, 1),
            output_shapes=[(rows, 1, d)],
            output_dtypes=[x.dtype],
        )[0]
        projected = self.merged(normed)
        up = self.module.input_mix_weight_up(self.activate(projected[..., : self.rank]))
        mixed = self.mix(
            inputs=[up, normed],
            template=template,
            grid=(rows * self.hidden, 1, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[(rows, 1, self.hidden)],
            output_dtypes=[x.dtype],
        )[0]
        return mixed, (projected[..., self.rank :] if self.has_inject else None)


class _FusedResidual:
    """Gated residual in three kernels, two of which do their own 8-bit matmuls."""

    def __init__(self, module: Any, eps: float) -> None:
        self.module = module
        c, h = module.hc_count, module.hidden_size
        self.hc_count, self.hidden = c, h
        down = module.input_mix_weight_down
        self.has_inject = "block_inject_weight" in module
        linears = [down] + ([module.block_inject_weight] if self.has_inject else [])
        self.merged = _MergedLinear(*linears)
        self.rank = self.merged.bounds[1]
        self.out_rows = self.merged.bounds[-1]
        self.row_blocks = -(-self.out_rows // 4)
        gs = down.group_size
        consts = (
            f"const uint H = {h}; const uint C = {c}; const uint D = {c * h}; "
            f"const uint R = {self.out_rows}; const uint RANK = {self.rank}; "
            f"const uint NB = {self.row_blocks}; const uint GS = {gs};"
        )
        tag = f"{c}_{h}_{self.rank}_{self.out_rows}_{gs}"
        self.norm = _kernel(
            f"q4_group_norm_{c}_{h}",
            ["x", "w"],
            ["o"],
            consts + f"const float EPS = {float(eps)!r}f;" + _GROUP_NORM,
        )
        self.down = _kernel(
            f"q4_residual_down_{tag}",
            ["x", "w", "ws", "wb"],
            ["act", "inj"],
            consts + _RESIDUAL_DOWN,
        )
        up_gs = module.input_mix_weight_up.group_size
        self.up_mix = _kernel(
            f"q4_residual_up_mix_{c}_{h}_{self.rank}_{up_gs}",
            ["act", "w", "ws", "wb", "x"],
            ["o"],
            consts.replace(f"const uint GS = {gs};", f"const uint GS = {up_gs};")
            + _RESIDUAL_UP_MIX,
        )

    @staticmethod
    def supported(module: Any) -> bool:
        down, up = module.input_mix_weight_down, module.input_mix_weight_up
        linears = [down, up]
        if "block_inject_weight" in module:
            linears.append(module.block_inject_weight)
        if any(
            type(m) is not nn.QuantizedLinear
            or m.bits != 8
            or getattr(m, "mode", "affine") != "affine"
            or "bias" in m
            for m in linears
        ):
            return False
        c, h = module.hc_count, module.hidden_size
        d, rank = c * h, down.weight.shape[0]
        return (
            _mergeable(*(m for m in linears if m is not up))
            and h % 32 == 0
            and d % 32 == 0
            and d % 1024 == 0
            and down.group_size % (d // 256) == 0
            and down.scales.shape[1] * down.group_size == d
            and rank % 128 == 0
            and up.group_size % 4 == 0
            and rank % up.group_size == 0
            and up.scales.shape == (d, rank // up.group_size)
        )

    def __call__(self, x: mx.array) -> tuple[mx.array, mx.array | None]:
        rows = x.shape[0]
        dtype = x.dtype
        template = [("T", dtype)]
        module = self.module
        merged = self.merged
        num_inject = self.out_rows - self.rank
        normed = self.norm(
            inputs=[x, module.hc_norm.weight],
            template=template,
            grid=(32, rows * self.hc_count, 1),
            threadgroup=(32, 1, 1),
            output_shapes=[(rows, self.hc_count * self.hidden)],
            output_dtypes=[dtype],
        )[0]
        act, inj = self.down(
            inputs=[normed, merged.weight, merged.scales, merged.biases],
            template=template,
            grid=(256, rows * self.row_blocks, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[(rows, self.rank), (rows, max(num_inject, 1))],
            output_dtypes=[dtype, dtype],
        )
        up = module.input_mix_weight_up
        mixed = self.up_mix(
            inputs=[act, up.weight, up.scales, up.biases, normed],
            template=template,
            grid=(32, rows * self.hidden // 4, 1),
            threadgroup=(32, 1, 1),
            output_shapes=[(rows, 1, self.hidden)],
            output_dtypes=[dtype],
        )[0]
        return mixed, (inj if self.has_inject else None)


def _residual(module: Any, eps: float) -> Any:
    cls = _FusedResidual if _FusedResidual.supported(module) else _GatedResidual
    return cls(module, eps)


class _Inject:
    def __init__(self, hc_count: int, hidden: int) -> None:
        self.kernel = _kernel(
            f"q4_stream_inject_{hc_count}_{hidden}",
            ["br", "x", "inj"],
            ["o"],
            f"const uint H = {hidden}; const uint C = {hc_count}; "
            f"const uint D = {hc_count * hidden};" + _INJECT,
        )

    def __call__(self, branch: mx.array, x: mx.array, inj: mx.array) -> mx.array:
        return self.kernel(
            inputs=[branch, x, inj],
            template=[("T", x.dtype)],
            grid=(x.size, 1, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[x.shape],
            output_dtypes=[x.dtype],
        )[0]


class _MoE:
    """Router, routed experts and the shared expert of one decode step."""

    def __init__(self, module: Any, hc_count: int) -> None:
        self.module = module
        switch = module.switch_mlp
        self.top_k = module.top_k
        self.num_experts = module.num_experts
        self.hidden = switch.gate_proj.input_dims
        self.inter = switch.gate_proj.output_dims
        self.hc_count = hc_count
        gate, up = switch.gate_proj, switch.up_proj
        self.gate_up = tuple(
            mx.concatenate([gate[key], up[key]], axis=1)
            for key in ("weight", "scales", "biases")
        )
        mx.eval(*self.gate_up)
        self.switch_quant = (gate.group_size, gate.bits)
        shared = module.shared_expert
        self.shared_modules = (shared.gate_proj, shared.up_proj)
        self.shared_gate_up = _MergedLinear(*self.shared_modules)
        self.shared_inter = self.shared_gate_up.bounds[1]
        k, e, h, c = self.top_k, self.num_experts, self.hidden, hc_count
        self.route = _kernel(
            f"q4_route_{e}_{k}",
            ["l"],
            ["inds", "picked"],
            f"const uint E = {e}; const uint K = {k};" + _ROUTE,
        )
        self.swiglu = {
            width: _kernel(
                f"q4_swiglu_{width}", ["gu"], ["o"], f"const uint I = {width};" + _SWIGLU
            )
            for width in {self.inter, self.shared_inter}
        }
        self.combine = _kernel(
            f"q4_moe_inject_{k}_{c}_{h}",
            ["y", "picked", "shared", "sg", "x", "inj"],
            ["o"],
            f"const uint K = {k}; const uint H = {h}; const uint C = {c}; "
            f"const uint D = {c * h};" + _MOE_INJECT,
        )

    @staticmethod
    def supported(module: Any) -> bool:
        switch = getattr(module, "switch_mlp", None)
        projections = [
            getattr(switch, name, None) for name in ("gate_proj", "up_proj", "down_proj")
        ]
        if any(
            type(p).__name__ != "QuantizedSwitchLinear"
            or getattr(p, "mode", "affine") != "affine"
            or "bias" in p
            for p in projections
        ):
            return False
        gate, up, _ = projections
        shared = module.shared_expert
        return (
            (gate.bits, gate.group_size) == (up.bits, up.group_size)
            and _mergeable(shared.gate_proj, shared.up_proj)
            and isinstance(_base(shared.down_proj), nn.QuantizedLinear)
            and isinstance(_base(module.shared_expert_gate), nn.QuantizedLinear)
            and module.shared_expert_gate.weight.shape[0] == 1
            and not module.training
            and bool(module.norm_topk_prob)
        )

    def __call__(self, x: mx.array, hyper: mx.array, inj: mx.array) -> mx.array:
        """Return ``hyper`` with the MoE branch of ``x`` injected."""
        module = self.module
        rows = x.shape[0]
        dtype = x.dtype
        template = [("T", dtype)]
        k = self.top_k
        inds, picked = self.route(
            inputs=[module.gate(x)],
            template=template,
            grid=(rows * self.num_experts, 1, 1),
            threadgroup=(self.num_experts, 1, 1),
            output_shapes=[(rows, 1, k), (rows, k)],
            output_dtypes=[mx.uint32, mx.float32],
        )
        group_size, bits = self.switch_quant
        gate_up = mx.gather_qmm(
            x[:, :, None, None, :],
            *self.gate_up,
            rhs_indices=inds,
            transpose=True,
            group_size=group_size,
            bits=bits,
        )
        activated = self.swiglu[self.inter](
            inputs=[gate_up],
            template=template,
            grid=(rows * k * self.inter, 1, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[(rows, 1, k, 1, self.inter)],
            output_dtypes=[dtype],
        )[0]
        routed = module.switch_mlp.down_proj(activated, inds)

        shared_gate_up = self.shared_gate_up(x)
        shared_modules = (module.shared_expert.gate_proj, module.shared_expert.up_proj)
        if _lora_parts(shared_modules):
            shared_gate_up = _with_lora(
                self.shared_gate_up, shared_modules, x, shared_gate_up
            )
        shared = module.shared_expert.down_proj(
            self.swiglu[self.shared_inter](
                inputs=[shared_gate_up],
                template=template,
                grid=(rows * self.shared_inter, 1, 1),
                threadgroup=(256, 1, 1),
                output_shapes=[(rows, 1, self.shared_inter)],
                output_dtypes=[dtype],
            )[0]
        )
        return self.combine(
            inputs=[routed, picked, shared, module.shared_expert_gate(x), hyper, inj],
            template=template,
            grid=(hyper.size, 1, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[hyper.shape],
            output_dtypes=[dtype],
        )[0]


class _GDNPlan:
    """Fast decode step of one paged GDN layer."""

    def __init__(self, inner: Any) -> None:
        self.linears = ("in_proj_qkv", "in_proj_z", "in_proj_b", "in_proj_a")
        self.merged = _MergedLinear(*(inner[name] for name in self.linears))
        hk, hv = inner.num_k_heads, inner.num_v_heads
        dk, dv = inner.head_k_dim, inner.head_v_dim
        kd, vd = inner.key_dim, inner.value_dim
        _, z_off, b_off, a_off, width = self.merged.bounds
        conv = z_off
        self.dims = (hk, hv, dk, dv, kd, vd, conv, width)
        consts = (
            f"const uint CONV = {conv}; const uint KD = {kd}; const uint VD = {vd}; "
            f"const uint DK = {dk}; const uint DV = {dv}; const uint HV = {hv}; "
            f"const uint P = {width}; const uint ZOFF = {z_off}; "
            f"const uint BOFF = {b_off}; const uint AOFF = {a_off}; "
            f"const float QSCALE = {float(dk) ** -0.5!r}f; "
            f"const float EPS = {float(inner.norm.eps)!r}f;"
        )
        tag = f"{conv}_{kd}_{vd}_{dk}_{dv}_{hv}_{width}"
        self.prep = _kernel(
            f"q4_gdn_prep_{tag}",
            ["cv", "p", "alog", "dt"],
            ["q", "k", "v", "g", "beta"],
            consts + _GDN_PREP,
        )
        self.out = _kernel(
            f"q4_gdn_out_{tag}", ["y", "p", "w"], ["o"], consts + _GDN_OUT
        )

    @staticmethod
    def supported(wrapper: Any) -> bool:
        inner = wrapper._inner
        names = ("in_proj_qkv", "in_proj_z", "in_proj_b", "in_proj_a")
        return (
            all(name in inner for name in names)
            and _mergeable(*(inner[name] for name in names))
            and getattr(inner.norm, "activation", None) == "sigmoid"
            and inner.key_dim * 2 + inner.value_dim == inner.conv_dim
            and inner.head_k_dim % 32 == 0
            and inner.head_k_dim <= 256
            and inner.num_v_heads <= inner.conv_dim
            and wrapper._lazy_kernels_enabled()
        )


def gdn_decode(wrapper: Any, x: mx.array, ctx: Any) -> mx.array | None:
    """Decode-only step of a paged GDN layer, or None for the reference path."""
    plan: _GDNPlan | None = wrapper.__dict__.get("_q4_fast_plan")
    if plan is None or not _enabled or x.dtype not in (mx.bfloat16, mx.float16):
        return None
    batch_rows = x.shape[0] > 1
    rows = x.shape[0] * x.shape[1]
    cu_seqlens = ctx.cu_seqlens
    if (
        cu_seqlens is None
        or len(cu_seqlens) - 1 != rows
        or ctx.num_decode_requests != rows
        or cu_seqlens[-1] != rows
    ):
        return None
    inner = wrapper._inner
    modules = tuple(inner[name] for name in plan.linears)
    if plan.merged.stale(*modules):
        return None
    x = x.reshape(1, rows, -1)
    state = wrapper._prepare_gdn_forward_state(x, ctx)
    hk, hv, dk, dv, kd, vd, conv, width = plan.dims
    projected = plan.merged(x)
    if _lora_parts(modules):
        projected = _with_lora(plan.merged, modules, x, projected)
    state_cache, cache_idx = wrapper._gdn_state_cache, wrapper._gdn_cache_idx
    conv_out = wrapper._gdn_lazy.try_conv_decode(
        projected[..., :conv], inner, state_cache, cache_idx, state.slot_ids
    )
    if conv_out is None:
        raise RuntimeError("Qwen4 fast decode: GDN conv decode kernel refused the step")
    dtype = x.dtype
    template = [("T", dtype)]
    q, k, v, g, beta = plan.prep(
        inputs=[conv_out, projected, inner.A_log, inner.dt_bias],
        template=template,
        grid=(rows * conv, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[
            (1, rows, hk, dk),
            (1, rows, hk, dk),
            (1, rows, hv, dv),
            (1, rows, hv),
            (1, rows, hv),
        ],
        output_dtypes=[dtype, dtype, dtype, mx.float32, dtype],
    )
    from vllm_metal.attention.impls.gdn_lazy import GDNRecurrentDecodeRequest

    y = wrapper._gdn_lazy.try_recurrent_decode(
        GDNRecurrentDecodeRequest(
            q=q,
            k=k,
            v=v,
            g=g,
            beta=beta,
            state_cache=state_cache,
            cache_idx=cache_idx,
            slot_ids=state.slot_ids,
            output_dtype=dtype,
            threadgroup_dv=wrapper._recurrent_decode_threadgroup_dv(),
        )
    )
    if y is None:
        raise RuntimeError(
            "Qwen4 fast decode: GDN recurrent decode kernel refused the step"
        )
    gated = plan.out(
        inputs=[y, projected, inner.norm.weight],
        template=template,
        grid=(rows * vd, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(1, rows, vd)],
        output_dtypes=[dtype],
    )[0]
    output = inner.out_proj(gated)
    if batch_rows:
        output = output.reshape(rows, 1, -1)
    return output


class _LayerPlan:
    """Fast-path state of one decoder layer, built at its first decode step."""

    def __init__(self, layer: Any, eps: float) -> None:
        attn_hc, mlp_hc = layer.attn_hyper_connection, layer.mlp_hyper_connection
        self.attn_residual = _residual(attn_hc, eps)
        self.mlp_residual = _residual(mlp_hc, eps)
        self.inject = _Inject(attn_hc.hc_count, attn_hc.hidden_size)
        self.moe = _MoE(layer.mlp, attn_hc.hc_count)

    @staticmethod
    def supported(layer: Any) -> bool:
        return (
            _GatedResidual.supported(layer.attn_hyper_connection)
            and _GatedResidual.supported(layer.mlp_hyper_connection)
            and _MoE.supported(layer.mlp)
        )


def _layer_plan(layer: Any) -> _LayerPlan | None:
    plan = layer.__dict__.get("_q4_fast_plan", False)
    if plan is False:
        eps = layer.attn_hyper_connection.hc_norm.eps
        plan = _LayerPlan(layer, eps) if _LayerPlan.supported(layer) else None
        object.__setattr__(layer, "_q4_fast_plan", plan)
    return plan


def fast_layer_call(
    layer: Any,
    reference_call: Any,
    hidden_states: mx.array,
    input_ids: mx.array,
    mask: Any,
    cache: Any,
    position_ids: Any,
) -> mx.array:
    """One decoder layer of a decode-only step: rows of shape ``(N, 1, C*H)``."""
    plan = (
        _layer_plan(layer)
        if _enabled
        and hidden_states.ndim == 3
        and hidden_states.shape[1] == 1
        and hidden_states.dtype in (mx.bfloat16, mx.float16)
        else None
    )
    if plan is None:
        return reference_call(layer, hidden_states, input_ids, mask, cache, position_ids)
    if "ple" in layer:
        hidden_states = hidden_states + layer.ple(hidden_states, input_ids, cache, mask)
    mixed, inj = plan.attn_residual(hidden_states)
    if layer.is_linear:
        branch = layer.linear_attn(mixed, mask=mask, cache=cache)
    else:
        branch = layer.self_attn(
            mixed, mask=mask, cache=cache, position_ids=position_ids
        )
    hidden_states = plan.inject(branch, hidden_states, inj)
    mixed, inj = plan.mlp_residual(hidden_states)
    return plan.moe(mixed, hidden_states, inj)


def install(model: Any) -> int:
    """Route the decoder layers' decode-only calls through the fast path.

    The layers keep their class's parameters and attribute names; only the
    call is replaced, and it defers to the reference call for anything but a
    decode-only step.
    """
    from mlx_vlm.models.qwen4_exp.language import Qwen4ExpDecoderLayer

    from vllm_metal.attention.impls.linear import GDNPagedAttentionWrapper

    installed = 0
    for layer in find_layers(model):
        cls = type(layer)
        if getattr(cls, "_q4_fast", False):
            installed += 1
        elif isinstance(layer, Qwen4ExpDecoderLayer):
            layer.__class__ = _fast_layer_class(cls)
            installed += 1
        gdn = getattr(layer, "linear_attn", None)
        if isinstance(gdn, GDNPagedAttentionWrapper) and _GDNPlan.supported(gdn):
            object.__setattr__(gdn, "_q4_fast_plan", _GDNPlan(gdn._inner))
    return installed


_fast_classes: dict[type, type] = {}


def _fast_layer_class(cls: type) -> type:
    fast = _fast_classes.get(cls)
    if fast is None:
        reference_call = cls.__call__

        def __call__(  # noqa: N807
            self: Any,
            hidden_states: mx.array,
            input_ids: mx.array,
            mask: Any,
            cache: Any,
            position_ids: Any,
        ) -> mx.array:
            return fast_layer_call(
                self, reference_call, hidden_states, input_ids, mask, cache, position_ids
            )

        fast = _fast_classes[cls] = type(
            cls.__name__, (cls,), {"__call__": __call__, "_q4_fast": True}
        )
    return fast

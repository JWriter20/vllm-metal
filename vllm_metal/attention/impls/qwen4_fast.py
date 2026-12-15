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

from itertools import pairwise
from typing import Any

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from vllm.logger import init_logger

from vllm_metal.attention.patching import find_layers
from vllm_metal.v1.lora.layers import _LoRALinearBase

logger = init_logger(__name__)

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

# Row limit of the fused MoE tier. MLX gathered matmuls sort the routes of
# a batch by expert and should win for large batches; up to 16 rows they do not.
_MOE_FUSED_MAX_ROWS = 64

# Submit the decode graph to the GPU every this many layers (measured on
# Qwen4-35B-A3B, 1 row: 8.9 ms per step at once, 7.2 ms every 2 layers).
_SUBMIT_EVERY = 2

# Full-attention layers prepare Q, K, V, the output gate and the indexer key
# in one merged matmul and one kernel (tests switch it off to compare).
_fuse_attention = True


def _kernel(name: str, inputs: list[str], outputs: list[str], source: str) -> Any:
    kernel = _kernels.get(name)
    if kernel is None:
        kernel = _kernels[name] = mx.fast.metal_kernel(
            name=name,
            input_names=inputs,
            output_names=outputs,
            source=source,
            header=_SIGMOID + _UNPACK8 + _UNPACK4,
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


# GDN decode step in one kernel, one threadgroup of 32 SIMD groups per (row,
# value head): the causal conv (with SiLU) of the head's q, k and v channels
# and its compact state update, L2-normalized q and k, the decay g and rate
# beta, the recurrent update (each SIMD group owns DV/32 value columns, its
# 32 lanes the DK key channels), and the gated per-head RMS norm of the
# output. Each step rounds as the separate kernels do. q and k channels are
# shared by HV/HK value heads; the first of them writes their conv state.
_GDN_STEP = """
    threadgroup float qkv[2 * DK + DV];
    threadgroup float ys[DV];
    uint lane = thread_position_in_threadgroup.x;
    uint sg = thread_position_in_threadgroup.y;
    uint li = sg * 32 + lane;
    uint n = thread_position_in_grid.z;
    uint r = n / HV;
    uint hv = n % HV;
    uint hk = hv / (HV / HK);
    if (li < 2 * DK + DV) {
        uint which = li / DK;
        uint j = li % DK;
        uint c = (which == 0) ? hk * DK + j
            : (which == 1) ? KD + hk * DK + j : 2 * KD + hv * DV + (li - 2 * DK);
        size_t cbase = size_t(cslot[r]) * cst_strides[0] + c;
        float inp = float(p[r * P + c]);
        float acc = 0.0f;
        for (uint t = 0; t < KS - 1; t++) {
            acc += float(cst[cbase + t * CONV]) * float(cw[c * KS + t]);
        }
        acc += inp * float(cw[c * KS + KS - 1]);
        T conv = static_cast<T>(acc);
        auto tail = 1 / (1 + metal::precise::exp(metal::abs(conv)));
        T sgm = (conv < 0) ? tail : 1 - tail;
        T y = conv * sgm;
        qkv[li] = float(y);
        if (which == 2 || hv % (HV / HK) == 0) {
            uint obase = r * (KS - 1) * CONV + c;
            for (uint t = 0; t + 1 < KS - 1; t++) {
                cout[obase + t * CONV] = cst[cbase + (t + 1) * CONV];
            }
            cout[obase + (KS - 2) * CONV] = static_cast<CT>(inp);
        }
    }
    threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    constexpr uint NPT = DK / 32;
    float qv[NPT], kv[NPT];
    float sq = 0.0f, sk = 0.0f;
    for (uint i = 0; i < NPT; i++) {
        qv[i] = qkv[lane * NPT + i];
        kv[i] = qkv[DK + lane * NPT + i];
        sq += qv[i] * qv[i];
        sk += kv[i] * kv[i];
    }
    float qs = metal::precise::rsqrt(simd_sum(sq) + 1e-6f);
    float ks = metal::precise::rsqrt(simd_sum(sk) + 1e-6f);
    for (uint i = 0; i < NPT; i++) {
        qv[i] = float(T(qv[i] * qs * QSCALE));
        kv[i] = float(T(kv[i] * ks));
    }
    T shifted = T(float(p[r * P + AOFF + hv]) + float(dt[hv]));
    float a = float(shifted);
    T sp = T(metal::max(a, 0.0f)
        + metal::precise::log(1.0f + metal::precise::exp(-metal::abs(a))));
    float g = metal::precise::exp(-metal::precise::exp(float(alog[hv])) * float(sp));
    float beta = float(T(q4_sig(float(p[r * P + BOFF + hv]))));
    size_t sbase = size_t(rslot[r]) * rst_strides[0];
    for (uint m = 0; m < DV / 32; m++) {
        uint dv = sg * (DV / 32) + m;
        size_t at = sbase + size_t(hv * DV + dv) * DK + lane * NPT;
        float st[NPT];
        float kv_mem = 0.0f;
        for (uint i = 0; i < NPT; i++) {
            st[i] = float(rst[at + i]) * g;
            kv_mem += st[i] * kv[i];
        }
        kv_mem = simd_sum(kv_mem);
        float delta = (qkv[2 * DK + dv] - kv_mem) * beta;
        float out = 0.0f;
        size_t oat = (size_t(r * HV + hv) * DV + dv) * DK + lane * NPT;
        for (uint i = 0; i < NPT; i++) {
            st[i] += kv[i] * delta;
            out += st[i] * qv[i];
            rout[oat + i] = static_cast<RT>(st[i]);
        }
        out = simd_sum(out);
        if (lane == 0) ys[dv] = float(T(out));
    }
    threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    if (sg < DV / 32) {
        float ss = 0.0f;
        for (uint i = 0; i < DV / 32; i++) {
            float u = ys[lane * (DV / 32) + i];
            ss += u * u;
        }
        ss = simd_sum(ss);
        uint c = sg * 32 + lane;
        T nrm = T(ys[c] * metal::precise::rsqrt(ss / float(DV) + EPS) * float(nw[c]));
        o[r * VD + hv * DV + c] = T(float(nrm) * q4_sig(float(p[r * P + ZOFF + hv * DV + c])));
    }
"""


# 8-bit affine weights: four values per packed word.
_UNPACK8 = """
inline float4 q4_unpack8(uint word) {
    return float4(float(word & 0xffu), float((word >> 8) & 0xffu),
                  float((word >> 16) & 0xffu), float(word >> 24));
}
"""

# Gated residual, first half: the stream norm, then the merged [down |
# inject] matrix (8-bit affine) times the normalized streams, then
# silu(down / C) or the raw injection logit. One threadgroup of 256 threads
# per four output rows; each thread takes D/256 inputs, loaded four at a time
# and shared by the four rows, and the SIMD groups' partial sums meet in
# threadgroup memory. MLX's quantized matmul walks all K = C*H inputs of a row
# in a few threads, which for this small, wide matrix costs several times the
# kernel-launch floor. Every threadgroup reads the whole input, so each one
# computes the norm itself; the first writes the per-stream scales for the
# second half. With INJECT the input is first x + branch * 2 * sigmoid(inj /
# C), the previous branch's injection, and the first threadgroup also writes
# that sum out as the new hidden state.
_RESIDUAL_DOWN = """
    threadgroup float part[8][4];
    threadgroup float sums[8];
    uint t = thread_position_in_grid.x;
    uint n = thread_position_in_grid.y;
    uint b = n / NB;
    uint r0 = (n % NB) * 4;
    uint lo = t * (D / 256);
    uint g = lo / H;
    const device vec<T, 4>* x4 = (const device vec<T, 4>*)(x + b * D + lo);
    float4 xv[D / 1024];
#if INJECT
    T gate = T(2.0f * float(T(q4_sig(float(T(float(pinj[b * C + g]) / float(C)))))));
    const device vec<T, 4>* br4 = (const device vec<T, 4>*)(br + b * H + lo % H);
#endif
    float ss = 0.0f;
    for (uint j = 0; j < D / 1024; j++) {
        float4 v = float4(x4[j]);
#if INJECT
        v = float4(vec<T, 4>(v + float4(vec<T, 4>(float4(br4[j]) * float(gate)))));
        if (n % NB == 0) {
            ((device vec<T, 4>*)(hout + b * D + lo))[j] = vec<T, 4>(v);
        }
#endif
        xv[j] = v;
        ss += metal::dot(v, v);
    }
    ss = simd_sum(ss);
    if (t % 32 == 0) sums[t / 32] = ss;
    threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    float total_ss = 0.0f;
    for (uint k = 0; k < SPS; k++) total_ss += sums[g * SPS + k];
    float scale = metal::precise::rsqrt(total_ss / float(H) + EPS);
    if (n % NB == 0 && t % (32 * SPS) == 0) scales[b * C + g] = scale;
    const device vec<T, 4>* nw4 = (const device vec<T, 4>*)(nw + lo);
    float sq[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float sx = 0.0f;
    for (uint j = 0; j < D / 1024; j++) {
        float4 xn = float4(vec<T, 4>(xv[j] * scale * (1.0f + float4(nw4[j]))));
        sx += xn.x + xn.y + xn.z + xn.w;
        for (uint k = 0; k < 4; k++) {
            uint r = metal::min(r0 + k, R - 1);
            sq[k] += metal::dot(q4_unpack8(w[(size_t(r) * D + lo) / 4 + j]), xn);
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
        for (uint q = 0; q < 8; q++) total += part[q][t];
        if (r < RANK) {
            T d = T(float(T(total)) / float(C));
            act[b * RANK + r] = T(float(d) * float(T(q4_sig(float(d)))));
        } else {
            inj[b * (R - RANK) + r - RANK] = T(total);
        }
    }
"""

# Gated residual, second half, one SIMD group per four output channels: the
# up projection's C rows for each channel (8-bit affine), then the stream mix
# with the normalized input, recomputed from the hidden state and the scales.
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
            uint p = g * H + c;
            T xn = T(float(x[b * D + p]) * scales[b * C + g] * (1.0f + float(nw[p])));
            T m = T(q4_sig(float(T(u[g]))));
            T v = T(float(m) * float(xn));
            s = float(T(s + float(v)));
        }
        o[b * H + c] = T(s / float(C));
    }
"""


# Router: a dense E x H matrix in the activation dtype, four rows per SIMD
# group, each thread taking H/32 inputs.
_ROUTER = """
    uint t = thread_position_in_grid.x;
    uint n = thread_position_in_grid.y;
    uint b = n / (E / 4);
    uint r0 = (n % (E / 4)) * 4;
    uint lo = t * (H / 32);
    const device vec<T, 4>* x4 = (const device vec<T, 4>*)(x + b * H + lo);
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (uint j = 0; j < H / 128; j++) {
        float4 xv = float4(x4[j]);
        for (uint k = 0; k < 4; k++) {
            const device vec<T, 4>* w4 =
                (const device vec<T, 4>*)(w + size_t(r0 + k) * H + lo);
            acc[k] += metal::dot(float4(w4[j]), xv);
        }
    }
    for (uint k = 0; k < 4; k++) {
        float total = simd_sum(acc[k]);
        if (t == k) l[b * E + r0 + k] = T(total);
    }
"""

# Shared expert, first half: silu(gate) * up from the merged [gate | up]
# matrix (8-bit affine), two channels per SIMD group, and in the last block
# the one-row shared-expert gate logit.
_SHARED_ACT = """
    uint t = thread_position_in_grid.x;
    uint n = thread_position_in_grid.y;
    uint b = n / (I / 2 + 1);
    uint blk = n % (I / 2 + 1);
    uint lo = t * (H / 32);
    const device vec<T, 4>* x4 = (const device vec<T, 4>*)(x + b * H + lo);
    if (blk == I / 2) {
        float sq = 0.0f;
        float sx = 0.0f;
        for (uint j = 0; j < H / 128; j++) {
            float4 xv = float4(x4[j]);
            sx += xv.x + xv.y + xv.z + xv.w;
            sq += metal::dot(q4_unpack8(gw[lo / 4 + j]), xv);
        }
        float total = simd_sum(float(gs[lo / GGS]) * sq + float(gb[lo / GGS]) * sx);
        if (t == 0) sg[b] = T(total);
        return;
    }
    float sq[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float sx = 0.0f;
    uint rows[4] = {2 * blk, 2 * blk + 1, I + 2 * blk, I + 2 * blk + 1};
    for (uint j = 0; j < H / 128; j++) {
        float4 xv = float4(x4[j]);
        sx += xv.x + xv.y + xv.z + xv.w;
        for (uint k = 0; k < 4; k++) {
            sq[k] += metal::dot(q4_unpack8(w[(size_t(rows[k]) * H + lo) / 4 + j]), xv);
        }
    }
    float out[4];
    for (uint k = 0; k < 4; k++) {
        uint gi = rows[k] * (H / GS) + lo / GS;
        out[k] = simd_sum(float(ws[gi]) * sq[k] + float(wb[gi]) * sx);
    }
    if (t < 2) {
        float g = float(GU_DELTA(T(out[t]), b * 2 * I + 2 * blk + t));
        T a = T(g * float(T(q4_sig(g))));
        T u = GU_DELTA(T(out[2 + t]), b * 2 * I + I + 2 * blk + t);
        act[b * I + 2 * blk + t] = T(float(a) * float(u));
    }
"""

# 4-bit affine weights: eight values per packed word, low nibble first.
_UNPACK4 = """
inline float4 q4_unpack4(uint word) {
    return float4(float(word & 0xfu), float((word >> 4) & 0xfu),
                  float((word >> 8) & 0xfu), float((word >> 12) & 0xfu));
}
"""

# Routed experts, first half: silu(gate) * up for each picked expert (4-bit
# affine), two channels per SIMD group. MLX's gathered matmul is
# latency-bound at decode sizes; this runs the same reads in more threads.
_EXPERT_ACT = """
    uint t = thread_position_in_grid.x;
    uint n = thread_position_in_grid.y;
    uint blk = n % (I / 2);
    uint bk = n / (I / 2);
    uint b = bk / K;
    size_t e = inds[bk];
    uint lo = t * (H / 32);
    const device vec<T, 4>* x4 = (const device vec<T, 4>*)(x + b * H + lo);
    float sq[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float sx = 0.0f;
    for (uint j = 0; j < H / 256; j++) {
        float4 x0 = float4(x4[2 * j]);
        float4 x1 = float4(x4[2 * j + 1]);
        sx += x0.x + x0.y + x0.z + x0.w + x1.x + x1.y + x1.z + x1.w;
        for (uint k = 0; k < 4; k++) {
            size_t at = ((e * I + 2 * blk + (k & 1)) * H + lo) / 8 + j;
            uint word = (k < 2) ? gw[at] : uw[at];
            sq[k] += metal::dot(q4_unpack4(word), x0)
                + metal::dot(q4_unpack4(word >> 16), x1);
        }
    }
    float out[4];
    for (uint k = 0; k < 4; k++) {
        size_t gi = (e * I + 2 * blk + (k & 1)) * (H / GS) + lo / GS;
        float scale = (k < 2) ? float(gs[gi]) : float(us[gi]);
        float bias = (k < 2) ? float(gb[gi]) : float(ub[gi]);
        out[k] = simd_sum(scale * sq[k] + bias * sx);
    }
    if (t < 2) {
        float g = float(T(out[t]));
        T a = T(g * float(T(q4_sig(g))));
        act[bk * I + 2 * blk + t] = T(float(a) * float(T(out[2 + t])));
    }
"""

# MoE output and injection, one SIMD group per four channels: each picked
# expert's down projection (4-bit affine) weighted by its score, the shared
# expert's down projection (8-bit affine) and gate, and the injection.
_MOE_OUT = """
    uint t = thread_position_in_grid.x;
    uint n = thread_position_in_grid.y;
    uint b = n / (H / 4);
    uint c0 = (n % (H / 4)) * 4;
    uint ch_mine = t / C;
    float wk[K];
    float total = 0.0f;
    for (uint k = 0; k < K; k++) {
        wk[k] = metal::precise::exp(picked[b * K + k] - picked[b * K]);
        total += wk[k];
    }
    float s = 0.0f;
    uint lo = t * (I / 32);
    for (uint k = 0; k < K; k++) {
        size_t e = inds[b * K + k];
        const device vec<T, 4>* a4 =
            (const device vec<T, 4>*)(eact + (b * K + k) * I + lo);
        float4 a[I / 128];
        float sa = 0.0f;
        for (uint j = 0; j < I / 128; j++) {
            a[j] = float4(a4[j]);
            sa += a[j].x + a[j].y + a[j].z + a[j].w;
        }
        for (uint ch = 0; ch < 4; ch++) {
            size_t row = e * H + c0 + ch;
            float sq = 0.0f;
            for (uint j = 0; j < I / 256; j++) {
                uint word = dw[(row * I + lo) / 8 + j];
                sq += metal::dot(q4_unpack4(word), a[2 * j])
                    + metal::dot(q4_unpack4(word >> 16), a[2 * j + 1]);
            }
            size_t gi = row * (I / DGS) + lo / DGS;
            float y = simd_sum(float(ds[gi]) * sq + float(db[gi]) * sa);
            if (ch == ch_mine) {
                T v = T(float(T(y)) * float(T(wk[k] / total)));
                s = float(T(s + float(v)));
            }
        }
    }
    lo = t * (SI / 32);
    const device vec<T, 4>* a4 = (const device vec<T, 4>*)(sact + b * SI + lo);
    float4 a[SI / 128];
    float sa = 0.0f;
    for (uint j = 0; j < SI / 128; j++) {
        a[j] = float4(a4[j]);
        sa += a[j].x + a[j].y + a[j].z + a[j].w;
    }
    float shared = 0.0f;
    for (uint ch = 0; ch < 4; ch++) {
        uint row = c0 + ch;
        float sq = 0.0f;
        for (uint j = 0; j < SI / 128; j++) {
            sq += metal::dot(q4_unpack8(w[(size_t(row) * SI + lo) / 4 + j]), a[j]);
        }
        uint gi = row * (SI / GS) + lo / GS;
        float y = simd_sum(float(ws[gi]) * sq + float(wb[gi]) * sa);
        if (ch == ch_mine) shared = y;
    }
    if (t < 4 * C) {
        uint c = c0 + ch_mine;
        uint g = t % C;
        T sd = DOWN_DELTA(T(shared), b * H + c);
        T sh = T(float(T(q4_sig(float(sg[b])))) * float(sd));
        T branch = T(s + float(sh));
        T gate = T(2.0f * float(T(q4_sig(float(T(float(inj[b * C + g]) / float(C)))))));
        T prod = T(float(branch) * float(gate));
        o[b * D + g * H + c] = T(float(x[b * D + g * H + c]) + float(prod));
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
        self.lora = _MergedLoRA(modules, self.bounds)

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
    """Whether any of the linears carries an adapter delta on this step.

    Every linear of a served model is wrapped once adapters are enabled, but
    an adapter holds weights only for the modules it targets: a wrapped module
    whose rank is zero for each of the step's adapters adds nothing.
    """
    for module in modules:
        if isinstance(module, _LoRALinearBase):
            wrapper = module.punica_wrapper
            if wrapper is None or wrapper.no_lora:
                continue
            slots = getattr(wrapper, "active_slots", None)
            if slots is None:
                return True
            ranks = module._lora_ranks
            for slot in slots:
                if ranks[slot]:
                    return True
    return False


class _MergedLoRA:
    """Adapter weights of several linears over one input, stacked per slot.

    Slot ``s`` holds each wrapped module's first ``rank`` rows of A one after
    another, and B block-diagonally at the module's output columns, so one
    shrink and one expand matmul give the delta of the whole merged output.
    Rebuilt when any module's slots change.
    """

    def __init__(self, modules: tuple[Any, ...], bounds: tuple[int, ...]) -> None:
        self.parts = tuple(
            (module, start, end)
            for module, start, end in zip(modules, bounds[:-1], bounds[1:], strict=True)
            if isinstance(module, _LoRALinearBase)
        )
        self.out = bounds[-1]
        self.key: tuple[int, ...] | None = None

    def _build(self) -> None:
        first = self.parts[0][0]
        slots, _, width = first.lora_a_stacked.shape
        dtype = first.lora_a_stacked.dtype
        total = sum(module.max_lora_rank for module, _, _ in self.parts)
        a = mx.zeros((slots, total, width), dtype)
        b = mx.zeros((slots, self.out, total), dtype)
        ranks = [0] * slots
        for slot in range(slots):
            used = 0
            for module, start, end in self.parts:
                rank = module._lora_ranks[slot]
                if rank:
                    a[slot, used : used + rank] = module.lora_a_stacked[slot, :rank]
                    b[slot, start:end, used : used + rank] = module.lora_b_stacked[
                        slot, :, :rank
                    ]
                    used += rank
            ranks[slot] = used
        mx.eval(a, b)
        self.a, self.b, self.ranks = a, b, ranks

    def delta(self, x: mx.array) -> mx.array | None:
        """The step's delta for the merged output of ``x`` (rows, in), or None."""
        if not self.parts:
            return None
        wrapper = self.parts[0][0].punica_wrapper
        if wrapper is None or wrapper.no_lora:
            return None
        key = tuple(module._lora_version for module, _, _ in self.parts)
        if key != self.key:
            self._build()
            self.key = key
        return wrapper.lora_delta(x, self.a, self.b, self.ranks)


def _with_lora(lora: _MergedLoRA, x: mx.array, y: mx.array) -> mx.array:
    """``y``, the merged base output for ``x``, plus the step's adapter delta."""
    delta = lora.delta(x.reshape(-1, x.shape[-1]))
    if delta is None:
        return y
    return y + delta.astype(y.dtype).reshape(y.shape)


def _residual_linears(module: Any) -> tuple[Any, ...]:
    linears = [module.input_mix_weight_down]
    if "block_inject_weight" in module:
        linears.append(module.block_inject_weight)
    return tuple(linears)


class _GatedResidual:
    """Stream norm, low-rank stream mixing and the injection logits.

    Keeps MLX's matmuls, so adapter deltas can be added, and fuses the rest.
    """

    def __init__(self, module: Any, eps: float) -> None:
        self.module = module
        self.hc_count = module.hc_count
        self.hidden = module.hidden_size
        self.has_inject = "block_inject_weight" in module
        self.merged = _MergedLinear(*_residual_linears(module))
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
        return (
            _mergeable(*_residual_linears(module))
            and isinstance(_base(module.input_mix_weight_up), nn.QuantizedLinear)
            and module.hidden_size % 32 == 0
        )

    def __call__(
        self, x: mx.array, linears: tuple[Any, ...], lora: bool
    ) -> tuple[mx.array, mx.array | None]:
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
        if lora:
            projected = _with_lora(self.merged.lora, normed, projected)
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
    """Gated residual in two kernels that do their own 8-bit matmuls.

    ``inject`` folds the previous branch's injection into the first kernel.
    """

    def __init__(self, module: Any, eps: float, merged: _MergedLinear) -> None:
        self.module = module
        c, h = module.hc_count, module.hidden_size
        self.hc_count, self.hidden = c, h
        down = _base(module.input_mix_weight_down)
        self.has_inject = "block_inject_weight" in module
        self.merged = merged
        self.rank = self.merged.bounds[1]
        self.out_rows = self.merged.bounds[-1]
        self.row_blocks = -(-self.out_rows // 4)
        gs = down.group_size
        consts = (
            f"const uint H = {h}; const uint C = {c}; const uint D = {c * h}; "
            f"const uint R = {self.out_rows}; const uint RANK = {self.rank}; "
            f"const uint NB = {self.row_blocks}; const uint GS = {gs}; "
            f"const uint SPS = {256 // c // 32}; const float EPS = {float(eps)!r}f;"
        )
        eps_tag = repr(float(eps)).replace("-", "m").replace(".", "p")
        tag = f"{c}_{h}_{self.rank}_{self.out_rows}_{gs}_{eps_tag}"
        self.down = [
            _kernel(
                f"q4_residual_down_{tag}",
                ["x", "nw", "w", "ws", "wb"],
                ["act", "inj", "scales"],
                consts + "\n#define INJECT 0\n" + _RESIDUAL_DOWN,
            ),
            _kernel(
                f"q4_residual_inject_down_{tag}",
                ["x", "br", "pinj", "nw", "w", "ws", "wb"],
                ["act", "inj", "scales", "hout"],
                consts + "\n#define INJECT 1\n" + _RESIDUAL_DOWN,
            ),
        ]
        up_gs = _base(module.input_mix_weight_up).group_size
        self.up_mix = _kernel(
            f"q4_residual_up_mix_{c}_{h}_{self.rank}_{up_gs}",
            ["act", "w", "ws", "wb", "x", "scales", "nw"],
            ["o"],
            consts.replace(f"const uint GS = {gs};", f"const uint GS = {up_gs};")
            + _RESIDUAL_UP_MIX,
        )

    @staticmethod
    def supported(module: Any) -> bool:
        down, up = (
            _base(module.input_mix_weight_down),
            _base(module.input_mix_weight_up),
        )
        linears = [down, up]
        if "block_inject_weight" in module:
            linears.append(_base(module.block_inject_weight))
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
            and 256 % c == 0
            and (256 // c) % 32 == 0
            and h % (d // 256) == 0
            and down.scales.shape[1] * down.group_size == d
            and rank % 128 == 0
            and up.group_size % 4 == 0
            and rank % up.group_size == 0
            and up.scales.shape == (d, rank // up.group_size)
        )

    def __call__(
        self,
        x: mx.array,
        inject: tuple[mx.array, mx.array] | None = None,
    ) -> tuple[mx.array, mx.array | None, mx.array]:
        """``(mixed, injection logits, hidden state)`` for the rows of ``x``.

        With ``inject = (branch, logits)`` the hidden state is ``x`` plus that
        branch's injection, as ``_Inject`` computes it.
        """
        rows = x.shape[0]
        dtype = x.dtype
        template = [("T", dtype)]
        module = self.module
        merged = self.merged
        num_inject = self.out_rows - self.rank
        weights = [module.hc_norm.weight, merged.weight, merged.scales, merged.biases]
        shapes = [(rows, self.rank), (rows, max(num_inject, 1)), (rows, self.hc_count)]
        dtypes = [dtype, dtype, mx.float32]
        if inject is None:
            act, inj, scales = self.down[0](
                inputs=[x, *weights],
                template=template,
                grid=(256, rows * self.row_blocks, 1),
                threadgroup=(256, 1, 1),
                output_shapes=shapes,
                output_dtypes=dtypes,
            )
        else:
            act, inj, scales, x = self.down[1](
                inputs=[x, *inject, *weights],
                template=template,
                grid=(256, rows * self.row_blocks, 1),
                threadgroup=(256, 1, 1),
                output_shapes=[*shapes, x.shape],
                output_dtypes=[*dtypes, dtype],
            )
        up = _base(module.input_mix_weight_up)
        mixed = self.up_mix(
            inputs=[act, up.weight, up.scales, up.biases, x, scales, weights[0]],
            template=template,
            grid=(32, rows * self.hidden // 4, 1),
            threadgroup=(32, 1, 1),
            output_shapes=[(rows, 1, self.hidden)],
            output_dtypes=[dtype],
        )[0]
        return mixed, (inj if self.has_inject else None), x


class _Residual:
    """A gated residual: fused when no adapter touches it on the step."""

    def __init__(self, module: Any, eps: float) -> None:
        self.module, self.eps = module, eps
        self.glue = _GatedResidual(module, eps)
        self.fused = (
            _FusedResidual(module, eps, self.glue.merged)
            if _FusedResidual.supported(module)
            else None
        )

        self.inject = _Inject(module.hc_count, module.hidden_size)

    def __call__(
        self, x: mx.array, inject: tuple[mx.array, mx.array] | None = None
    ) -> tuple[mx.array, mx.array | None, mx.array]:
        """``(mixed, injection logits, hidden state)``; see ``_FusedResidual``."""
        module = self.module
        linears = _residual_linears(module)
        if self.glue.merged.stale(*linears):
            self.__init__(module, self.eps)
        lora = _lora_parts(linears)
        if self.fused is not None and not (
            lora or _lora_parts((module.input_mix_weight_up,))
        ):
            return self.fused(x, inject)
        if inject is not None:
            x = self.inject(inject[0], x, inject[1])
        return (*self.glue(x, linears, lora), x)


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
    """Router, routed experts and the shared expert of one decode step.

    The fused tier does every matmul in its own kernels (five launches). A
    step with an adapter on the shared expert, or a layout the kernels do not
    cover, keeps MLX's matmuls and fuses only the glue.
    """

    def __init__(self, module: Any, hc_count: int) -> None:
        self.module = module
        switch = module.switch_mlp
        self.top_k = module.top_k
        self.num_experts = module.num_experts
        self.hidden = switch.gate_proj.input_dims
        self.inter = switch.gate_proj.output_dims
        self.hc_count = hc_count
        shared = module.shared_expert
        self.shared_gate_up = _MergedLinear(shared.gate_proj, shared.up_proj)
        self.shared_inter = self.shared_gate_up.bounds[1]
        k, e, h, c = self.top_k, self.num_experts, self.hidden, hc_count
        self.route = _kernel(
            f"q4_route_{e}_{k}",
            ["l"],
            ["inds", "picked"],
            f"const uint E = {e}; const uint K = {k};" + _ROUTE,
        )
        self.shared_swiglu = _kernel(
            f"q4_swiglu_{self.shared_inter}",
            ["gu"],
            ["o"],
            f"const uint I = {self.shared_inter};" + _SWIGLU,
        )
        self.combine = _kernel(
            f"q4_moe_inject_{k}_{c}_{h}",
            ["y", "picked", "shared", "sg", "x", "inj"],
            ["o"],
            f"const uint K = {k}; const uint H = {h}; const uint C = {c}; "
            f"const uint D = {c * h};" + _MOE_INJECT,
        )
        self.fused = self._fused_supported(module)
        if self.fused:
            sgate = _base(module.shared_expert_gate)
            down = _base(shared.down_proj)
            gs, ggs = self.shared_gate_up.group_size, sgate.group_size
            egs, dgs = switch.gate_proj.group_size, switch.down_proj.group_size
            consts = (
                f"const uint E = {e}; const uint K = {k}; const uint H = {h}; "
                f"const uint C = {c}; const uint D = {c * h}; "
            )
            self.router = _kernel(
                f"q4_router_{e}_{h}", ["x", "w"], ["l"], consts + _ROUTER
            )
            self.expert_act = _kernel(
                f"q4_expert_act_{k}_{h}_{self.inter}_{egs}",
                ["x", "inds", "gw", "gs", "gb", "uw", "us", "ub"],
                ["act"],
                consts
                + f"const uint I = {self.inter}; const uint GS = {egs};"
                + _EXPERT_ACT,
            )
            shared_consts = (
                consts + f"const uint I = {self.shared_inter}; const uint GS = {gs}; "
                f"const uint GGS = {ggs};"
            )
            out_consts = (
                consts + f"const uint I = {self.inter}; const uint DGS = {dgs}; "
                f"const uint SI = {self.shared_inter}; "
                f"const uint GS = {down.group_size};"
            )
            out_inputs = [
                "eact",
                "inds",
                "dw",
                "ds",
                "db",
                "picked",
                "sact",
                "w",
                "ws",
                "wb",
                "sg",
                "x",
                "inj",
            ]
            out_tag = (
                f"{k}_{c}_{h}_{self.inter}_{dgs}_{self.shared_inter}_{down.group_size}"
            )
            # Index 0: no adapter delta. Index 1: the shared expert's adapter
            # deltas come in as inputs and are added where the reference adds
            # them, to the rounded base outputs of gate/up and of down.
            self.shared_act = [
                _kernel(
                    f"q4_shared_act_{h}_{self.shared_inter}_{gs}_{ggs}",
                    ["x", "w", "ws", "wb", "gw", "gs", "gb"],
                    ["act", "sg"],
                    shared_consts + "\n#define GU_DELTA(v, i) (v)\n" + _SHARED_ACT,
                ),
                _kernel(
                    f"q4_shared_act_lora_{h}_{self.shared_inter}_{gs}_{ggs}",
                    ["x", "w", "ws", "wb", "gw", "gs", "gb", "dgu"],
                    ["act", "sg"],
                    shared_consts
                    + "\n#define GU_DELTA(v, i) T(float(v) + float(dgu[i]))\n"
                    + _SHARED_ACT,
                ),
            ]
            self.moe_out = [
                _kernel(
                    f"q4_moe_out_{out_tag}",
                    out_inputs,
                    ["o"],
                    out_consts + "\n#define DOWN_DELTA(v, i) (v)\n" + _MOE_OUT,
                ),
                _kernel(
                    f"q4_moe_out_lora_{out_tag}",
                    [*out_inputs, "dd"],
                    ["o"],
                    out_consts
                    + "\n#define DOWN_DELTA(v, i) T(float(v) + float(dd[i]))\n"
                    + _MOE_OUT,
                ),
            ]
            self.down_lora = _MergedLoRA((shared.down_proj,), (0, down.scales.shape[0]))

    @staticmethod
    def supported(module: Any) -> bool:
        switch = getattr(module, "switch_mlp", None)
        projections = [
            getattr(switch, name, None)
            for name in ("gate_proj", "up_proj", "down_proj")
        ]
        if any(
            type(p).__name__ != "QuantizedSwitchLinear"
            or getattr(p, "mode", "affine") != "affine"
            or "bias" in p
            for p in projections
        ):
            return False
        shared = module.shared_expert
        return (
            _mergeable(shared.gate_proj, shared.up_proj)
            and isinstance(_base(shared.down_proj), nn.QuantizedLinear)
            and isinstance(_base(module.shared_expert_gate), nn.QuantizedLinear)
            and _base(module.shared_expert_gate).weight.shape[0] == 1
            and isinstance(_base(module.gate), (nn.Linear, nn.QuantizedLinear))
            and not module.training
            and bool(module.norm_topk_prob)
        )

    def _fused_supported(self, module: Any) -> bool:
        """Whether every matrix fits the kernels' own matmuls."""
        router, sgate = _base(module.gate), _base(module.shared_expert_gate)
        switch = module.switch_mlp
        down = _base(module.shared_expert.down_proj)
        h, e, inter = self.hidden, self.num_experts, self.shared_inter
        gate_up = self.shared_gate_up
        experts = (switch.gate_proj, switch.up_proj, switch.down_proj)
        return (
            type(router) is nn.Linear
            and "bias" not in router
            and router.weight.shape == (e, h)
            and e % 4 == 0
            and h % 256 == 0
            and 4 * self.hc_count <= 32
            and type(sgate) is nn.QuantizedLinear
            and (sgate.bits, getattr(sgate, "mode", "affine")) == (8, "affine")
            and "bias" not in sgate
            and sgate.group_size % (h // 32) == 0
            and gate_up.bits == 8
            and gate_up.group_size % (h // 32) == 0
            and inter % 128 == 0
            and (down.bits, getattr(down, "mode", "affine")) == (8, "affine")
            and "bias" not in down
            and down.group_size % (inter // 32) == 0
            and down.scales.shape == (h, inter // down.group_size)
            and all(p.bits == 4 for p in experts)
            and self.inter % 256 == 0
            and switch.gate_proj.group_size == switch.up_proj.group_size
            and switch.gate_proj.group_size % (h // 32) == 0
            and switch.down_proj.group_size % (self.inter // 32) == 0
            and switch.down_proj.weight.shape[1] == h
            # Offloaded layers hold some of the experts, in numbered slots.
            and (hasattr(switch, "begin") or switch.down_proj.weight.shape[0] == e)
        )

    def __call__(
        self, x: mx.array, hyper: mx.array, inj: mx.array, in_order: bool = False
    ) -> mx.array:
        """Return ``hyper`` with the MoE branch of ``x`` injected.

        ``in_order``: the next layer's MoE is called before anything evaluates
        the result, which lets an offloaded layer bring its experts in then.
        """
        module = self.module
        rows = x.shape[0]
        dtype = x.dtype
        template = [("T", dtype)]
        k = self.top_k
        shared_expert = module.shared_expert
        switch = module.switch_mlp
        shared_modules = (shared_expert.gate_proj, shared_expert.up_proj)
        if self.shared_gate_up.stale(*shared_modules):
            self.__init__(module, self.hc_count)
        fused = (
            self.fused
            and rows <= _MOE_FUSED_MAX_ROWS
            and _base(module.gate).weight.dtype == dtype
            and not _lora_parts((module.gate, module.shared_expert_gate))
        )
        if fused:
            logits = self.router(
                inputs=[x, _base(module.gate).weight],
                template=template,
                grid=(32, rows * self.num_experts // 4, 1),
                threadgroup=(32, 1, 1),
                output_shapes=[(rows, self.num_experts)],
                output_dtypes=[dtype],
            )[0]
        else:
            logits = module.gate(x)
        inds, picked = self.route(
            inputs=[logits],
            template=template,
            grid=(rows * self.num_experts, 1, 1),
            threadgroup=(self.num_experts, 1, 1),
            output_shapes=[(rows, 1, k), (rows, k)],
            output_dtypes=[mx.uint32, mx.float32],
        )
        if hasattr(switch, "begin"):
            inds = switch.begin_later(inds) if in_order else switch.begin(inds)
            return switch.end(self._experts(x, hyper, inj, inds, picked, fused))
        return self._experts(x, hyper, inj, inds, picked, fused)

    def _experts(
        self,
        x: mx.array,
        hyper: mx.array,
        inj: mx.array,
        inds: mx.array,
        picked: mx.array,
        fused: bool,
    ) -> mx.array:
        """The routed and the shared experts, added to ``hyper``."""
        module = self.module
        rows, dtype, k = x.shape[0], x.dtype, self.top_k
        template = [("T", dtype)]
        shared_expert = module.shared_expert
        switch = module.switch_mlp
        shared_modules = (shared_expert.gate_proj, shared_expert.up_proj)
        if fused:
            gate, up, down = switch.gate_proj, switch.up_proj, switch.down_proj
            expert_act = self.expert_act(
                inputs=[
                    x,
                    inds,
                    gate.weight,
                    gate.scales,
                    gate.biases,
                    up.weight,
                    up.scales,
                    up.biases,
                ],
                template=template,
                grid=(32, rows * k * self.inter // 2, 1),
                threadgroup=(32, 1, 1),
                output_shapes=[(rows, k, self.inter)],
                output_dtypes=[dtype],
            )[0]
            merged = self.shared_gate_up
            sgate = _base(module.shared_expert_gate)
            x2 = x.reshape(rows, -1)
            gate_up_delta = merged.lora.delta(x2)
            extra = [] if gate_up_delta is None else [gate_up_delta.astype(dtype)]
            shared_act, shared_gate = self.shared_act[bool(extra)](
                inputs=[
                    x,
                    merged.weight,
                    merged.scales,
                    merged.biases,
                    sgate.weight,
                    sgate.scales,
                    sgate.biases,
                    *extra,
                ],
                template=template,
                grid=(32, rows * (self.shared_inter // 2 + 1), 1),
                threadgroup=(32, 1, 1),
                output_shapes=[(rows, self.shared_inter), (rows,)],
                output_dtypes=[dtype, dtype],
            )
            shared_down = _base(shared_expert.down_proj)
            down_delta = self.down_lora.delta(shared_act)
            extra = [] if down_delta is None else [down_delta.astype(dtype)]
            return self.moe_out[bool(extra)](
                inputs=[
                    expert_act,
                    inds,
                    down.weight,
                    down.scales,
                    down.biases,
                    picked,
                    shared_act,
                    shared_down.weight,
                    shared_down.scales,
                    shared_down.biases,
                    shared_gate,
                    hyper,
                    inj,
                    *extra,
                ],
                template=template,
                grid=(32, rows * self.hidden // 4, 1),
                threadgroup=(32, 1, 1),
                output_shapes=[hyper.shape],
                output_dtypes=[dtype],
            )[0]

        expanded = x[:, :, None, None, :]
        activated = switch.activation(
            switch.up_proj(expanded, inds), switch.gate_proj(expanded, inds)
        )
        routed = switch.down_proj(activated, inds)
        shared_gate_up = self.shared_gate_up(x)
        if _lora_parts(shared_modules):
            shared_gate_up = _with_lora(self.shared_gate_up.lora, x, shared_gate_up)
        shared = shared_expert.down_proj(
            self.shared_swiglu(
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
        ks = inner.conv_kernel_size
        name = f"q4_gdn_step_{tag}_{hk}_{ks}"
        self.step = _kernels.get(name)
        if self.step is None:
            # The state pools are read in place through their row stride.
            self.step = _kernels[name] = mx.fast.metal_kernel(
                name=name,
                input_names=[
                    "p",
                    "cst",
                    "cw",
                    "cslot",
                    "rst",
                    "rslot",
                    "alog",
                    "dt",
                    "nw",
                ],
                output_names=["o", "cout", "rout"],
                source=consts
                + f"const uint HK = {hk}; const uint KS = {ks};"
                + _GDN_STEP,
                header=_SIGMOID,
                ensure_row_contiguous=False,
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
            and inner.head_v_dim % 32 == 0
            and 2 * inner.head_k_dim + inner.head_v_dim <= 1024
            and inner.num_v_heads % inner.num_k_heads == 0
            and inner.conv_kernel_size >= 2
            and wrapper._lazy_kernels_enabled()
        )


def gdn_decode(wrapper: Any, x: mx.array, ctx: Any) -> mx.array | None:
    """Decode-only step of a paged GDN layer, or None for the reference path."""
    if not _enabled or x.dtype not in (mx.bfloat16, mx.float16):
        return None
    plan = wrapper.__dict__.get("_q4_fast_gdn", False)
    if plan is False:
        plan = _GDNPlan(wrapper._inner) if _GDNPlan.supported(wrapper) else None
        object.__setattr__(wrapper, "_q4_fast_gdn", plan)
        if plan is None:
            logger.info("Qwen4 fast decode: GDN layer layout is not covered")
    if plan is None:
        return None
    batch_rows = x.shape[0] > 1
    rows = x.shape[0] * x.shape[1]
    cu_seqlens = ctx.cu_seqlens
    if (
        cu_seqlens is not None
        and x.shape[0] == 1
        and ctx.num_decode_requests == len(cu_seqlens) - 1 < rows
        and cu_seqlens[-1] == rows
        and rows <= _MAX_VERIFY_ROWS
    ):
        return _gdn_verify(wrapper, plan, x, ctx)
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
        plan = _GDNPlan(inner)
        object.__setattr__(wrapper, "_q4_fast_gdn", plan)
    _count("fast GDN")
    x = x.reshape(1, rows, -1)
    state = wrapper._prepare_gdn_forward_state(x, ctx)
    hk, hv, dk, dv, kd, vd, conv, width = plan.dims
    projected = plan.merged(x)
    if _lora_parts(modules):
        projected = _with_lora(plan.merged.lora, x, projected)
    state_cache, cache_idx = wrapper._gdn_state_cache, wrapper._gdn_cache_idx
    slot_ids = state.slot_ids
    conv_view = state_cache.conv_state_for_decode(cache_idx, slot_ids)
    rec_view = state_cache.recurrent_state_for_decode(cache_idx, slot_ids)
    dtype = x.dtype
    ks = inner.conv_kernel_size
    gated, conv_rows, recurrent_rows = plan.step(
        inputs=[
            projected,
            conv_view.state,
            inner.conv1d.weight,
            conv_view.state_slot_ids,
            rec_view.state,
            rec_view.state_slot_ids,
            inner.A_log,
            inner.dt_bias,
            inner.norm.weight,
        ],
        template=[
            ("T", dtype),
            ("CT", conv_view.state.dtype),
            ("RT", rec_view.state.dtype),
        ],
        grid=(32, 32, rows * hv),
        threadgroup=(32, 32, 1),
        output_shapes=[(1, rows, vd), (rows, ks - 1, conv), (rows, hv, dv, dk)],
        output_dtypes=[dtype, conv_view.state.dtype, rec_view.state.dtype],
    )
    state_cache.write_conv_rows(cache_idx, conv_rows, conv_view.cache_slot_ids)
    if conv_view.uses_compact_state:
        state_cache.clear_pending_conv_state(cache_idx)
    state_cache.clear_pending_recurrent_state(cache_idx)
    state_cache.set_pending_recurrent_state(cache_idx, slot_ids, recurrent_rows)
    output = inner.out_proj(gated)
    if batch_rows:
        output = output.reshape(rows, 1, -1)
    return output


def _gdn_verify(wrapper: Any, plan: Any, x: mx.array, ctx: Any) -> mx.array:
    """A verify step of a paged GDN layer: decode-only, packed spans.

    The single-token step kernel runs once per span depth, over the requests
    whose span is that deep, each depth reading the states the previous one
    wrote. The full-span states are stored as a decode step stores them; the
    states at every depth stay with the state cache until the step's
    acceptance, which writes the accepted depth's states for requests that
    rejected a draft (:func:`apply_fast_verify_acceptance`).
    """
    inner = wrapper._inner
    modules = tuple(inner[name] for name in plan.linears)
    if plan.merged.stale(*modules):
        plan = _GDNPlan(inner)
        object.__setattr__(wrapper, "_q4_fast_gdn", plan)
    _count("fast GDN verify")
    cu = ctx.cu_seqlens
    spans = [end - start for start, end in pairwise(cu)]
    state = wrapper._prepare_gdn_forward_state(x, ctx)
    hk, hv, dk, dv, kd, vd, conv, width = plan.dims
    projected = plan.merged(x)
    if _lora_parts(modules):
        projected = _with_lora(plan.merged.lora, x, projected)
    state_cache, cache_idx = wrapper._gdn_state_cache, wrapper._gdn_cache_idx
    slot_ids = list(state.slot_ids)
    conv_view = state_cache.conv_state_for_decode(cache_idx, slot_ids)
    rec_view = state_cache.recurrent_state_for_decode(cache_idx, slot_ids)
    conv_state, conv_slots = conv_view.state, conv_view.state_slot_ids
    rec_state, rec_slots = rec_view.state, rec_view.state_slot_ids
    dtype = x.dtype
    ks = inner.conv_kernel_size

    outputs: list[tuple[list[int], mx.array]] = []
    depths: list[tuple[list[int], mx.array, mx.array]] = []
    previous: list[int] = list(range(len(spans)))
    for depth in range(max(spans)):
        active = [r for r in range(len(spans)) if spans[r] > depth]
        token_rows = [cu[r] + depth for r in active]
        if depth:
            index = mx.array([previous.index(r) for r in active], dtype=mx.int32)
            conv_slots = rec_slots = index
        n = len(active)
        gated, conv_state, rec_state = plan.step(
            inputs=[
                mx.take(projected, mx.array(token_rows, dtype=mx.int32), axis=1),
                conv_state,
                inner.conv1d.weight,
                conv_slots,
                rec_state,
                rec_slots,
                inner.A_log,
                inner.dt_bias,
                inner.norm.weight,
            ],
            template=[
                ("T", dtype),
                ("CT", conv_view.state.dtype),
                ("RT", rec_view.state.dtype),
            ],
            grid=(32, 32, n * hv),
            threadgroup=(32, 32, 1),
            output_shapes=[(1, n, vd), (n, ks - 1, conv), (n, hv, dv, dk)],
            output_dtypes=[dtype, conv_view.state.dtype, rec_view.state.dtype],
        )
        outputs.append((token_rows, gated))
        depths.append((active, conv_state, rec_state))
        previous = active

    order = [row for rows, _ in outputs for row in rows]
    inverse = np.empty(len(order), dtype=np.int32)
    inverse[order] = np.arange(len(order), dtype=np.int32)
    gated = mx.concatenate([g for _, g in outputs], axis=1)
    gated = mx.take(gated, mx.array(inverse), axis=1)

    def final(column: int) -> mx.array:
        picks = [
            depths[spans[r] - 1][column][depths[spans[r] - 1][0].index(r)]
            for r in range(len(spans))
        ]
        return mx.stack(picks)

    state_cache.write_conv_rows(cache_idx, final(1), conv_view.cache_slot_ids)
    if conv_view.uses_compact_state:
        state_cache.clear_pending_conv_state(cache_idx)
    state_cache.clear_pending_recurrent_state(cache_idx)
    state_cache.set_pending_recurrent_state(cache_idx, slot_ids, final(2))
    if state_cache.fast_verify_stash is None:
        state_cache.fast_verify_stash = []
    state_cache.fast_verify_stash.append((cache_idx, slot_ids, spans, depths))
    return inner.out_proj(gated)


def apply_fast_verify_acceptance(state_cache: Any, committed_rows: list[int]) -> None:
    """Store the accepted depth's GDN states of requests that rejected a draft."""
    stash = state_cache.fast_verify_stash
    state_cache.fast_verify_stash = None
    if not stash:
        return
    for cache_idx, slot_ids, spans, depths in stash:
        partial = [r for r, span in enumerate(spans) if committed_rows[r] < span]
        if not partial:
            continue
        if any(committed_rows[r] < 1 for r in partial):
            raise ValueError("committed rows must be within the GDN verify span")
        conv_rows, rec_rows = [], []
        for r in partial:
            active, conv_state, rec_state = depths[committed_rows[r] - 1]
            conv_rows.append(conv_state[active.index(r)])
            rec_rows.append(rec_state[active.index(r)])
        partial_slots = [slot_ids[r] for r in partial]
        state_cache.write_conv_rows(
            cache_idx, mx.stack(conv_rows), mx.array(partial_slots, dtype=mx.int32)
        )
        pending = state_cache.pending_recurrent_states[cache_idx]
        pending_slots = state_cache.pending_recurrent_slot_ids[cache_idx]
        if pending is None or pending_slots != slot_ids:
            raise RuntimeError("GDN verify state was consumed before acceptance")
        merged = mx.array(pending)
        merged[mx.array(partial, dtype=mx.int32)] = mx.stack(rec_rows)
        state_cache.clear_pending_recurrent_state(cache_idx)
        state_cache.set_pending_recurrent_state(cache_idx, slot_ids, merged)


# Q/K/V preparation of a full-attention decode row, one SIMD group per head:
# the per-head RMS norm (weights centered at zero) of the query and key heads,
# then partial RoPE (half-split pairs over the first ROT channels, frequency
# axis chosen per pair as M-RoPE interleaves them), the value heads and the
# QSA indexer key copied out, and the output gate through its sigmoid. Reads
# the rows of the merged Q/K/V/indexer projection; rounds where the reference
# rounds (normed values to T before the rotation).
_ATTN_PREP = """
    uint t = thread_position_in_grid.x;
    uint slot = thread_position_in_grid.y;
    uint r = thread_position_in_grid.z;
    const device T* p = proj + size_t(r) * P;
    if (slot < HQ + HK) {
        bool isq = slot < HQ;
        uint h = isq ? slot : slot - HQ;
        const device T* src = isq ? p + h * 2 * D : p + KOFF + h * D;
        float v[D / 32];
        float ss = 0.0f;
        for (uint j = 0; j < D / 32; j++) {
            v[j] = float(src[t + 32 * j]);
            ss += v[j] * v[j];
        }
        ss = simd_sum(ss);
        float scale = metal::precise::rsqrt(ss / float(D) + EPS);
        float n[D / 32];
        for (uint j = 0; j < D / 32; j++) {
            float w = isq ? float(qw[t + 32 * j]) : float(kw[t + 32 * j]);
            n[j] = float(T((v[j] * scale) * (1.0f + w)));
        }
        // Pair (f, f + HALF) of the first ROT channels rotates by frequency f.
        uint f = t % HALF;
        int axis = int(sel[f]);
        float pos = float(positions[axis * R + r]);
        float angle = pos * float(inv_freq[f]);
        float c = metal::cos(angle);
        float s = metal::sin(angle);
        if (HALF == 32) {
            float a0 = n[0];
            float a1 = n[1];
            n[0] = float(T(a0 * c - a1 * s));
            n[1] = float(T(a1 * c + a0 * s));
        } else {
            float a = n[0];
            float b = simd_shuffle_xor(a, ushort(HALF));
            if (t < HALF) {
                n[0] = float(T(a * c - b * s));
            } else if (t < 2 * HALF) {
                n[0] = float(T(a * c + b * s));
            }
        }
        device T* dst = isq ? q_out + (size_t(r) * HQ + h) * D : k_out + (size_t(r) * HK + h) * D;
        for (uint j = 0; j < D / 32; j++) dst[t + 32 * j] = T(n[j]);
        if (isq) {
            const device T* g = src + D;
            device T* go = gate + (size_t(r) * HQ + h) * D;
            for (uint j = 0; j < D / 32; j++) {
                go[t + 32 * j] = T(q4_sig(float(g[t + 32 * j])));
            }
        }
    } else if (slot < HQ + HK + HV) {
        uint h = slot - HQ - HK;
        const device T* src = p + VOFF + h * D;
        device T* dst = v_out + (size_t(r) * HV + h) * D;
        for (uint j = 0; j < D / 32; j++) dst[t + 32 * j] = src[t + 32 * j];
    } else {
        const device T* src = p + IOFF;
        for (uint j = 0; j < IK / 32; j++) index_key[size_t(r) * IK + t + 32 * j] = src[t + 32 * j];
    }
"""


class _Attention:
    """Q, K, V and the QSA indexer projection of a full-attention layer as
    one quantized matmul, and their norms, RoPE and output gate in one
    kernel; the paged attention path takes the prepared rows
    (``sdpa.PreparedQKV``).
    """

    def __init__(self, wrapper: Any) -> None:
        inner = wrapper._inner
        self.wrapper, self.inner = wrapper, inner
        self.merged = _MergedLinear(*self.linears(inner))
        indexer = inner.indexer
        rotary = inner.rotary_emb
        self.heads = inner.num_attention_heads
        self.kv_heads = inner.num_key_value_heads
        self.head_dim = inner.head_dim
        self.index_heads = indexer.n_heads
        self.index_dim = indexer.head_dim
        bounds = self.merged.bounds
        consts = (
            f"const uint P = {bounds[-1]}; const uint D = {self.head_dim}; "
            f"const uint HQ = {self.heads}; const uint HK = {self.kv_heads}; "
            f"const uint HV = {self.kv_heads}; const uint KOFF = {bounds[1]}; "
            f"const uint VOFF = {bounds[2]}; "
            f"const uint IOFF = {bounds[3] + self.index_heads * self.index_dim}; "
            f"const uint IK = {self.index_dim}; "
            f"const uint HALF = {rotary.dim // 2}; "
            f"const float EPS = {float(inner.q_norm.eps)!r}f;"
        )
        tag = "_".join(
            str(v)
            for v in (
                bounds[-1],
                self.head_dim,
                self.heads,
                self.kv_heads,
                bounds[1],
                bounds[2],
                bounds[3],
                self.index_dim,
                rotary.dim,
            )
        )
        self.consts = consts
        self.tag = tag
        self.inv_freq = rotary.inv_freq
        self.selector = rotary.position_selector.astype(mx.int32)
        mx.eval(self.selector)

    @staticmethod
    def linears(inner: Any) -> tuple[Any, ...]:
        return (
            inner.q_proj,
            inner.k_proj,
            inner.v_proj,
            inner.indexer.index_qk_proj,
        )

    @classmethod
    def build(cls, layer: Any) -> _Attention | None:
        if layer.is_linear:
            return None
        from vllm_metal.attention.impls.sdpa_wrapper import (
            SDPAPagedAttentionWrapper,
        )

        wrapper = layer.self_attn
        if not isinstance(wrapper, SDPAPagedAttentionWrapper):
            return None
        inner = wrapper._inner
        if (
            "indexer" not in inner
            or not _mergeable(*cls.linears(inner))
            or type(inner.q_norm).__name__ != "Qwen4ExpRMSNorm"
            or type(inner.k_norm).__name__ != "Qwen4ExpRMSNorm"
            or inner.q_norm.group_size is not None
            or inner.k_norm.group_size is not None
            or inner.q_norm.eps != inner.k_norm.eps
        ):
            return None
        rotary = getattr(inner, "rotary_emb", None)
        if (
            rotary is None
            or getattr(rotary, "pairing", None) != "half_split"
            or getattr(rotary, "position_selector", None) is None
            or rotary.attention_scaling != 1.0
            or not getattr(rotary, "fused_apply", False)
            or rotary.dim // 2 not in (2, 4, 8, 16, 32)
            or rotary.inv_freq.shape != (rotary.dim // 2,)
            or rotary.position_selector.shape != (rotary.dim // 2,)
        ):
            return None
        heads, kv_heads, dim = (
            inner.num_attention_heads,
            inner.num_key_value_heads,
            inner.head_dim,
        )
        bounds = [0]
        for linear in cls.linears(inner):
            bounds.append(bounds[-1] + _base(linear).scales.shape[0])
        indexer = inner.indexer
        if (
            dim % 32
            or dim < rotary.dim
            or indexer.head_dim % 32
            or indexer.kv_heads != 1
            or bounds[1] != 2 * heads * dim
            or bounds[2] - bounds[1] != kv_heads * dim
            or bounds[3] - bounds[2] != kv_heads * dim
            or bounds[4] - bounds[3]
            != (indexer.n_heads + indexer.kv_heads) * indexer.head_dim
        ):
            return None
        return cls(wrapper)

    def usable(self, dtype: mx.Dtype) -> bool:
        """Whether this step's rows can take the prepared path."""
        from vllm_metal.attention.context import get_context

        ctx = get_context()
        kv_cache = self.wrapper._mk_kv_cache
        return (
            ctx is not None
            and ctx.segment_bidi_ranges is None
            and not kv_cache.turboquant
            and kv_cache.dtype == dtype
            and self.wrapper._mk_llama4_scaling is None
            and not self.wrapper._mk_looped
            and kv_cache.head_dim_per_layer[self.wrapper._mk_cache_idx] == self.head_dim
        )

    def __call__(self, x: mx.array) -> Any:
        """``sdpa.PreparedQKV`` for the rows of ``x``, ``(1, rows, D)``."""
        from vllm_metal.attention.context import get_context
        from vllm_metal.attention.impls.sdpa import PreparedQKV
        from vllm_metal.attention.impls.varlen_rope_compat import (
            _packed_mrope_positions,
        )

        linears = self.linears(self.inner)
        if self.merged.stale(*linears):
            self.__init__(self.wrapper)
        projected = self.merged(x)
        if _lora_parts(linears):
            projected = _with_lora(self.merged.lora, x, projected)
        rows = x.shape[1]
        ctx = get_context()
        cache = ctx.kernel_metadata_cache
        positions = cache.get("q4_rope_positions")
        if positions is None:
            positions = (
                _packed_mrope_positions(
                    ctx.cu_seqlens, ctx.offsets or None, ctx.segment_positions
                )
                .reshape(3, rows)
                .astype(mx.int32)
            )
            cache["q4_rope_positions"] = positions
        dtype = x.dtype
        kernel = _kernel(
            f"q4_attn_prep_{self.tag}_{rows}",
            ["proj", "qw", "kw", "positions", "inv_freq", "sel"],
            ["q_out", "k_out", "v_out", "gate", "index_key"],
            self.consts + f"const uint R = {rows};" + _ATTN_PREP,
        )
        d = self.head_dim
        q, k, v, gate, index_key = kernel(
            inputs=[
                projected,
                self.inner.q_norm.weight,
                self.inner.k_norm.weight,
                positions,
                self.inv_freq,
                self.selector,
            ],
            template=[("T", dtype)],
            grid=(32, self.heads + 2 * self.kv_heads + 1, rows),
            threadgroup=(32, 1, 1),
            output_shapes=[
                (rows, self.heads, d),
                (rows, self.kv_heads, d),
                (rows, self.kv_heads, d),
                (rows, self.heads * d),
                (rows, 1, self.index_dim),
            ],
            output_dtypes=[dtype] * 5,
        )
        bounds = self.merged.bounds
        return PreparedQKV(
            q, k, v, gate, projected[0, :, bounds[3] : bounds[4]], index_key
        )


class _LayerPlan:
    """Fast-path state of one decoder layer, built at its first decode step."""

    def __init__(self, layer: Any, eps: float) -> None:
        attn_hc, mlp_hc = layer.attn_hyper_connection, layer.mlp_hyper_connection
        self.attn_residual = _Residual(attn_hc, eps)
        self.mlp_residual = _Residual(mlp_hc, eps)
        self.inject = _Inject(attn_hc.hc_count, attn_hc.hidden_size)
        self.moe = _MoE(layer.mlp, attn_hc.hc_count)
        self.attention = _Attention.build(layer) if _fuse_attention else None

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


def head_layer_call(
    layer: Any,
    hidden_states: mx.array,
    mask: Any,
    cache: Any,
    position_ids: Any,
) -> mx.array | None:
    """One decoder layer of the MTP head on ``(1, T, C*H)`` rows of one request.

    The per-token blocks run as ``T`` one-token rows; attention sees the span
    with the head's own cache. Returns None when the layer has no fast plan.
    """
    if not _enabled or hidden_states.dtype not in (mx.bfloat16, mx.float16):
        return None
    if "ple" in layer or layer.is_linear:
        return None
    plan = _layer_plan(layer)
    if plan is None:
        return None
    shape = hidden_states.shape
    rows = hidden_states.reshape(-1, 1, shape[-1])
    mixed, inj, _ = plan.attn_residual(rows)
    branch = layer.self_attn(
        mixed.reshape(1, -1, mixed.shape[-1]),
        mask=mask,
        cache=cache,
        position_ids=position_ids,
    ).reshape(-1, 1, mixed.shape[-1])
    mixed, inj, rows = plan.mlp_residual(rows, (branch, inj))
    return plan.moe(mixed, rows, inj).reshape(shape)


# Verify steps with more packed rows than this stay on the reference path.
_MAX_VERIFY_ROWS = 64


def _verify_spans(hidden_states: mx.array) -> list[int] | None:
    """The span lengths of a verify-only step, or None for any other step."""
    from vllm_metal.attention.context import get_context

    ctx = get_context()
    if ctx is None or ctx.cu_seqlens is None or hidden_states.shape[0] != 1:
        return None
    cu = ctx.cu_seqlens
    rows = hidden_states.shape[1]
    if (
        ctx.num_decode_requests != len(cu) - 1
        or cu[-1] != rows
        or rows > _MAX_VERIFY_ROWS
    ):
        return None
    return [end - start for start, end in pairwise(cu)]


def fast_layer_call(
    layer: Any,
    reference_call: Any,
    hidden_states: mx.array,
    input_ids: mx.array,
    mask: Any,
    cache: Any,
    position_ids: Any,
) -> mx.array:
    """One decoder layer of a decode-only step: rows of shape ``(N, 1, C*H)``.

    A speculative verify step (decode requests only, ``(1, T, C*H)`` packed
    spans) also takes this path: the per-token blocks run on its ``T`` rows,
    while the PLE, GDN and attention modules, which mix the tokens of a
    request, see the packed spans as the paged context describes them.
    """
    plan = None
    spans = None
    if not _enabled:
        pass
    elif hidden_states.ndim != 3 or (
        hidden_states.shape[1] != 1 and (spans := _verify_spans(hidden_states)) is None
    ):
        _count("reference: step with a prefill segment")
    elif hidden_states.dtype not in (mx.bfloat16, mx.float16):
        _count(f"reference: {hidden_states.dtype} activations")
    else:
        plan = _layer_plan(layer)
        if plan is None:
            _count("reference: unsupported weight layout")
        else:
            _count("fast verify" if spans is not None else "fast")
    if plan is None:
        return reference_call(
            layer, hidden_states, input_ids, mask, cache, position_ids
        )
    packed_shape = hidden_states.shape
    if spans is not None:
        hidden_states = hidden_states.reshape(-1, 1, packed_shape[-1])

    def packed(x: mx.array) -> mx.array:
        return x if spans is None else x.reshape(1, -1, x.shape[-1])

    def unpacked(x: mx.array) -> mx.array:
        return x if spans is None else x.reshape(-1, 1, x.shape[-1])

    if "ple" in layer:
        hidden_states = hidden_states + unpacked(
            layer.ple(packed(hidden_states), input_ids, cache, mask)
        )
    if _check and spans is None:
        return _checked_layer_call(
            layer, plan, hidden_states, mask, cache, position_ids
        )
    mixed, inj, _ = plan.attn_residual(hidden_states)
    if layer.is_linear:
        branch = unpacked(layer.linear_attn(packed(mixed), mask=mask, cache=cache))
    else:
        extra = {}
        if plan.attention is not None and plan.attention.usable(mixed.dtype):
            extra["prepared"] = plan.attention(mixed.reshape(1, -1, mixed.shape[-1]))
        branch = unpacked(
            layer.self_attn(
                packed(mixed),
                mask=mask,
                cache=cache,
                position_ids=position_ids,
                **extra,
            )
        )
    mixed, inj, hidden_states = plan.mlp_residual(hidden_states, (branch, inj))
    output = packed(plan.moe(mixed, hidden_states, inj, in_order=True))
    if hasattr(layer.mlp.switch_mlp, "begin"):
        # An offloaded layer's experts may not be in place yet, and the next
        # layer hands this one to the GPU when they are.
        return output
    if layer.__dict__.get("_q4_fast_index", 0) % _SUBMIT_EVERY == _SUBMIT_EVERY - 1:
        # Hand the layers built so far to the GPU, so that it runs them while
        # Python builds the next ones; otherwise the whole graph build (about
        # 2 ms) comes before any GPU work.
        mx.async_eval(output)
    return output


# Layer calls by the path they took, so that a fallback is visible in the log.
_counts: dict[str, int] = {}
_next_count_log = 4000


def _count(path: str) -> None:
    global _next_count_log
    seen = _counts.get(path, 0)
    _counts[path] = seen + 1
    if not seen:
        logger.info("Qwen4 fast decode: first layer call on path %r", path)
    total = sum(_counts.values())
    if total >= _next_count_log:
        _next_count_log *= 10
        logger.info("Qwen4 fast decode: layer calls so far %s", _counts)


def counts() -> dict[str, int]:
    return dict(_counts)


_check = False
_check_reports = 0


def set_check(value: bool) -> None:
    """Compare the stateless blocks with the reference modules at every call.

    A diagnostic: it evaluates mid-graph, so a step takes several times longer.
    """
    global _check
    _check = value


def _route_note(moe: _MoE, x: mx.array) -> str:
    """How the fast routing differs from the reference's for the rows of ``x``.

    The reference ranks probabilities rounded to the activation dtype and
    breaks their ties arbitrarily; the fast path ranks the logits.
    """
    module = moe.module
    k = moe.top_k
    gates = mx.softmax(module.gate(x), axis=-1, precise=True).reshape(x.shape[0], -1)
    want = mx.argpartition(gates, kth=-k, axis=-1)[..., -k:]
    got = moe.route(
        inputs=[module.gate(x)],
        template=[("T", x.dtype)],
        grid=(x.shape[0] * moe.num_experts, 1, 1),
        threadgroup=(moe.num_experts, 1, 1),
        output_shapes=[(x.shape[0], 1, k), (x.shape[0], k)],
        output_dtypes=[mx.uint32, mx.float32],
    )[0].reshape(x.shape[0], k)
    notes = []
    for row, (mine, theirs, probs) in enumerate(
        zip(got.tolist(), want.tolist(), gates.astype(mx.float32).tolist(), strict=True)
    ):
        only_mine, only_theirs = set(mine) - set(theirs), set(theirs) - set(mine)
        if only_mine:
            tied = {probs[i] for i in only_mine} == {probs[i] for i in only_theirs}
            notes.append(
                f"row {row}: {len(only_mine)} other experts, "
                f"{'tied' if tied else 'NOT tied'} in rounded probability"
            )
    return "; ".join(notes) or "same experts"


def _report(
    layer: Any, name: str, got: mx.array, want: mx.array, tol: float, note: Any = None
) -> None:
    global _check_reports
    want32 = want.astype(mx.float32).reshape(got.shape[0], -1)
    diff = mx.abs(got.astype(mx.float32).reshape(want32.shape) - want32).max(axis=1)
    scale = mx.abs(want32).max(axis=1)
    worst = (diff / mx.maximum(scale, 1e-6)).max().item()
    if not worst <= tol and _check_reports < 500:
        _check_reports += 1
        logger.warning(
            "Qwen4 fast decode check: layer %s %s rows %d worst diff/scale %.4f "
            "per row diff %s scale %s %s",
            layer.__dict__.get("_q4_fast_index"),
            name,
            got.shape[0],
            worst,
            [round(v, 3) for v in diff.tolist()],
            [round(v, 2) for v in scale.tolist()],
            note() if note is not None else "",
        )


def _checked_layer_call(
    layer: Any,
    plan: _LayerPlan,
    hidden_states: mx.array,
    mask: Any,
    cache: Any,
    position_ids: Any,
) -> mx.array:
    def gate(inj: mx.array) -> mx.array:
        return 2 * mx.sigmoid(inj.astype(mx.float32) / plan.moe.hc_count)

    def injected(branch: mx.array, hyper: mx.array, weights: mx.array) -> mx.array:
        return hyper + (branch[..., None, :] * weights[..., None]).reshape(hyper.shape)

    mixed, inj, _ = plan.attn_residual(hidden_states)
    want_mixed, _, want_gate = layer.attn_hyper_connection(hidden_states)
    _report(layer, "attn residual", mixed, want_mixed, 0.03)
    _report(layer, "attn inject gate", gate(inj), want_gate, 0.03)
    if layer.is_linear:
        branch = layer.linear_attn(mixed, mask=mask, cache=cache)
    else:
        branch = layer.self_attn(
            mixed, mask=mask, cache=cache, position_ids=position_ids
        )
    mx.eval(branch)
    got = plan.inject(branch, hidden_states, inj)
    _report(layer, "inject", got, injected(branch, hidden_states, want_gate), 0.03)
    hidden_states = got
    mixed, inj, _ = plan.mlp_residual(hidden_states)
    want_mixed, _, want_gate = layer.mlp_hyper_connection(hidden_states)
    _report(layer, "mlp residual", mixed, want_mixed, 0.03)
    got = plan.moe(mixed, hidden_states, inj)
    want = injected(layer.mlp(mixed), hidden_states, want_gate)
    _report(layer, "moe", got, want, 0.05, lambda: _route_note(plan.moe, mixed))
    return got


def install(model: Any) -> int:
    """Route the decoder layers' decode-only calls through the fast path.

    The layers keep their class's parameters and attribute names; only the
    call is replaced, and it defers to the reference call for anything but a
    decode-only step.
    """
    from mlx_vlm.models.qwen4_exp.language import Qwen4ExpDecoderLayer

    from vllm_metal.attention.impls.linear import GDNPagedAttentionWrapper

    installed = 0
    for index, layer in enumerate(find_layers(model)):
        object.__setattr__(layer, "_q4_fast_index", index)
        cls = type(layer)
        if getattr(cls, "_q4_fast", False):
            installed += 1
        elif isinstance(layer, Qwen4ExpDecoderLayer):
            layer.__class__ = _fast_layer_class(cls)
            installed += 1
        gdn = getattr(layer, "linear_attn", None)
        if isinstance(gdn, GDNPagedAttentionWrapper):
            # The plan itself is built at the first decode step.
            object.__setattr__(gdn, "_q4_fast_plan", True)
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
                self,
                reference_call,
                hidden_states,
                input_ids,
                mask,
                cache,
                position_ids,
            )

        fast = _fast_classes[cls] = type(
            cls.__name__, (cls,), {"__call__": __call__, "_q4_fast": True}
        )
    return fast

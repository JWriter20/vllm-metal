# SPDX-License-Identifier: Apache-2.0
"""Qwen4's native MTP head as a :class:`MetalProposer`.

The head is one Qwen4 decoder layer (sparse attention + MoE) with its own
hyper-connection mixer. At position ``p`` it reads the target's final
pre-mixer hyper-connection state ``h_p`` (``hc_count * hidden_size`` wide)
together with the embedding of token ``p + 1`` and predicts token ``p + 2``;
its output state seeds the next draft.

The head keeps a per-request KV cache of its own (mlx-vlm's ``QSAKVCache``,
outside the scheduler's pool: about 2 KiB per token). Every committed
position is fed with the target's hidden state, so draft-time entries
(computed from the head's own output) are trimmed again before the next
step. A request whose prefix came from the prefix cache has no head entries
for that prefix; its drafts see less context, which only lowers acceptance:
the target verifies every draft.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import mlx.core as mx
import numpy as np
from vllm.logger import init_logger
from vllm.v1.outputs import DraftTokenIds

import vllm_metal.envs as envs
from vllm_metal.v1.proposer import NoOwnKVProposer, ProposeContext

if TYPE_CHECKING:
    from vllm_metal.v1.model_runner import MetalModelRunner, RequestState

logger = init_logger(__name__)


def _unwrap(module: Any) -> Any:
    """The plain module under a LoRA wrapper."""
    return getattr(module, "base_layer", module)


def load_qwen4_mtp_head(model_path: str, expert_bits: int = 0) -> Any:
    """Load the MTP head bundled in a Qwen4 checkpoint (``mtp.*`` tensors).

    ``expert_bits`` quantizes an unquantized head the way the served one is
    laid out (router dense, other projections 8-bit), so that it takes the
    fast decode blocks.
    """
    from mlx_vlm.speculative.drafters.mtp_split import get_mtp_splitter

    path = Path(model_path)
    config = json.loads((path / "config.json").read_text())
    splitter = get_mtp_splitter("qwen4_exp", source_config=config)
    if splitter is None:
        raise ValueError(f"{model_path} carries no Qwen4 MTP head")
    head = splitter.load(path, source_config=config)
    if expert_bits:
        if expert_bits not in (4, 8):
            raise ValueError("VLLM_METAL_MTP_HEAD_EXPERT_BITS must be 0, 4 or 8")
        _quantize_head(head, expert_bits)
    mx.eval(head.parameters())
    return head


def _quantize_head(head: Any, expert_bits: int) -> None:
    import mlx.nn as nn

    def spec(path: str, module: Any) -> dict[str, int] | bool:
        if isinstance(module, nn.QuantizedLinear) or not hasattr(
            module, "to_quantized"
        ):
            return False
        if path.endswith("mlp.gate") or "norm" in path:
            return False
        if "switch_mlp" in path:
            return {"group_size": 64, "bits": expert_bits}
        if "shared_expert." in path:
            return {"group_size": 128, "bits": 8}
        return {"group_size": 64, "bits": 8}

    nn.quantize(head, class_predicate=spec)


def _forward_hidden(
    head: Any,
    token_embed: mx.array,
    hidden: mx.array,
    tokens: mx.array,
    cache: list[Any],
) -> tuple[mx.array, mx.array]:
    """``head._forward_hidden`` with each layer on the Qwen4 fast path.

    A layer without a fast plan (or with fast decode off) runs the head's own
    module.
    """
    from mlx_vlm.models.qwen3_5.language import _create_qwen3_5_attention_mask

    from vllm_metal.attention.impls.qwen4_fast import head_layer_call

    hidden = head.fuse_inputs(token_embed, hidden)
    position_ids = head._position_ids(length=tokens.shape[1])
    mask = _create_qwen3_5_attention_mask(hidden, cache[0])
    for layer, layer_cache in zip(head.layers, cache, strict=True):
        out = head_layer_call(layer, hidden, mask, layer_cache, position_ids)
        if out is None:
            out = layer(
                hidden,
                tokens,
                mask=mask,
                cache=layer_cache,
                position_ids=position_ids,
            )
        hidden = out
    return head.hyper_connection_mixer(hidden), hidden


class _HiddenCapture:
    """Keeps the input of the target's final hyper-connection mixer."""

    def __init__(self) -> None:
        self.value: mx.array | None = None

    def install(self, mixer: Any) -> None:
        cls = type(mixer)
        if getattr(cls, "_q4_mtp_capture", None) is not None:
            raise RuntimeError("Qwen4 MTP capture is already installed")
        sink = self

        def call(module: Any, hidden: mx.array, *args: Any, **kwargs: Any) -> Any:
            sink.value = hidden
            return cls.__call__(module, hidden, *args, **kwargs)

        mixer.__class__ = type(
            cls.__name__, (cls,), {"__call__": call, "_q4_mtp_capture": sink}
        )

    def take(self) -> mx.array | None:
        value, self.value = self.value, None
        if value is None:
            return None
        return value.reshape(-1, value.shape[-1])


@dataclass(slots=True)
class _Session:
    """The head's cache for one request."""

    cache: list[Any]
    # Entries appended while drafting (from the head's own output state);
    # trimmed before the next feed.
    drafted: int = 0
    # Hidden state of a prefill chunk's last row, waiting for the next
    # chunk's first token: (row, position).
    pending: tuple[mx.array, int] | None = None
    # Output of the last feed: (logits hidden, pre-mixer state, position).
    seed: tuple[mx.array, mx.array, int] | None = field(default=None)


class Qwen4MTPProposer(NoOwnKVProposer):
    """Drafts with Qwen4's MTP head from the target's pre-mixer state."""

    def __init__(self, runner: MetalModelRunner, head: Any) -> None:
        self._runner = runner
        self._head = head
        model = runner.model
        language_model = getattr(model, "language_model", model)
        inner = language_model.model
        self._embed = _unwrap(inner.embed_tokens)
        lm_head = getattr(language_model, "lm_head", None)
        self._lm_head = (
            _unwrap(lm_head) if lm_head is not None else self._embed.as_linear
        )
        self._vocab_size = int(runner._vocab_size)
        self._capture = _HiddenCapture()
        self._capture.install(inner.hyper_connection_mixer)
        self._sessions: dict[str, _Session] = {}
        self.max_batch = envs.VLLM_METAL_MTP_MAX_BATCH
        self.num_drafts = 0
        self.num_accepted = 0
        self._steps = 0

    @classmethod
    def build(cls, runner: MetalModelRunner) -> Qwen4MTPProposer:
        path = envs.VLLM_METAL_MTP_HEAD_PATH or runner.model_config.model
        bits = envs.VLLM_METAL_MTP_HEAD_EXPERT_BITS
        head = load_qwen4_mtp_head(path, bits)
        logger.info(
            "Qwen4 MTP head loaded from %s (expert bits %s)", path, bits or "as stored"
        )
        return cls(runner, head)

    def needs_target_hidden_states(self, decode_segments, *, has_final_prefill):
        # The pre-mixer state comes from the capture, not the runner.
        return False

    def release_requests(self, req_ids: set[str]) -> None:
        for req_id in req_ids:
            self._sessions.pop(req_id, None)

    # -- head calls -----------------------------------------------------------

    def _forward(
        self, session: _Session, tokens: mx.array, hidden: mx.array, position: int
    ) -> tuple[mx.array, mx.array]:
        head = self._head
        head._next_position = position
        logits_hidden, state = _forward_hidden(
            head, self._embed(tokens), hidden, tokens, session.cache
        )
        return logits_hidden[:, -1:], state[:, -1:]

    def _feed(
        self,
        session: _Session,
        rows: mx.array,
        tokens: list[int],
        position: int,
    ) -> None:
        """Append the pairs (rows[j], tokens[j]) at positions position + j."""
        if session.drafted:
            for entry in session.cache:
                entry.trim(session.drafted)
            session.drafted = 0
        session.seed = None
        if not tokens:
            return
        ids = mx.array([tokens], dtype=mx.int32)
        logits_hidden, state = self._forward(session, ids, rows[None], position)
        session.seed = (logits_hidden, state, position + len(tokens) - 1)

    def _draft(
        self, session: _Session, num_drafts: int, state: RequestState
    ) -> mx.array | None:
        """Greedy drafts under the request's presence and frequency penalties.

        The target samples from penalized logits, so a draft that repeats an
        output token would mostly be rejected; the drafts see the same
        penalties, counting earlier drafts as output.
        """
        if session.seed is None or num_drafts <= 0:
            return None
        sp = state.sampling_params
        counts = None
        if sp.presence_penalty or sp.frequency_penalty:
            output = state.token_ids[state.prompt_len :]
            vocab = self._vocab_size
            ids, freq = np.unique(
                np.array([t for t in output if 0 <= t < vocab], np.int64),
                return_counts=True,
            )
            counts = mx.zeros((vocab,), dtype=mx.float32)
            if ids.size:
                counts[mx.array(ids, dtype=mx.int32)] = mx.array(freq, mx.float32)

        def pick(logits_hidden: mx.array) -> mx.array:
            nonlocal counts
            logits = self._lm_head(logits_hidden)
            if counts is None:
                return mx.argmax(logits, axis=-1).astype(mx.int32)
            values = logits[0, 0, : counts.shape[0]].astype(mx.float32)
            values = values - sp.frequency_penalty * counts
            values = values - sp.presence_penalty * (counts > 0)
            token = mx.argmax(values).astype(mx.int32)
            counts = counts + (mx.arange(counts.shape[0]) == token)
            return token.reshape(1, 1)

        logits_hidden, hidden, position = session.seed
        token = pick(logits_hidden)
        drafts = [token]
        for step in range(1, num_drafts):
            logits_hidden, hidden = self._forward(
                session, token, hidden, position + step
            )
            session.drafted += 1
            token = pick(logits_hidden)
            drafts.append(token)
        return mx.concatenate(drafts, axis=1)[0]

    # -- per step ---------------------------------------------------------------

    def _session(self, req_id: str, *, fresh: bool) -> _Session:
        session = self._sessions.get(req_id)
        if session is None or fresh:
            session = _Session(cache=self._head.make_cache())
            self._sessions[req_id] = session
        return session

    def propose(self, ctx: ProposeContext) -> DraftTokenIds | None:
        for req_id in ctx.finished_req_ids:
            self._sessions.pop(req_id, None)
        hidden = self._capture.take()
        if hidden is None:
            return None
        if len(ctx.decode_reqs) + len(ctx.prefill_reqs) > self.max_batch:
            # Busy step: no drafts, and no feeds (each costs a head forward
            # per request). The head's caches would miss these positions.
            self._sessions.clear()
            return None
        controller = self._runner._spec_decode_controller
        cu = ctx.cu_seqlens

        for index, ((req_id, _), segment, committed) in enumerate(
            zip(ctx.decode_reqs, ctx.decode_segments, ctx.decode_token_ids, strict=True)
        ):
            if not committed:
                continue
            session = self._session(req_id, fresh=False)
            session.pending = None
            if segment.draft_token_ids:
                self.num_drafts += len(segment.draft_token_ids)
                self.num_accepted += len(committed) - 1
            start = cu[index]
            self._feed(
                session,
                hidden[start : start + len(committed)],
                list(committed),
                segment.cache_start_pos,
            )

        for index, (prefill, mode) in enumerate(
            zip(ctx.prefill_reqs, ctx.prefill_result_modes, strict=True)
        ):
            start = cu[ctx.num_decode_segments + index]
            end = cu[ctx.num_decode_segments + index + 1]
            rows = hidden[start:end]
            tokens = list(prefill.token_ids)
            position = prefill.start_pos
            session = self._session(prefill.req_id, fresh=position == 0)
            pending = session.pending
            session.pending = None
            if pending is not None and pending[1] == position - 1:
                rows = mx.concatenate([pending[0], rows], axis=0)
                position -= 1
            else:
                tokens = tokens[1:]
            if mode == "intermediate":
                session.pending = (rows[-1:], position + rows.shape[0] - 1)
                rows = rows[:-1]
            else:
                tokens.append(ctx.prefill_token_ids[index])
            self._feed(session, rows, tokens, position)

        if ctx.num_speculative_tokens <= 0:
            return None
        drafting = controller.draft_eligible_requests(
            ctx.decode_reqs,
            ctx.decode_token_ids,
            ctx.prefill_reqs,
            ctx.prefill_token_ids,
            ctx.prefill_result_modes,
            ctx.request_states,
        )
        req_ids: list[str] = []
        drafts: list[mx.array] = []
        for req_id, state in drafting:
            cap = ctx.num_speculative_tokens
            if ctx.draft_caps is not None and req_id in ctx.draft_caps:
                cap = min(cap, ctx.draft_caps[req_id])
            max_tokens = state.sampling_params.max_tokens
            if max_tokens is not None:
                # Verification also emits a correction or bonus token.
                cap = min(cap, max(0, max_tokens - state.generated_tokens - 1))
            session = self._sessions.get(req_id)
            draft = None if session is None else self._draft(session, cap, state)
            if draft is not None:
                req_ids.append(req_id)
                drafts.append(draft)
        self._steps += 1
        if self._steps % 500 == 0:
            logger.info(
                "Qwen4 MTP: %d drafts verified, %d accepted (%.1f%%)",
                self.num_drafts,
                self.num_accepted,
                100.0 * self.num_accepted / max(self.num_drafts, 1),
            )
        if not req_ids:
            return None
        mx.eval(*drafts)
        return DraftTokenIds(
            req_ids=req_ids, draft_token_ids=[draft.tolist() for draft in drafts]
        )

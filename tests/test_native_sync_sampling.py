# SPDX-License-Identifier: Apache-2.0
"""Tests for native sampling of rows with penalties or a structured-output mask."""

from collections import Counter

import mlx.core as mx
import numpy as np
import pytest
import torch
from vllm.model_executor.layers.utils import apply_penalties
from vllm.sampling_params import SamplingParams, StructuredOutputsParams

from vllm_metal.v1.sampling import Sampler
from vllm_metal.v1.sampling.torch_utils import make_tensor_with_pad
from vllm_metal.v1.sampling_batch import (
    SamplingBatch,
    native_sampling_key,
    sample_from_logits,
)
from vllm_metal.v1.structured_output import MetalStructuredOutputApplier

xgr = pytest.importorskip("xgrammar")

VOCAB_SIZE = 1000


def _logits(rows: int, seed: int = 0, vocab_size: int = VOCAB_SIZE) -> mx.array:
    return mx.random.normal((rows, vocab_size), key=mx.random.key(seed)) * 3


def _torch_penalized(logits, params, prompts, outputs) -> torch.Tensor:
    values = torch.tensor(logits.astype(mx.float32).tolist())
    vocab_size = values.shape[1]

    def padded(token_lists):
        return make_tensor_with_pad(
            token_lists,
            pad=vocab_size,
            device=torch.device("cpu"),
            dtype=torch.int64,
            pin_memory=False,
        )

    return apply_penalties(
        values,
        padded(prompts),
        padded(outputs),
        torch.tensor([sp.presence_penalty for sp in params]),
        torch.tensor([sp.frequency_penalty for sp in params]),
        torch.tensor([sp.repetition_penalty for sp in params]),
    )


def _key_factory(calls: list[int] | None = None):
    def next_key() -> mx.array:
        if calls is not None:
            calls.append(1)
        return native_sampling_key(0, len(calls or []), domain="engine")

    return next_key


class TestRowEligibility:
    def test_penalties_and_structured_outputs_qualify(self) -> None:
        params = SamplingParams(
            temperature=0.2,
            top_k=40,
            presence_penalty=2.0,
            frequency_penalty=0.5,
            repetition_penalty=1.1,
            structured_outputs=StructuredOutputsParams(choice=["yes", "no"]),
        )

        assert SamplingBatch.row_allows_native_sync(params, 0)
        # The deferred gate keeps excluding both: it cannot know the tokens.
        assert not SamplingBatch.params_allow_native_random([params])

    @pytest.mark.parametrize(
        "overrides",
        [
            {"logprobs": 5},
            {"logit_bias": {3: 2.0}},
            {"allowed_token_ids": [1, 2]},
            {"min_tokens": 4},
        ],
    )
    def test_rows_only_torch_can_serve_stay_out(self, overrides) -> None:
        params = SamplingParams(temperature=0.7, **overrides)

        assert not SamplingBatch.row_allows_native_sync(params, 0)

    def test_min_tokens_qualifies_once_reached(self) -> None:
        params = SamplingParams(temperature=0.7, min_tokens=4)

        assert SamplingBatch.row_allows_native_sync(params, 4)


class TestNativePenalties:
    def test_matches_vllm_penalties_per_row(self) -> None:
        logits = _logits(5)
        params = [
            SamplingParams(presence_penalty=2.0),
            SamplingParams(frequency_penalty=0.7, presence_penalty=-0.5),
            SamplingParams(repetition_penalty=1.3),
            SamplingParams(
                repetition_penalty=1.2, frequency_penalty=0.3, presence_penalty=1.5
            ),
            SamplingParams(),
        ]
        prompts = [[1, 2, 3], [4, 4, 9], [5, 6, 7, 5], [10, 11], [12]]
        outputs = [[7, 7, 8, 500], [9, 9, 9, 2], [], [11, 11, 600, 999], [1, 1]]

        native = torch.tensor(
            SamplingBatch.native_penalized_logits(
                logits, params, prompts, outputs
            ).tolist()
        )
        reference = _torch_penalized(logits, params, prompts, outputs)

        # Presence and frequency penalties are exact; the repetition penalty's
        # division may differ from torch's in the last bit.
        exact_rows = [0, 1, 4]
        assert torch.equal(native[exact_rows], reference[exact_rows])
        torch.testing.assert_close(native, reference, rtol=1e-6, atol=1e-6)
        assert not torch.equal(reference[2], torch.tensor(logits[2].tolist()))

    def test_no_penalty_batch_returns_float32_logits_unchanged(self) -> None:
        logits = _logits(2).astype(mx.bfloat16)

        native = SamplingBatch.native_penalized_logits(
            logits, [SamplingParams(), SamplingParams()], [[1], [2]], [[3], [4]]
        )

        assert native.dtype == mx.float32
        assert mx.array_equal(native, logits.astype(mx.float32))

    def test_long_histories_touch_only_seen_tokens(self) -> None:
        logits = _logits(2, seed=3)
        rng = np.random.default_rng(0)
        outputs = [rng.integers(0, VOCAB_SIZE, 700).tolist(), [5]]
        params = [SamplingParams(presence_penalty=2.0)] * 2

        native = SamplingBatch.native_penalized_logits(
            logits, params, [[1], [2]], outputs
        )
        reference = _torch_penalized(logits, params, [[1], [2]], outputs)

        assert torch.equal(torch.tensor(native.tolist()), reference)

    def test_repeated_long_histories_match_vllm_exactly(self) -> None:
        # Verify rows share a history that grows by one draft per row; counts
        # above one, a row without penalties between penalized rows, and
        # signed zeros must all come out as vLLM's full-vocabulary penalties.
        logits = _logits(4, seed=5)
        logits = mx.where(mx.arange(VOCAB_SIZE) % 97 == 0, -0.0, logits)
        rng = np.random.default_rng(1)
        history = rng.integers(0, 50, 3000).tolist()
        outputs = [history, history + [7], history + [7, 900], history[:10]]
        params = [
            SamplingParams(presence_penalty=2.0, frequency_penalty=0.1),
            SamplingParams(presence_penalty=2.0, frequency_penalty=0.1),
            SamplingParams(),
            SamplingParams(frequency_penalty=-0.3),
        ]
        prompts = [[1, 2]] * 4

        native = SamplingBatch.native_penalized_logits(logits, params, prompts, outputs)
        reference = _torch_penalized(logits, params, prompts, outputs)

        assert torch.equal(torch.tensor(native.tolist()), reference)
        assert np.array_equal(
            np.signbit(np.array(native[2])), np.signbit(np.array(logits[2]))
        )

    def test_ids_outside_the_vocabulary_are_ignored(self) -> None:
        logits = _logits(2, seed=6)
        params = [SamplingParams(presence_penalty=1.0, repetition_penalty=1.2)] * 2

        native = SamplingBatch.native_penalized_logits(
            logits, params, [[-1, 3], [VOCAB_SIZE]], [[VOCAB_SIZE + 5, 4], [-2]]
        )
        expected = SamplingBatch.native_penalized_logits(
            logits, params, [[3], []], [[4], []]
        )

        assert mx.array_equal(native, expected)


class TestSampleFromLogits:
    def test_greedy_rows_with_penalties_match_the_torch_sampler(self) -> None:
        logits = _logits(6, seed=1)
        params = [SamplingParams(temperature=0.0, presence_penalty=2.0)] * 6
        prompts = [[1, 2]] * 6
        # Penalize each row's current argmax so the answer has to move.
        outputs = [[int(mx.argmax(logits[i]).item())] for i in range(6)]

        def batch() -> SamplingBatch:
            return SamplingBatch(params, prompts, outputs, vocab_size=VOCAB_SIZE)

        torch_tokens = sample_from_logits(logits, batch(), Sampler()).token_ids
        native_tokens = sample_from_logits(
            logits, batch(), Sampler(), next_native_rng_key=_key_factory()
        ).token_ids

        assert native_tokens == torch_tokens
        assert all(t != o[0] for t, o in zip(native_tokens, outputs, strict=True))

    def test_penalized_batch_never_reaches_the_torch_sampler(self) -> None:
        class NoTorch(Sampler):
            def forward(self, *args, **kwargs):
                raise AssertionError("torch sampler used")

        params = [
            SamplingParams(temperature=0.2, top_k=40, presence_penalty=2.0),
            SamplingParams(
                temperature=0.7,
                top_k=20,
                top_p=0.8,
                presence_penalty=1.5,
                structured_outputs=StructuredOutputsParams(choice=["yes", "no"]),
            ),
            SamplingParams(temperature=0.0, top_k=40),
        ]
        batch = SamplingBatch(params, [[1]] * 3, [[2, 3]] * 3, vocab_size=VOCAB_SIZE)
        calls: list[int] = []

        result = sample_from_logits(
            _logits(3), batch, NoTorch(), next_native_rng_key=_key_factory(calls)
        )

        assert len(result.token_ids) == 3
        assert len(calls) == 1

    def test_presence_penalty_shapes_the_random_draw(self) -> None:
        # Two candidates; the penalty moves almost all mass to the unseen one.
        logits = mx.full((1, 16), -30.0)
        logits[0, 3] = 2.0
        logits[0, 5] = 1.0
        params = [SamplingParams(temperature=1.0, top_k=8, presence_penalty=2.0)]
        calls: list[int] = []
        next_key = _key_factory(calls)
        counts: Counter[int] = Counter()

        for _ in range(400):
            batch = SamplingBatch(params, [[0]], [[3]], vocab_size=16)
            counts[
                sample_from_logits(
                    logits, batch, Sampler(), next_native_rng_key=next_key
                ).token_ids[0]
            ] += 1

        # p(5) = e^1 / (e^0 + e^1) = 0.731 after the penalty, 0.269 before.
        assert set(counts) == {3, 5}
        assert 0.66 < counts[5] / 400 < 0.80

    def test_torch_only_row_is_sampled_alone(self) -> None:
        seen_rows: list[int] = []

        class Spy(Sampler):
            def forward(self, logits, *args, **kwargs):
                seen_rows.append(logits.shape[0])
                return super().forward(logits, *args, **kwargs)

        logits = _logits(4, seed=2)
        params = [
            SamplingParams(temperature=0.0, presence_penalty=2.0),
            SamplingParams(temperature=0.0, logprobs=3),
            SamplingParams(temperature=0.0, presence_penalty=2.0),
            SamplingParams(temperature=0.0, logit_bias={7: 100.0}),
        ]
        outputs = [[int(mx.argmax(logits[i]).item())] for i in range(4)]

        def batch() -> SamplingBatch:
            return SamplingBatch(params, [[1]] * 4, outputs, vocab_size=VOCAB_SIZE)

        reference = sample_from_logits(logits, batch(), Sampler())
        result = sample_from_logits(
            logits, batch(), Spy(), next_native_rng_key=_key_factory()
        )

        assert seen_rows == [2]
        assert result.token_ids == reference.token_ids
        assert result.token_ids[3] == 7
        assert result.logprobs is not None
        assert result.logprobs.logprob_token_ids.shape[0] == 4
        np.testing.assert_array_equal(
            result.logprobs.logprob_token_ids[1],
            reference.logprobs.slice_request(1, 1).logprob_token_ids[0],
        )

    def test_seeded_penalized_row_is_reproducible(self) -> None:
        logits = _logits(2, seed=4)
        params = [
            SamplingParams(temperature=1.0, top_k=40, presence_penalty=2.0, seed=11)
        ] * 2

        def draw() -> list[int]:
            batch = SamplingBatch(
                params, [[1]] * 2, [[2, 3]] * 2, vocab_size=VOCAB_SIZE
            )
            return sample_from_logits(
                logits, batch, Sampler(), next_native_rng_key=_key_factory()
            ).token_ids

        assert draw() == draw()


class TestDeviceGrammarBitmask:
    @pytest.mark.parametrize("vocab_size", [1000, 1024, 1031])
    @pytest.mark.parametrize("dtype", [mx.float32, mx.bfloat16])
    def test_matches_xgrammar(self, vocab_size: int, dtype) -> None:
        rng = np.random.default_rng(vocab_size)
        logits = _logits(5, seed=7, vocab_size=vocab_size).astype(dtype)[None]
        # The bitmask covers 1000 tokens (32 words), as a tokenizer smaller
        # than the model's output layer would give.
        bitmask = rng.integers(-(2**31), 2**31, size=(3, 32), dtype=np.int64).astype(
            np.int32
        )
        constrained = [(4, 0), (1, 2)]

        applier = MetalStructuredOutputApplier(mask_stride=1)
        masked = applier._apply_grammar_bitmask_to_rows(logits, bitmask, constrained)

        expected = torch.tensor(logits.astype(mx.float32).tolist())[0]
        for logit_row, bitmask_row in constrained:
            row = expected[logit_row : logit_row + 1].clone()
            xgr.apply_token_bitmask_inplace(
                row, torch.from_numpy(bitmask[bitmask_row : bitmask_row + 1])
            )
            expected[logit_row] = row[0]
        assert masked.dtype == dtype
        assert torch.equal(
            torch.tensor(masked.astype(mx.float32).tolist())[0], expected
        )

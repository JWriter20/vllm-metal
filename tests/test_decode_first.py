# SPDX-License-Identifier: Apache-2.0
"""Decode-first scheduling: what each engine step is allowed to carry."""

from types import SimpleNamespace

import pytest

from vllm_metal.v1 import decode_first
from vllm_metal.v1.decode_first import _DecodeFirst, install

_BUDGET = 8192


class _Base:
    """Stands in for vLLM's scheduler: records what each step was given."""

    def __init__(self) -> None:
        self.running: list[SimpleNamespace] = []
        self.num_waiting = 0
        self.max_num_scheduled_tokens = _BUDGET
        self.prefill_capacity_bound = True
        self.steps: list[SimpleNamespace] = []

    def _needs_no_more_steps(self, request) -> bool:
        return request.finishing

    def get_request_counts(self) -> tuple[int, int]:
        return len(self.running), self.num_waiting

    def schedule(self, throttle_prefills: bool = False):
        self.steps.append(
            SimpleNamespace(
                throttled=throttle_prefills and not self.prefill_capacity_bound,
                budget=self.max_num_scheduled_tokens,
                order=[request.name for request in self.running],
            )
        )
        return self.steps[-1]


class _Scheduler(_DecodeFirst, _Base):
    pass


def _request(name: str, *, prefill: bool, finishing: bool = False):
    return SimpleNamespace(
        name=name,
        is_prefill_chunk=prefill,
        finishing=finishing,
        # A decoding request has one token to compute; a prompt has many.
        num_tokens_with_spec=5000 if prefill else 101,
        num_output_placeholders=0,
        num_computed_tokens=0 if prefill else 100,
    )


@pytest.fixture
def scheduler(monkeypatch):
    def make(prefill_tokens: int, interval: int = 1) -> _Scheduler:
        monkeypatch.setenv(
            "VLLM_METAL_DECODE_FIRST_PREFILL_TOKENS", str(prefill_tokens)
        )
        monkeypatch.setenv("VLLM_METAL_DECODE_FIRST_INTERVAL", str(interval))
        return _Scheduler()

    return make


def test_prefill_keeps_the_whole_budget_while_nothing_decodes(scheduler) -> None:
    s = scheduler(512, interval=4)
    s.running = [_request("p", prefill=True)]
    s.num_waiting = 3

    for _ in range(3):
        step = s.schedule()
        assert (step.budget, step.throttled) == (_BUDGET, False)


def test_a_finishing_request_still_gets_short_steps_with_prefill(scheduler) -> None:
    # Its last tokens are in flight and reach the client with the next step,
    # which therefore stays short; a decode-only step would be empty.
    s = scheduler(512, interval=4)
    s.running = [
        _request("p", prefill=True),
        _request("last", prefill=False, finishing=True),
    ]

    for _ in range(3):
        step = s.schedule()
        assert (step.budget, step.throttled) == (512, False)
        assert step.order == ["last", "p"]


def test_decodes_go_first_and_prefill_gets_its_share_on_top(scheduler) -> None:
    s = scheduler(512)
    s.running = [
        _request("p1", prefill=True),
        _request("d1", prefill=False),
        _request("p2", prefill=True),
        _request("d2", prefill=False),
    ]

    step = s.schedule()

    assert step.order == ["d1", "d2", "p1", "p2"]
    assert step.budget == 2 + 512
    assert not step.throttled
    assert s.max_num_scheduled_tokens == _BUDGET


def test_waiting_prompts_count_as_pending_prefill(scheduler) -> None:
    s = scheduler(512)
    s.running = [_request("d", prefill=False)]

    assert s.schedule().budget == _BUDGET
    s.num_waiting = 1
    assert s.schedule().budget == 1 + 512


def test_only_every_nth_step_carries_prefill(scheduler) -> None:
    s = scheduler(256, interval=3)
    s.running = [_request("d", prefill=False), _request("p", prefill=True)]

    steps = [s.schedule() for _ in range(7)]

    assert [step.throttled for step in steps] == [
        False,
        True,
        True,
        False,
        True,
        True,
        False,
    ]
    assert {step.budget for step in steps if not step.throttled} == {1 + 256}


def test_a_prompt_arriving_after_decode_only_steps_starts_at_once(scheduler) -> None:
    s = scheduler(256, interval=4)
    s.running = [_request("d", prefill=False)]
    for _ in range(5):
        s.schedule()

    s.num_waiting = 1

    assert not s.schedule().throttled
    assert s.schedule().throttled


def _config(*, scheduler_cls=None, async_scheduling=True, chunked=True, pp=1):
    return SimpleNamespace(
        scheduler_config=SimpleNamespace(
            scheduler_cls=scheduler_cls,
            async_scheduling=async_scheduling,
            enable_chunked_prefill=chunked,
        ),
        parallel_config=SimpleNamespace(
            pipeline_parallel_size=pp, data_parallel_size=1
        ),
        diffusion_config=None,
    )


@pytest.mark.parametrize(
    "async_scheduling,expected",
    [(True, "DecodeFirstAsyncScheduler"), (False, "DecodeFirstScheduler")],
)
def test_install_follows_async_scheduling(monkeypatch, async_scheduling, expected):
    monkeypatch.setenv("VLLM_METAL_DECODE_FIRST_PREFILL_TOKENS", "512")
    config = _config(async_scheduling=async_scheduling)

    assert install(config)

    path = config.scheduler_config.scheduler_cls
    assert path == f"vllm_metal.v1.decode_first.{expected}"
    assert getattr(decode_first, expected).__mro__[1] is _DecodeFirst
    # The platform hook runs again after the engine sizes the KV cache.
    config.scheduler_config.async_scheduling = not async_scheduling
    assert install(config)
    assert config.scheduler_config.scheduler_cls != path


@pytest.mark.parametrize(
    "prefill_tokens,overrides,expected",
    [
        ("0", {}, None),
        ("512", {"scheduler_cls": "mod.Custom"}, "mod.Custom"),
        ("512", {"pp": 2}, None),
        ("512", {"chunked": False}, None),
        # Ours from an earlier run of the hook, no longer applicable.
        (
            "512",
            {
                "scheduler_cls": "vllm_metal.v1.decode_first.DecodeFirstScheduler",
                "pp": 2,
            },
            None,
        ),
    ],
)
def test_install_leaves_other_configurations_alone(
    monkeypatch, prefill_tokens, overrides, expected
):
    monkeypatch.setenv("VLLM_METAL_DECODE_FIRST_PREFILL_TOKENS", prefill_tokens)
    config = _config(**overrides)

    assert not install(config)

    assert config.scheduler_config.scheduler_cls == expected

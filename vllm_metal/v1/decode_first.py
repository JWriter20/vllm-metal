# SPDX-License-Identifier: Apache-2.0
"""Decode-first scheduling: bound how long a prefill holds up running decodes.

vLLM fills each engine step with as many prompt tokens as the token budget
allows. On one Apple GPU a step runs as long as its tokens take, so every
request that is already generating waits out the whole prefill: seconds for a
long prompt. A smaller ``--max-num-batched-tokens`` shortens the wait but also
cuts every prefill into small steps when nothing is decoding, and a prefill
ahead of the decodes in the running list can still take the whole budget.

With ``VLLM_METAL_DECODE_FIRST_PREFILL_TOKENS`` set, while any request is
decoding:

- decoding requests are scheduled first, so every step carries their tokens;
- a step carries at most that many prefill tokens on top of them;
- only every ``VLLM_METAL_DECODE_FIRST_INTERVAL``-th step carries prefill
  tokens at all; the steps in between decode alone.

While nothing is decoding, prefill uses the whole token budget as before.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from vllm.v1.core.sched.async_scheduler import AsyncScheduler
from vllm.v1.core.sched.scheduler import Scheduler

import vllm_metal.envs as envs

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.v1.core.sched.output import SchedulerOutput

_MODULE = __name__


class _DecodeFirst:
    """Mixin over vLLM's scheduler; see the module docstring."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._prefill_tokens = envs.VLLM_METAL_DECODE_FIRST_PREFILL_TOKENS
        self._prefill_interval = envs.VLLM_METAL_DECODE_FIRST_INTERVAL
        # Decode-only steps since the last step that could carry prefill. A
        # prompt arriving after a run of them starts at once.
        self._decode_only_steps = self._prefill_interval

    def schedule(self, throttle_prefills: bool = False) -> SchedulerOutput:
        decoding = [r for r in self.running if not r.is_prefill_chunk]
        _, num_waiting = self.get_request_counts()
        prefill_pending = num_waiting > 0 or len(decoding) < len(self.running)
        if not decoding or not prefill_pending:
            self._decode_only_steps = self._prefill_interval
            return super().schedule(throttle_prefills)

        # A request whose last tokens are in flight is scheduled no further,
        # but the decode pipeline delivers a step's tokens with the next
        # step: that one must stay short too, and cannot be empty.
        scheduled = [r for r in decoding if not self._needs_no_more_steps(r)]
        if scheduled and self._decode_only_steps < self._prefill_interval - 1:
            self._decode_only_steps += 1
            # vLLM skips prefill on a throttled step unless its last prefill
            # step left requests waiting, which is the case to bound here.
            self.prefill_capacity_bound = False
            return super().schedule(True)

        self._decode_only_steps = 0
        # Stable: decoding requests first, each group in admission order.
        self.running.sort(key=lambda request: request.is_prefill_chunk)
        decode_tokens = sum(
            max(
                request.num_tokens_with_spec
                + request.num_output_placeholders
                - request.num_computed_tokens,
                0,
            )
            for request in scheduled
        )
        budget = self.max_num_scheduled_tokens
        self.max_num_scheduled_tokens = min(
            budget, decode_tokens + self._prefill_tokens
        )
        try:
            return super().schedule(throttle_prefills)
        finally:
            self.max_num_scheduled_tokens = budget


class DecodeFirstScheduler(_DecodeFirst, Scheduler):
    pass


class DecodeFirstAsyncScheduler(_DecodeFirst, AsyncScheduler):
    pass


def install(vllm_config: VllmConfig) -> bool:
    """Select the decode-first scheduler if it is configured and applies.

    Leaves a scheduler class the user chose alone, and the configurations
    whose schedulers pace steps themselves.
    """
    scheduler_config = vllm_config.scheduler_config
    chosen = scheduler_config.scheduler_cls
    ours = isinstance(chosen, str) and chosen.startswith(_MODULE + ".")
    if chosen is not None and not ours:
        return False
    parallel_config = vllm_config.parallel_config
    applies = (
        envs.VLLM_METAL_DECODE_FIRST_PREFILL_TOKENS > 0
        and scheduler_config.enable_chunked_prefill
        and vllm_config.diffusion_config is None
        and parallel_config.pipeline_parallel_size == 1
        and parallel_config.data_parallel_size == 1
    )
    if not applies:
        if ours:
            scheduler_config.scheduler_cls = None
        return False
    name = (
        DecodeFirstAsyncScheduler
        if scheduler_config.async_scheduling
        else DecodeFirstScheduler
    ).__name__
    scheduler_config.scheduler_cls = f"{_MODULE}.{name}"
    return True

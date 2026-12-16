# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from collections.abc import Callable
from typing import Literal
from unittest.mock import Mock, patch

import pytest
import torch

from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.kv_cache_interface import (
    KVCacheConfig,
    KVCacheGroupSpec,
    MLAAttentionSpec,
    SlidingWindowMLASpec,
)
from vllm.v1.outputs import (
    KVHoleRecoveryPlan,
    KVPipelinedRecoveryCompletion,
    KVPipelinedRecoveryRegistration,
)
from vllm.v1.request import FinishReason, Request, RequestStatus

from .utils import (
    create_model_runner_output,
    create_request,
    create_scheduler,
    create_vllm_config,
    make_kv_cache_config,
)


def _make_get_num_new_matched_tokens(
    req_num_new_matched_tokens: dict[str, int],
    async_load,
) -> Callable[[Request, int], tuple[int, bool]]:
    def get_num_new_matched_tokens(request: Request, _: int) -> tuple[int, bool]:
        value = req_num_new_matched_tokens.get(request.request_id, 0)
        return value, async_load

    return get_num_new_matched_tokens


def _schedule_until(scheduler: Scheduler, request: Request, target_tokens: int) -> int:
    total_scheduled = 0
    while request.num_computed_tokens < target_tokens:
        output = scheduler.schedule()
        total_scheduled += output.num_scheduled_tokens[request.request_id]
    assert request.num_computed_tokens == target_tokens
    return total_scheduled


def test_running_request_recomputes_hole_then_skips_loaded_suffix(
    scheduler: Scheduler,
):
    request = create_request(num_tokens=64 * scheduler.block_size)
    scheduler.add_request(request)
    assert scheduler.waiting.pop_request() is request
    request.status = RequestStatus.RUNNING
    request.num_computed_tokens = 16 * scheduler.block_size
    scheduler.running.append(request)
    scheduler._register_kv_hole_recovery_plans(
        [
            KVHoleRecoveryPlan(
                request_id=request.request_id,
                recoverable_end=48 * scheduler.block_size,
                holes=[(16 * scheduler.block_size, 32 * scheduler.block_size)],
                loaded_ranges=[(32 * scheduler.block_size, 48 * scheduler.block_size)],
            )
        ]
    )

    first_hole_tokens = _schedule_until(scheduler, request, 32 * scheduler.block_size)
    assert first_hole_tokens == 16 * scheduler.block_size
    assert request.num_computed_tokens == 32 * scheduler.block_size

    advanced = scheduler._advance_kv_hole_recovery(request, request.num_computed_tokens)
    assert advanced == 48 * scheduler.block_size
    tail_tokens = _schedule_until(scheduler, request, 64 * scheduler.block_size)
    assert tail_tokens == 16 * scheduler.block_size
    assert request.num_computed_tokens == 64 * scheduler.block_size
    assert request.request_id not in scheduler._kv_hole_recovery_plans


def test_sequential_full_prompt_recovery_schedules_first_token(scheduler: Scheduler):
    request = create_request(num_tokens=5 * scheduler.block_size)
    scheduler.add_request(request)
    initial_output = scheduler.schedule()
    initial_result = create_model_runner_output([request])
    initial_result.sampled_token_ids = [[]]
    scheduler.update_from_output(initial_output, initial_result)

    suffix_start = 2 * scheduler.block_size
    request.num_computed_tokens = suffix_start
    scheduler._register_kv_hole_recovery_plans(
        [
            KVHoleRecoveryPlan(
                request_id=request.request_id,
                recoverable_end=request.num_prompt_tokens,
                holes=[],
                loaded_ranges=[(suffix_start, request.num_prompt_tokens)],
            )
        ]
    )

    assert scheduler._advance_kv_hole_recovery(request, suffix_start) == (
        request.num_prompt_tokens - 1
    )
    first_token_output = scheduler.schedule()
    assert first_token_output.num_scheduled_tokens[request.request_id] == 1


def test_running_request_repeats_alternating_hole_recovery(
    scheduler: Scheduler,
):
    request = create_request(num_tokens=80 * scheduler.block_size)
    scheduler.add_request(request)
    assert scheduler.waiting.pop_request() is request
    request.status = RequestStatus.RUNNING
    request.num_computed_tokens = 16 * scheduler.block_size
    scheduler.running.append(request)
    scheduler._register_kv_hole_recovery_plans(
        [
            KVHoleRecoveryPlan(
                request_id=request.request_id,
                recoverable_end=64 * scheduler.block_size,
                holes=[
                    (16 * scheduler.block_size, 32 * scheduler.block_size),
                    (48 * scheduler.block_size, 56 * scheduler.block_size),
                ],
                loaded_ranges=[
                    (32 * scheduler.block_size, 48 * scheduler.block_size),
                    (56 * scheduler.block_size, 64 * scheduler.block_size),
                ],
            )
        ]
    )

    first_hole_tokens = _schedule_until(scheduler, request, 32 * scheduler.block_size)
    assert first_hole_tokens == 16 * scheduler.block_size
    assert request.num_computed_tokens == 32 * scheduler.block_size

    first_advance = scheduler._advance_kv_hole_recovery(
        request, request.num_computed_tokens
    )
    assert first_advance == 48 * scheduler.block_size
    second_hole_tokens = _schedule_until(scheduler, request, 56 * scheduler.block_size)
    assert second_hole_tokens == 8 * scheduler.block_size
    assert request.num_computed_tokens == 56 * scheduler.block_size

    second_advance = scheduler._advance_kv_hole_recovery(
        request, request.num_computed_tokens
    )
    assert second_advance == 64 * scheduler.block_size
    tail_tokens = _schedule_until(scheduler, request, 80 * scheduler.block_size)
    assert tail_tokens == 16 * scheduler.block_size
    assert request.num_computed_tokens == 80 * scheduler.block_size
    assert request.request_id not in scheduler._kv_hole_recovery_plans


def _set_up_v2_sync_hole_recovery(
    tmp_path,
    alternating: bool = False,
    with_plan: bool = True,
    batched_segment: bool = False,
    pipelined_segment: bool = False,
):
    (tmp_path / "config.json").write_text(
        '{"architectures": ["OPTForCausalLM"], "model_type": "opt"}'
    )
    scheduler = create_scheduler(
        create_vllm_config(
            model=str(tmp_path),
            kv_load_failure_policy="recompute",
            kv_connector_extra_config=(
                {
                    "kv_hole_recovery_execution": (
                        "pipelined_segment"
                        if pipelined_segment
                        else "batched_segment"
                    ),
                    "kv_hole_recovery_group_size": 4,
                }
                if batched_segment or pipelined_segment
                else None
            ),
        )
    )
    # VllmConfig rejects Model Runner V2 on CPU-only test hosts because it
    # requires Triton. The scheduler branch itself is device independent.
    scheduler.use_v2_model_runner = True

    block_size = scheduler.block_size
    request = create_request(num_tokens=6 * block_size)
    scheduler.add_request(request)
    scheduler.connector = Mock()
    scheduler.connector.get_num_new_matched_tokens.side_effect = (
        _make_get_num_new_matched_tokens(
            {request.request_id: 5 * block_size}, async_load=False
        )
    )
    scheduler.connector.request_finished.return_value = (False, None)
    scheduler.connector.take_events.return_value = ()

    initial_output = scheduler.schedule()
    original_block_ids = scheduler.kv_cache_manager.get_block_ids(request.request_id)
    failed_block_ids = {original_block_ids[0][1]}
    if alternating:
        failed_block_ids.add(original_block_ids[0][3])
    worker_output = create_model_runner_output(
        [request], invalid_block_ids=failed_block_ids
    )
    assert worker_output.kv_connector_output is not None
    holes = [(block_size, 2 * block_size)]
    loaded_ranges = [(2 * block_size, 5 * block_size)]
    if alternating:
        holes = [
            (block_size, 2 * block_size),
            (3 * block_size, 4 * block_size),
        ]
        loaded_ranges = [
            (2 * block_size, 3 * block_size),
            (4 * block_size, 5 * block_size),
        ]
    if with_plan:
        worker_output.kv_connector_output.hole_recovery_plans = [
            KVHoleRecoveryPlan(
                request_id=request.request_id,
                recoverable_end=5 * block_size,
                holes=holes,
                loaded_ranges=loaded_ranges,
            )
        ]
    if pipelined_segment:
        worker_output.kv_connector_output.pipelined_recovery_registrations = [
            KVPipelinedRecoveryRegistration(
                request_id=request.request_id,
                pipeline_id=request.request_id,
                expected_range=(0, 5 * block_size),
                first_failed_range=(block_size, 2 * block_size),
                reserved_end=5 * block_size,
            )
        ]
    scheduler.update_from_output(initial_output, worker_output)
    return scheduler, request, original_block_ids


@pytest.mark.skip_global_cleanup
def test_v2_pipelined_recovery_commits_actual_completion_atomically(tmp_path):
    scheduler, request, original_block_ids = _set_up_v2_sync_hole_recovery(
        tmp_path,
        alternating=True,
        with_plan=False,
        pipelined_segment=True,
    )
    block_size = scheduler.block_size

    output = scheduler.schedule()
    plan = output.ranged_prefill_plans[request.request_id]
    assert plan.pipeline_id == request.request_id
    assert plan.ranges == ((block_size, 2 * block_size),)
    assert output.model_runner_reset_req_ids == {request.request_id}
    assert output.scheduled_new_reqs[0].block_ids == original_block_ids
    assert request.num_computed_tokens == block_size

    worker_output = create_model_runner_output([request])
    worker_output.sampled_token_ids = [[]]
    worker_output.pipelined_prefill_completed = {
        request.request_id: KVPipelinedRecoveryCompletion(
            execution_id=plan.execution_id,
            holes=[
                (block_size, 2 * block_size),
                (3 * block_size, 4 * block_size),
            ],
            loaded_ranges=[
                (2 * block_size, 3 * block_size),
                (4 * block_size, 5 * block_size),
            ],
            recoverable_end=5 * block_size,
            recomputed_tokens=2 * block_size,
            group_count=1,
        )
    }
    scheduler.update_from_output(output, worker_output)

    assert request.num_computed_tokens == 5 * block_size
    assert request.request_id not in scheduler._kv_hole_recovery_plans
    assert request.request_id not in scheduler._ranged_recovery_states


@pytest.mark.skip_global_cleanup
@pytest.mark.parametrize("execution", ["pipelined_segment", "batched_segment"])
def test_v2_full_prompt_hole_recovery_schedules_first_token(tmp_path, execution):
    (tmp_path / "config.json").write_text(
        '{"architectures": ["OPTForCausalLM"], "model_type": "opt"}'
    )
    scheduler = create_scheduler(
        create_vllm_config(
            model=str(tmp_path),
            kv_load_failure_policy="recompute",
            kv_connector_extra_config={
                "kv_hole_recovery_execution": execution,
                "kv_hole_recovery_group_size": 4,
            },
        )
    )
    scheduler.use_v2_model_runner = True
    block_size = scheduler.block_size
    request = create_request(num_tokens=5 * block_size)
    scheduler.add_request(request)
    initial_output = scheduler.schedule()
    block_ids = scheduler.kv_cache_manager.get_block_ids(request.request_id)
    failed_output = create_model_runner_output(
        [request], invalid_block_ids={block_ids[0][1]}
    )
    failed_output.sampled_token_ids = [[]]
    assert failed_output.kv_connector_output is not None
    if execution == "pipelined_segment":
        failed_output.kv_connector_output.pipelined_recovery_registrations = [
            KVPipelinedRecoveryRegistration(
                request_id=request.request_id,
                pipeline_id=request.request_id,
                expected_range=(0, request.num_prompt_tokens),
                first_failed_range=(block_size, 2 * block_size),
                reserved_end=request.num_prompt_tokens,
            )
        ]
    else:
        failed_output.kv_connector_output.hole_recovery_plans = [
            KVHoleRecoveryPlan(
                request_id=request.request_id,
                recoverable_end=request.num_prompt_tokens,
                holes=[(block_size, 2 * block_size)],
                loaded_ranges=[(2 * block_size, request.num_prompt_tokens)],
            )
        ]
    scheduler.update_from_output(initial_output, failed_output)

    recovery_output = scheduler.schedule()
    recovery_result = create_model_runner_output([request])
    recovery_result.sampled_token_ids = [[]]
    if execution == "pipelined_segment":
        plan = recovery_output.ranged_prefill_plans[request.request_id]
        recovery_result.pipelined_prefill_completed = {
            request.request_id: KVPipelinedRecoveryCompletion(
                execution_id=plan.execution_id,
                holes=[(block_size, 2 * block_size)],
                loaded_ranges=[(2 * block_size, request.num_prompt_tokens)],
                recoverable_end=request.num_prompt_tokens,
                recomputed_tokens=block_size,
                group_count=1,
            )
        }
    else:
        plan = recovery_output.ranged_prefill_plans[request.request_id]
        recovery_result.ranged_prefill_completed = {
            request.request_id: plan.execution_id
        }
    scheduler.update_from_output(recovery_output, recovery_result)

    assert request.num_computed_tokens == request.num_prompt_tokens - 1
    first_token_output = scheduler.schedule()
    assert first_token_output.num_scheduled_tokens[request.request_id] == 1
    assert first_token_output.model_runner_reset_req_ids == {request.request_id}
    scheduler.update_from_output(
        first_token_output, create_model_runner_output([request], token_id=7)
    )
    assert request.num_output_tokens == 1
    assert request.request_id not in scheduler._kv_hole_recovery_completed_at


@pytest.mark.skip_global_cleanup
def test_v2_pipelined_recovery_rejects_stale_completion(tmp_path):
    scheduler, request, _ = _set_up_v2_sync_hole_recovery(
        tmp_path, with_plan=False, pipelined_segment=True
    )
    output = scheduler.schedule()
    plan = output.ranged_prefill_plans[request.request_id]
    worker_output = create_model_runner_output([request])
    worker_output.sampled_token_ids = [[]]
    worker_output.pipelined_prefill_completed = {
        request.request_id: KVPipelinedRecoveryCompletion(
            execution_id=plan.execution_id + 1,
            recoverable_end=5 * scheduler.block_size,
        )
    }
    with pytest.raises(RuntimeError, match="Stale pipelined recovery completion"):
        scheduler.update_from_output(output, worker_output)


def _set_up_v2_multi_ranged_recovery(
    tmp_path,
    *,
    num_holes: int = 2,
    num_requests: int = 2,
    max_num_batched_tokens: int | None = None,
):
    (tmp_path / "config.json").write_text(
        '{"architectures": ["OPTForCausalLM"], "model_type": "opt"}'
    )
    config_kwargs = {}
    if max_num_batched_tokens is not None:
        config_kwargs["max_num_batched_tokens"] = max_num_batched_tokens
    scheduler = create_scheduler(
        create_vllm_config(
            model=str(tmp_path),
            kv_load_failure_policy="recompute",
            kv_connector_extra_config={
                "kv_hole_recovery_execution": "batched_segment",
                "kv_hole_recovery_group_size": 4,
            },
            **config_kwargs,
        )
    )
    scheduler.use_v2_model_runner = True
    block_size = scheduler.block_size
    recoverable_blocks = 2 * num_holes + 1
    requests = [
        create_request(num_tokens=(recoverable_blocks + 1) * block_size)
        for _ in range(num_requests)
    ]
    for request in requests:
        scheduler.add_request(request)
    scheduler.connector = Mock()
    scheduler.connector.get_num_new_matched_tokens.side_effect = (
        _make_get_num_new_matched_tokens(
            {
                request.request_id: recoverable_blocks * block_size
                for request in requests
            },
            async_load=False,
        )
    )
    scheduler.connector.request_finished.return_value = (False, None)
    scheduler.connector.take_events.return_value = ()

    initial_output = scheduler.schedule()
    original_block_ids = {
        request.request_id: scheduler.kv_cache_manager.get_block_ids(request.request_id)
        for request in requests
    }
    invalid_block_ids = {
        original_block_ids[request.request_id][0][hole_index]
        for request in requests
        for hole_index in range(1, 2 * num_holes, 2)
    }
    worker_output = create_model_runner_output(
        requests, invalid_block_ids=invalid_block_ids
    )
    assert worker_output.kv_connector_output is not None
    holes = [
        (index * block_size, (index + 1) * block_size)
        for index in range(1, 2 * num_holes, 2)
    ]
    loaded_ranges = [
        ((index + 1) * block_size, (index + 2) * block_size)
        for index in range(1, 2 * num_holes, 2)
    ]
    worker_output.kv_connector_output.hole_recovery_plans = [
        KVHoleRecoveryPlan(
            request_id=request.request_id,
            recoverable_end=recoverable_blocks * block_size,
            holes=list(holes),
            loaded_ranges=list(loaded_ranges),
        )
        for request in requests
    ]
    scheduler.update_from_output(initial_output, worker_output)
    return scheduler, requests, original_block_ids


@pytest.mark.skip_global_cleanup
def test_v2_hole_recovery_rebuilds_worker_state_without_freeing_suffix(
    tmp_path,
):
    scheduler, request, original_block_ids = _set_up_v2_sync_hole_recovery(tmp_path)
    block_size = scheduler.block_size

    assert request.num_computed_tokens == block_size
    assert request.request_id in scheduler._model_runner_reset_req_ids
    assert scheduler.kv_cache_manager.get_block_ids(request.request_id) == (
        original_block_ids
    )

    recovery_output = scheduler.schedule()
    assert recovery_output.model_runner_reset_req_ids == {request.request_id}
    assert recovery_output.scheduled_cached_reqs.req_ids == []
    assert len(recovery_output.scheduled_new_reqs) == 1
    rebuilt = recovery_output.scheduled_new_reqs[0]
    assert rebuilt.req_id == request.request_id
    assert rebuilt.num_computed_tokens == block_size
    assert rebuilt.block_ids == original_block_ids
    assert recovery_output.num_scheduled_tokens[request.request_id] == block_size
    assert request.request_id not in scheduler._model_runner_reset_req_ids


@pytest.mark.skip_global_cleanup
def test_v2_full_recompute_rebuilds_worker_state_without_recovery_plan(tmp_path):
    scheduler, request, original_block_ids = _set_up_v2_sync_hole_recovery(
        tmp_path, with_plan=False
    )
    block_size = scheduler.block_size

    assert request.num_computed_tokens == block_size
    assert request.request_id not in scheduler._kv_hole_recovery_plans
    assert request.request_id in scheduler._model_runner_reset_req_ids

    recompute_output = scheduler.schedule()
    assert recompute_output.model_runner_reset_req_ids == {request.request_id}
    assert recompute_output.scheduled_cached_reqs.req_ids == []
    assert len(recompute_output.scheduled_new_reqs) == 1
    rebuilt = recompute_output.scheduled_new_reqs[0]
    assert rebuilt.req_id == request.request_id
    assert rebuilt.num_computed_tokens == block_size
    assert rebuilt.block_ids == original_block_ids


@pytest.mark.skip_global_cleanup
def test_v2_hole_recovery_keeps_reset_pending_until_request_is_scheduled(
    tmp_path,
):
    scheduler, request, _ = _set_up_v2_sync_hole_recovery(tmp_path)
    scheduler.max_num_scheduled_tokens = 0

    empty_output = scheduler.schedule()
    assert not empty_output.num_scheduled_tokens
    assert not empty_output.model_runner_reset_req_ids
    assert request.request_id in scheduler._model_runner_reset_req_ids

    scheduler.max_num_scheduled_tokens = (
        scheduler.scheduler_config.max_num_batched_tokens
    )
    recovery_output = scheduler.schedule()
    assert recovery_output.model_runner_reset_req_ids == {request.request_id}


@pytest.mark.skip_global_cleanup
def test_hole_recovery_rejects_output_before_plan_completion(
    tmp_path,
):
    scheduler, request, _ = _set_up_v2_sync_hole_recovery(tmp_path)
    recovery_output = scheduler.schedule()

    with pytest.raises(
        RuntimeError, match="produced output before KV hole recovery completed"
    ):
        scheduler.update_from_output(
            recovery_output, create_model_runner_output([request], token_id=7)
        )


@pytest.mark.skip_global_cleanup
def test_hole_recovery_allows_output_only_after_suffix_advance(tmp_path):
    scheduler, request, _ = _set_up_v2_sync_hole_recovery(tmp_path)
    block_size = scheduler.block_size

    hole_output = scheduler.schedule()
    no_sample = create_model_runner_output([request])
    no_sample.sampled_token_ids = [[]]
    scheduler.update_from_output(hole_output, no_sample)
    assert request.num_computed_tokens == 2 * block_size
    assert request.request_id in scheduler._kv_hole_recovery_plans

    tail_output = scheduler.schedule()
    # The final prompt block and the first decode position share this step.
    assert tail_output.num_scheduled_tokens[request.request_id] == block_size + 1
    assert tail_output.model_runner_reset_req_ids == {request.request_id}
    assert tail_output.scheduled_cached_reqs.req_ids == []
    assert tail_output.scheduled_new_reqs[0].num_computed_tokens == 5 * block_size
    assert request.request_id not in scheduler._kv_hole_recovery_plans
    assert request.request_id in scheduler._kv_hole_recovery_completed_at

    scheduler.update_from_output(
        tail_output, create_model_runner_output([request], token_id=7)
    )
    assert request.request_id not in scheduler._kv_hole_recovery_completed_at


@pytest.mark.skip_global_cleanup
def test_v2_alternating_recovery_resets_after_each_suffix_advance(tmp_path):
    scheduler, request, _ = _set_up_v2_sync_hole_recovery(tmp_path, alternating=True)
    block_size = scheduler.block_size

    first_hole = scheduler.schedule()
    assert first_hole.model_runner_reset_req_ids == {request.request_id}
    no_sample = create_model_runner_output([request])
    no_sample.sampled_token_ids = [[]]
    scheduler.update_from_output(first_hole, no_sample)

    second_hole = scheduler.schedule()
    assert second_hole.model_runner_reset_req_ids == {request.request_id}
    assert second_hole.scheduled_new_reqs[0].num_computed_tokens == 3 * block_size
    assert second_hole.num_scheduled_tokens[request.request_id] == block_size
    no_sample = create_model_runner_output([request])
    no_sample.sampled_token_ids = [[]]
    scheduler.update_from_output(second_hole, no_sample)

    tail = scheduler.schedule()
    assert tail.model_runner_reset_req_ids == {request.request_id}
    assert tail.scheduled_new_reqs[0].num_computed_tokens == 5 * block_size


@pytest.mark.skip_global_cleanup
def test_v2_batched_segment_schedules_all_holes_atomically(tmp_path):
    scheduler, request, original_block_ids = _set_up_v2_sync_hole_recovery(
        tmp_path, alternating=True, batched_segment=True
    )
    block_size = scheduler.block_size

    ranged_output = scheduler.schedule()
    plan = ranged_output.ranged_prefill_plans[request.request_id]
    assert plan.ranges == (
        (block_size, 2 * block_size),
        (3 * block_size, 4 * block_size),
    )
    assert plan.num_tokens == 2 * block_size
    assert plan.block_ids == tuple(tuple(group) for group in original_block_ids)
    assert plan.range_groups == (plan.ranges,)
    assert ranged_output.num_scheduled_tokens[request.request_id] == 2 * block_size
    assert request.num_computed_tokens == block_size
    assert ranged_output.model_runner_reset_req_ids == {request.request_id}
    assert ranged_output.scheduled_new_reqs[0].block_ids == original_block_ids

    worker_output = create_model_runner_output([request])
    worker_output.sampled_token_ids = [[]]
    worker_output.ranged_prefill_completed = {request.request_id: plan.execution_id}
    scheduler.update_from_output(ranged_output, worker_output)

    assert request.num_computed_tokens == 5 * block_size
    assert request.request_id not in scheduler._kv_hole_recovery_plans


@pytest.mark.skip_global_cleanup
def test_v2_batched_segment_rejects_stale_completion(tmp_path):
    scheduler, request, _ = _set_up_v2_sync_hole_recovery(
        tmp_path, alternating=True, batched_segment=True
    )
    ranged_output = scheduler.schedule()
    plan = ranged_output.ranged_prefill_plans[request.request_id]
    worker_output = create_model_runner_output([request])
    worker_output.sampled_token_ids = [[]]
    worker_output.ranged_prefill_completed = {request.request_id: plan.execution_id + 1}

    with pytest.raises(RuntimeError, match="Stale ranged-prefill completion"):
        scheduler.update_from_output(ranged_output, worker_output)


@pytest.mark.skip_global_cleanup
def test_v2_batched_segment_rejects_missing_multi_request_ack(tmp_path):
    scheduler, requests, _ = _set_up_v2_multi_ranged_recovery(tmp_path)
    ranged_output = scheduler.schedule()
    first_request = requests[0]
    worker_output = create_model_runner_output(requests)
    worker_output.sampled_token_ids = [[], []]
    worker_output.ranged_prefill_completed = {
        first_request.request_id: ranged_output.ranged_prefill_plans[
            first_request.request_id
        ].execution_id
    }

    with pytest.raises(RuntimeError, match="acknowledgement mismatch"):
        scheduler.update_from_output(ranged_output, worker_output)


@pytest.mark.skip_global_cleanup
def test_v2_batched_segment_worker_rejection_falls_back_sequential(tmp_path):
    scheduler, request, _ = _set_up_v2_sync_hole_recovery(
        tmp_path, alternating=True, batched_segment=True
    )
    block_size = scheduler.block_size
    ranged_output = scheduler.schedule()
    worker_output = create_model_runner_output([request])
    worker_output.sampled_token_ids = [[]]
    worker_output.ranged_prefill_rejected = {request.request_id: "unsupported"}
    scheduler.update_from_output(ranged_output, worker_output)

    sequential_output = scheduler.schedule()
    assert request.request_id not in sequential_output.ranged_prefill_plans
    assert sequential_output.num_scheduled_tokens[request.request_id] == block_size


@pytest.mark.skip_global_cleanup
def test_v2_batched_segment_budget_falls_back_sequential(tmp_path):
    scheduler, request, _ = _set_up_v2_sync_hole_recovery(
        tmp_path, alternating=True, batched_segment=True
    )
    block_size = scheduler.block_size
    scheduler.max_num_scheduled_tokens = block_size

    output = scheduler.schedule()

    assert request.request_id not in output.ranged_prefill_plans
    assert output.num_scheduled_tokens[request.request_id] == block_size


@pytest.mark.skip_global_cleanup
def test_v2_batched_segment_batches_two_requests_and_prioritizes_recovery(tmp_path):
    scheduler, requests, original_block_ids = _set_up_v2_multi_ranged_recovery(tmp_path)
    block_size = scheduler.block_size

    # A higher-position normal request must not run while ranged recovery is ready.
    normal_request = create_request(num_tokens=2 * block_size)
    normal_request.status = RequestStatus.RUNNING
    scheduler.running.insert(0, normal_request)

    output = scheduler.schedule()
    assert set(output.ranged_prefill_plans) == {
        request.request_id for request in requests
    }
    assert normal_request.request_id not in output.num_scheduled_tokens
    assert output.model_runner_reset_req_ids == {
        request.request_id for request in requests
    }
    assert {request.req_id for request in output.scheduled_new_reqs} == {
        request.request_id for request in requests
    }
    assert sum(output.num_scheduled_tokens.values()) == 4 * block_size
    for request in requests:
        plan = output.ranged_prefill_plans[request.request_id]
        assert plan.is_final_slice
        assert plan.group_start_index == 0
        assert plan.group_end_index == plan.total_group_count == 1
        rebuilt = next(
            item
            for item in output.scheduled_new_reqs
            if item.req_id == request.request_id
        )
        assert rebuilt.block_ids == original_block_ids[request.request_id]

    worker_output = create_model_runner_output(requests)
    worker_output.sampled_token_ids = [[], []]
    worker_output.ranged_prefill_completed = {
        request_id: plan.execution_id
        for request_id, plan in output.ranged_prefill_plans.items()
    }
    scheduler.update_from_output(output, worker_output)
    assert all(
        request.request_id not in scheduler._kv_hole_recovery_plans
        for request in requests
    )


@pytest.mark.skip_global_cleanup
def test_v2_pipelined_segment_batches_four_partial_slices_and_commits_final(
    tmp_path,
):
    scheduler, requests, _ = _set_up_v2_multi_ranged_recovery(
        tmp_path, num_requests=4, num_holes=8, max_num_batched_tokens=8192
    )
    scheduler._pipelined_recovery_max_batch_requests = 4
    scheduler._pipelined_recovery_slice_groups = 2
    scheduler._pipelined_recovery_slice_tokens = 2048
    for request in requests:
        state = scheduler._ranged_recovery_states[request.request_id]
        state.pipeline_id = f"pipe-{request.request_id}"
        state.groups = (state.groups[0],)
        state.next_group_index = 0

    first = scheduler.schedule()
    assert set(first.ranged_prefill_plans) == {
        request.request_id for request in requests
    }
    assert sum(first.num_scheduled_tokens.values()) <= 8192
    for request in requests:
        plan = first.ranged_prefill_plans[request.request_id]
        assert plan.pipeline_slice_group_budget == 2
        assert plan.pipeline_slice_token_budget == 2048
        assert plan.pipeline_slice_index == 0

    first_result = create_model_runner_output(requests)
    first_result.sampled_token_ids = [[] for _ in requests]
    first_result.pipelined_prefill_completed = {
        request.request_id: KVPipelinedRecoveryCompletion(
            execution_id=first.ranged_prefill_plans[request.request_id].execution_id,
            recoverable_end=None,
            is_final_slice=False,
            slice_index=0,
            slice_group_count=2,
            slice_recomputed_tokens=2048,
            group_count=2,
            recomputed_tokens=2048,
        )
        for request in requests
    }
    scheduler.update_from_output(first, first_result)
    assert all(
        request.num_computed_tokens == scheduler.block_size for request in requests
    )

    second = scheduler.schedule()
    assert set(second.ranged_prefill_plans) == {
        request.request_id for request in requests
    }
    assert all(
        plan.pipeline_slice_index == 1
        for plan in second.ranged_prefill_plans.values()
    )
    second_result = create_model_runner_output(requests)
    second_result.sampled_token_ids = [[] for _ in requests]
    second_result.pipelined_prefill_completed = {
        request.request_id: KVPipelinedRecoveryCompletion(
            execution_id=second.ranged_prefill_plans[request.request_id].execution_id,
            recoverable_end=request.num_prompt_tokens - scheduler.block_size,
            is_final_slice=True,
            slice_index=1,
        )
        for request in requests
    }
    scheduler.update_from_output(second, second_result)
    assert all(
        request.request_id not in scheduler._ranged_recovery_states
        for request in requests
    )


def _add_running_decode(scheduler: Scheduler, *, num_tokens: int | None = None):
    block_size = scheduler.block_size
    request = create_request(
        num_tokens=num_tokens or 2 * block_size,
        max_tokens=16,
        block_size=block_size,
    )
    scheduler.add_request(request)
    assert scheduler.waiting.pop_request() is request
    blocks = scheduler.kv_cache_manager.allocate_slots(
        request, request.num_prompt_tokens
    )
    assert blocks is not None
    request.status = RequestStatus.RUNNING
    request.num_computed_tokens = request.num_prompt_tokens
    request.append_output_token_ids([123])
    scheduler.running.append(request)
    return request


@pytest.mark.skip_global_cleanup
def test_v2_pipelined_recovery_interleaves_decode_only_relief(tmp_path):
    scheduler, recovery, _ = _set_up_v2_sync_hole_recovery(
        tmp_path, with_plan=False, pipelined_segment=True
    )
    scheduler._pipelined_recovery_slice_groups = 1
    scheduler._pipelined_recovery_slice_tokens = scheduler.block_size
    scheduler._kv_hole_recovery_interleave_normal = True
    normal = _add_running_decode(scheduler)

    first = scheduler.schedule()
    assert first.recovery_schedule_lane == "recovery"
    assert set(first.ranged_prefill_plans) == {recovery.request_id}
    assert normal.request_id not in first.num_scheduled_tokens

    first_result = create_model_runner_output([recovery])
    first_result.sampled_token_ids = [[]]
    first_result.pipelined_prefill_completed = {
        recovery.request_id: KVPipelinedRecoveryCompletion(
            execution_id=first.ranged_prefill_plans[
                recovery.request_id
            ].execution_id,
            recoverable_end=None,
            is_final_slice=False,
            slice_index=0,
            slice_group_count=1,
            slice_recomputed_tokens=scheduler.block_size,
            group_count=1,
            recomputed_tokens=scheduler.block_size,
        )
    }
    scheduler.update_from_output(first, first_result)

    relief = scheduler.schedule()
    assert relief.recovery_schedule_lane == "normal_relief"
    assert not relief.ranged_prefill_plans
    assert set(relief.num_scheduled_tokens) == {normal.request_id}
    assert recovery.request_id not in relief.num_scheduled_tokens

    second = scheduler.schedule()
    assert second.recovery_schedule_lane == "recovery"
    assert set(second.ranged_prefill_plans) == {recovery.request_id}


@pytest.mark.skip_global_cleanup
def test_v2_recovery_interleave_skips_prefill_and_waiting_requests(tmp_path):
    scheduler, recovery, _ = _set_up_v2_sync_hole_recovery(
        tmp_path, with_plan=False, pipelined_segment=True
    )
    scheduler._pipelined_recovery_slice_groups = 1
    scheduler._pipelined_recovery_slice_tokens = scheduler.block_size
    scheduler._kv_hole_recovery_interleave_normal = True
    scheduler._kv_hole_recovery_consecutive_slices = 1

    prefill = create_request(num_tokens=2 * scheduler.block_size)
    scheduler.add_request(prefill)
    assert scheduler.waiting.pop_request() is prefill
    prefill.status = RequestStatus.RUNNING
    scheduler.running.append(prefill)
    waiting = create_request(num_tokens=2 * scheduler.block_size)
    scheduler.add_request(waiting)

    output = scheduler.schedule()
    assert output.recovery_schedule_lane == "recovery"
    assert set(output.ranged_prefill_plans) == {recovery.request_id}
    assert prefill.request_id not in output.num_scheduled_tokens
    assert waiting.request_id not in output.num_scheduled_tokens


@pytest.mark.skip_global_cleanup
def test_v2_recovery_request_is_never_a_preemption_candidate(tmp_path):
    scheduler, recovery, _ = _set_up_v2_sync_hole_recovery(
        tmp_path, with_plan=False, pipelined_segment=True
    )
    normal = _add_running_decode(scheduler)
    candidates = [
        request
        for request in scheduler.running
        if not scheduler._is_recovery_protected_request(request.request_id)
    ]
    assert normal in candidates
    assert recovery not in candidates

    scheduler._pipelined_recovery_slice_groups = 1
    scheduler._pipelined_recovery_slice_tokens = scheduler.block_size
    scheduler._kv_hole_recovery_interleave_normal = True
    scheduler._kv_hole_recovery_consecutive_slices = 1
    assert scheduler._is_normal_relief_decode_eligible(normal), (
        normal.status,
        normal.is_prefill_chunk,
        normal.num_computed_tokens,
        normal.num_prompt_tokens,
        normal.next_decode_eligible_step,
        scheduler.current_step,
    )
    original_allocate = scheduler.kv_cache_manager.allocate_slots

    def fail_normal_allocation(request, *args, **kwargs):
        if request is normal:
            return None
        return original_allocate(request, *args, **kwargs)

    with patch.object(
        scheduler.kv_cache_manager,
        "allocate_slots",
        side_effect=fail_normal_allocation,
    ):
        output = scheduler.schedule()

    assert output.recovery_schedule_lane == "recovery"
    assert recovery.request_id in scheduler._ranged_recovery_states
    assert recovery.status == RequestStatus.RUNNING
    # The failed relief allocation must not fall through to preempting the
    # protected recovery request. Keeping the normal request runnable lets a
    # later relief step retry after recovery makes progress.
    assert normal.status == RequestStatus.RUNNING


@pytest.mark.skip_global_cleanup
def test_v2_io_relief_runs_until_recovery_becomes_ready(tmp_path):
    scheduler, recovery, _ = _set_up_v2_sync_hole_recovery(
        tmp_path, with_plan=False, pipelined_segment=True
    )
    scheduler._kv_hole_recovery_io_decode_relief = True
    normal = _add_running_decode(scheduler)
    state = scheduler._ranged_recovery_states[recovery.request_id]
    state.readiness = "io_pending_read"

    first = scheduler.schedule()
    assert first.recovery_schedule_lane == "io_decode_relief"
    assert set(first.num_scheduled_tokens) == {normal.request_id}
    assert not first.ranged_prefill_plans

    first_result = create_model_runner_output([normal])
    first_result.pipelined_recovery_readiness = {
        recovery.request_id: "io_pending_copy"
    }
    scheduler.update_from_output(first, first_result)
    second = scheduler.schedule()
    assert second.recovery_schedule_lane == "io_decode_relief"

    second_result = create_model_runner_output([normal])
    second_result.pipelined_recovery_readiness = {
        recovery.request_id: "compute_ready"
    }
    scheduler.update_from_output(second, second_result)
    ready = scheduler.schedule()
    assert ready.recovery_schedule_lane == "recovery"
    assert set(ready.ranged_prefill_plans) == {recovery.request_id}
    assert normal.request_id not in ready.num_scheduled_tokens


@pytest.mark.skip_global_cleanup
def test_v2_io_pending_without_decode_blocks_in_recovery_worker(tmp_path):
    scheduler, recovery, _ = _set_up_v2_sync_hole_recovery(
        tmp_path, with_plan=False, pipelined_segment=True
    )
    scheduler._kv_hole_recovery_io_decode_relief = True
    state = scheduler._ranged_recovery_states[recovery.request_id]
    state.readiness = "io_pending_read"

    output = scheduler.schedule()

    assert output.recovery_schedule_lane == "recovery"
    plan = output.ranged_prefill_plans[recovery.request_id]
    assert not plan.allow_io_defer


@pytest.mark.skip_global_cleanup
def test_v2_deferred_io_completion_does_not_advance_slice(tmp_path):
    scheduler, recovery, _ = _set_up_v2_sync_hole_recovery(
        tmp_path, with_plan=False, pipelined_segment=True
    )
    scheduler._kv_hole_recovery_io_decode_relief = True
    _add_running_decode(scheduler)
    output = scheduler.schedule()
    plan = output.ranged_prefill_plans[recovery.request_id]
    result = create_model_runner_output([recovery])
    result.sampled_token_ids = [[]]
    result.pipelined_prefill_completed = {
        recovery.request_id: KVPipelinedRecoveryCompletion(
            execution_id=plan.execution_id,
            is_final_slice=False,
            slice_index=plan.pipeline_slice_index,
            io_pending=True,
            pending_stage="io_pending_read",
            next_readiness="io_pending_read",
        )
    }

    scheduler.update_from_output(output, result)

    state = scheduler._ranged_recovery_states[recovery.request_id]
    assert state.next_group_index == plan.pipeline_slice_index
    assert state.in_flight_execution_id is None
    assert state.readiness == "io_pending_read"


@pytest.mark.skip_global_cleanup
def test_v2_batched_segment_fairly_slices_requests_over_budget(tmp_path):
    # Eight 16-token holes/request become two 4-hole groups/request.  A
    # 128-token step must select one group from each request, then finish both
    # in a second step; neither request may commit after the partial slice.
    scheduler, requests, _ = _set_up_v2_multi_ranged_recovery(
        tmp_path, num_holes=8, max_num_batched_tokens=128
    )
    block_size = scheduler.block_size

    first = scheduler.schedule()
    assert set(first.ranged_prefill_plans) == {
        request.request_id for request in requests
    }
    assert sum(first.num_scheduled_tokens.values()) == 8 * block_size
    for request in requests:
        plan = first.ranged_prefill_plans[request.request_id]
        assert len(plan.ranges) == 4
        assert plan.group_start_index == 0
        assert plan.group_end_index == 1
        assert plan.total_group_count == 2
        assert not plan.is_final_slice

    first_result = create_model_runner_output(requests)
    first_result.sampled_token_ids = [[], []]
    first_result.ranged_prefill_completed = {
        request_id: plan.execution_id
        for request_id, plan in first.ranged_prefill_plans.items()
    }
    scheduler.update_from_output(first, first_result)
    assert all(request.num_computed_tokens == block_size for request in requests)

    second = scheduler.schedule()
    assert set(second.ranged_prefill_plans) == {
        request.request_id for request in requests
    }
    for request in requests:
        plan = second.ranged_prefill_plans[request.request_id]
        assert len(plan.ranges) == 4
        assert plan.group_start_index == 1
        assert plan.group_end_index == plan.total_group_count == 2
        assert plan.is_final_slice

    second_result = create_model_runner_output(requests)
    second_result.sampled_token_ids = [[], []]
    second_result.ranged_prefill_completed = {
        request_id: plan.execution_id
        for request_id, plan in second.ranged_prefill_plans.items()
    }
    scheduler.update_from_output(second, second_result)
    assert all(request.num_computed_tokens == 17 * block_size for request in requests)


@pytest.mark.skip_global_cleanup
def test_v2_batched_segment_splits_one_large_hole_on_block_boundaries(tmp_path):
    scheduler, requests, _ = _set_up_v2_multi_ranged_recovery(
        tmp_path, max_num_batched_tokens=64
    )
    block_size = scheduler.block_size
    plan = KVHoleRecoveryPlan(
        request_id=requests[0].request_id,
        recoverable_end=12 * block_size,
        holes=[(block_size, 11 * block_size)],
        loaded_ranges=[(11 * block_size, 12 * block_size)],
    )

    groups = scheduler._normalize_ranged_recovery_groups(plan)

    assert groups == (
        ((block_size, 5 * block_size),),
        ((5 * block_size, 9 * block_size),),
        ((9 * block_size, 11 * block_size),),
    )
    assert all(
        start % block_size == end % block_size == 0
        for group in groups
        for start, end in group
    )


@pytest.mark.skip_global_cleanup
def test_v2_batched_segment_finish_cleans_ready_and_progress_state(tmp_path):
    scheduler, requests, _ = _set_up_v2_multi_ranged_recovery(tmp_path)
    request = requests[0]
    request_id = request.request_id
    assert request_id in scheduler._ranged_recovery_ready_set
    assert request_id in scheduler._ranged_recovery_states

    scheduler.finish_requests(request_id, RequestStatus.FINISHED_ABORTED)
    scheduler._prune_ranged_recovery_ready()

    assert request_id not in scheduler._ranged_recovery_ready_set
    assert request_id not in scheduler._ranged_recovery_states
    assert request_id not in scheduler._ranged_recovery_ready
    assert request_id not in scheduler._kv_hole_recovery_plans
    assert request_id not in scheduler._model_runner_reset_req_ids


@pytest.fixture
def scheduler():
    vllm_config = create_vllm_config(kv_load_failure_policy="recompute")
    return create_scheduler(vllm_config)


@pytest.fixture
def hybrid_scheduler():
    """Scheduler for a hybrid model: full attention plus a Mamba group."""
    vllm_config = create_vllm_config(kv_load_failure_policy="recompute")
    kv_cache_config = make_kv_cache_config(
        block_size=vllm_config.cache_config.block_size,
        mamba_enabled=True,
        num_blocks=10000,
    )
    return create_scheduler(vllm_config, kv_cache_config=kv_cache_config)


@pytest.mark.parametrize("policy", ["fail", "recompute"])
def test_failed_receive_completion_honors_failure_policy(policy):
    """Failed receives still need completion to free blocks or resume computation."""
    scheduler = create_scheduler(create_vllm_config(kv_load_failure_policy=policy))
    request = create_request(num_tokens=3 * scheduler.block_size)
    scheduler.add_request(request)
    scheduler.connector = Mock()
    scheduler.connector.get_num_new_matched_tokens.side_effect = [
        (2 * scheduler.block_size, True),
        (0, False),
    ]
    scheduler.connector.request_finished.return_value = (False, None)
    scheduler.connector.take_events.return_value = ()
    block_pool = scheduler.kv_cache_manager.block_pool
    free_blocks_before = block_pool.get_num_free_blocks()
    scheduler_output = scheduler.schedule()
    assert request.status == RequestStatus.WAITING_FOR_REMOTE_KVS

    output = create_model_runner_output([], finished_recving={request.request_id})
    assert output.kv_connector_output is not None
    output.kv_connector_output.failed_recving = {request.request_id}
    scheduler.update_from_output(scheduler_output, output)

    if policy == "fail":
        assert request.status == RequestStatus.FINISHED_ERROR
        assert request.request_id not in scheduler.requests
        assert block_pool.get_num_free_blocks() == free_blocks_before
    else:
        assert request.num_computed_tokens == 0
        next_output = scheduler.schedule()
        assert request.request_id in next_output.num_scheduled_tokens


@pytest.mark.parametrize(
    "num_prompt_blocks,num_external_computed_blocks,invalid_block_idxs",
    [
        (100, 99, {0, 98}),
        (100, 99, {50, 98}),
        (100, 99, {98}),
    ],
)
def test_async_load_failure(
    scheduler: Scheduler,
    num_prompt_blocks: int,
    num_external_computed_blocks: int,
    invalid_block_idxs: set[int],
):
    assert num_prompt_blocks >= num_external_computed_blocks

    num_prompt_tokens = num_prompt_blocks * scheduler.block_size
    num_external_computed_tokens = num_external_computed_blocks * scheduler.block_size

    request1 = create_request(num_tokens=num_prompt_tokens)
    scheduler.add_request(request=request1)
    request2 = create_request(num_tokens=num_prompt_tokens)
    scheduler.add_request(request=request2)
    request3 = create_request(num_tokens=num_prompt_tokens)
    scheduler.add_request(request=request3)

    # Mock KV connector method.
    # req_id -> num_external_computed_tokens
    req_num_new_matched_tokens = {
        request1.request_id: num_external_computed_tokens,
        request2.request_id: num_external_computed_tokens,
        request3.request_id: num_external_computed_tokens,
    }

    scheduler.connector = Mock()
    scheduler.connector.get_num_new_matched_tokens.side_effect = (
        _make_get_num_new_matched_tokens(req_num_new_matched_tokens, async_load=True)
    )
    scheduler.connector.take_events.return_value = ()

    scheduler_output = scheduler.schedule()

    assert len(scheduler.waiting) == 0
    assert len(scheduler.skipped_waiting) == 3
    for request in scheduler.skipped_waiting:
        assert request.num_computed_tokens == num_external_computed_tokens
        assert request.status == RequestStatus.WAITING_FOR_REMOTE_KVS
    assert scheduler.connector.get_num_new_matched_tokens.call_count == 3

    # Simulate a failure in loading some of request2 blocks.
    (req2_block_ids,) = scheduler.kv_cache_manager.get_block_ids(request2.request_id)
    invalid_block_ids = {req2_block_ids[i] for i in invalid_block_idxs}
    model_runner_output = create_model_runner_output(
        reqs=[],
        finished_recving={request1.request_id, request3.request_id},
        invalid_block_ids=invalid_block_ids,
        use_eos=True,
    )

    scheduler.update_from_output(scheduler_output, model_runner_output)

    min_invalid_block_idx = min(invalid_block_idxs)

    assert len(scheduler.waiting) == 0
    assert len(scheduler.skipped_waiting) == 3
    for request in scheduler.skipped_waiting:
        if request.request_id == request2.request_id:
            assert request.num_computed_tokens == (
                min_invalid_block_idx * scheduler.block_size
            )
        else:
            assert request.num_computed_tokens == num_external_computed_tokens
        assert request.status == RequestStatus.WAITING_FOR_REMOTE_KVS
    assert scheduler.failed_recving_kv_req_ids == {request2.request_id}
    assert scheduler.connector.get_num_new_matched_tokens.call_count == 3


@pytest.mark.parametrize(
    "num_prompt_blocks,num_external_computed_blocks,invalid_block_idxs",
    [
        (100, 99, {0, 98}),
        (100, 99, {50, 98}),
        (100, 99, {98}),
    ],
)
def test_sync_load_failure(
    scheduler: Scheduler,
    num_prompt_blocks: int,
    num_external_computed_blocks: int,
    invalid_block_idxs: set[int],
):
    assert num_prompt_blocks >= num_external_computed_blocks

    num_prompt_tokens = num_prompt_blocks * scheduler.block_size
    num_external_computed_tokens = num_external_computed_blocks * scheduler.block_size

    request1 = create_request(num_tokens=num_prompt_tokens)
    scheduler.add_request(request=request1)
    request2 = create_request(num_tokens=num_prompt_tokens)
    scheduler.add_request(request=request2)
    request3 = create_request(num_tokens=num_prompt_tokens)
    scheduler.add_request(request=request3)

    # Mock KV connector method.
    # req_id -> num_external_computed_tokens
    req_num_new_matched_tokens = {
        request1.request_id: num_external_computed_tokens,
        request2.request_id: num_external_computed_tokens,
        request3.request_id: num_external_computed_tokens,
    }

    scheduler.connector = Mock()
    scheduler.connector.get_num_new_matched_tokens.side_effect = (
        _make_get_num_new_matched_tokens(req_num_new_matched_tokens, async_load=False)
    )
    scheduler.connector.request_finished.return_value = (False, None)
    scheduler.connector.take_events.return_value = ()

    scheduler_output = scheduler.schedule()

    # req_id -> num_computed_tokens
    expected_computed_tokens = {
        request1.request_id: num_external_computed_tokens,
        request2.request_id: num_external_computed_tokens,
        request3.request_id: num_external_computed_tokens,
    }

    assert len(scheduler.running) == 3
    assert len(scheduler_output.scheduled_new_reqs) == 3
    for request in scheduler_output.scheduled_new_reqs:
        assert request.num_computed_tokens == expected_computed_tokens[request.req_id]
    assert scheduler.connector.get_num_new_matched_tokens.call_count == 3

    # Simulate a failure in loading some of request2 blocks.
    req2_block_ids = scheduler_output.scheduled_new_reqs[1].block_ids[0]
    invalid_block_ids = {req2_block_ids[i] for i in invalid_block_idxs}
    model_runner_output = create_model_runner_output(
        [request1, request2, request3],
        invalid_block_ids=invalid_block_ids,
        use_eos=True,
    )

    scheduler.update_from_output(scheduler_output, model_runner_output)

    assert len(scheduler.running) == 1
    assert scheduler.running[0].request_id == request2.request_id
    assert scheduler.running[0].num_computed_tokens == (
        min(invalid_block_idxs) * scheduler.block_size
    )
    assert scheduler.connector.get_num_new_matched_tokens.call_count == 3
    assert scheduler.connector.request_finished.call_count == 2


@pytest.mark.parametrize(
    "num_prompt_blocks,"
    "num_external_computed_blocks,"
    "num_common_prefix_blocks,"
    "invalid_block_idxs",
    [
        (100, 99, 50, {0, 49}),
        (100, 99, 50, {25, 49}),
        (100, 99, 50, {49}),
    ],
)
def test_sync_load_failure_with_shared_blocks(
    scheduler: Scheduler,
    num_prompt_blocks: int,
    num_external_computed_blocks: int,
    num_common_prefix_blocks: int,
    invalid_block_idxs: set[int],
):
    assert num_prompt_blocks >= num_external_computed_blocks >= num_common_prefix_blocks

    num_prompt_tokens = num_prompt_blocks * scheduler.block_size
    num_external_computed_tokens = num_external_computed_blocks * scheduler.block_size
    common_prefix_len = num_common_prefix_blocks * scheduler.block_size

    request1 = create_request(
        num_tokens=num_prompt_tokens, common_prefix_len=common_prefix_len
    )
    scheduler.add_request(request=request1)
    request2 = create_request(
        num_tokens=num_prompt_tokens, common_prefix_len=common_prefix_len
    )
    scheduler.add_request(request=request2)

    # Mock KV connector method.
    # req_id -> num_external_computed_tokens
    req_num_new_matched_tokens = {
        request1.request_id: num_external_computed_tokens,
    }

    scheduler.connector = Mock()
    scheduler.connector.get_num_new_matched_tokens.side_effect = (
        _make_get_num_new_matched_tokens(req_num_new_matched_tokens, async_load=False)
    )
    scheduler.connector.take_events.return_value = ()

    scheduler_output = scheduler.schedule()

    # req_id -> num_computed_tokens
    expected_computed_tokens = {
        request1.request_id: num_external_computed_tokens,
        request2.request_id: common_prefix_len,
    }

    assert len(scheduler.running) == 2
    assert len(scheduler_output.scheduled_new_reqs) == 2
    for request in scheduler_output.scheduled_new_reqs:
        assert request.num_computed_tokens == expected_computed_tokens[request.req_id]
    assert scheduler.connector.get_num_new_matched_tokens.call_count == 2

    # Simulate a failure in loading some of the shared blocks.
    req1_block_ids = scheduler_output.scheduled_new_reqs[0].block_ids[0]
    invalid_block_ids = {req1_block_ids[i] for i in invalid_block_idxs}
    model_runner_output = create_model_runner_output(
        [request1, request2], invalid_block_ids=invalid_block_ids, use_eos=True
    )

    scheduler.update_from_output(scheduler_output, model_runner_output)

    # req_id -> num_computed_tokens
    # all the common prefix blocks will be computed by request1
    expected_computed_tokens = {
        request1.request_id: min(invalid_block_idxs) * scheduler.block_size,
        request2.request_id: common_prefix_len,
    }

    assert len(scheduler.running) == 2
    for request in scheduler.running:
        assert (
            request.num_computed_tokens == expected_computed_tokens[request.request_id]
        )
    assert scheduler.connector.get_num_new_matched_tokens.call_count == 2


@pytest.mark.parametrize(
    "num_prompt_blocks,num_external_computed_blocks,invalid_block_idxs",
    [
        (100, 99, {0, 50, 98}),
        (100, 99, {98, 50, 0}),
    ],
)
def test_async_progressive_load_failure(
    scheduler: Scheduler,
    num_prompt_blocks: int,
    num_external_computed_blocks: int,
    invalid_block_idxs: set[int],
):
    assert num_prompt_blocks >= num_external_computed_blocks

    num_prompt_tokens = num_prompt_blocks * scheduler.block_size
    num_external_computed_tokens = num_external_computed_blocks * scheduler.block_size

    request = create_request(num_tokens=num_prompt_tokens)
    scheduler.add_request(request=request)

    # Mock KV connector method.
    # req_id -> num_external_computed_tokens
    req_num_new_matched_tokens = {
        request.request_id: num_external_computed_tokens,
    }

    scheduler.connector = Mock()
    scheduler.connector.get_num_new_matched_tokens.side_effect = (
        _make_get_num_new_matched_tokens(req_num_new_matched_tokens, async_load=True)
    )
    scheduler.connector.take_events.return_value = ()

    scheduler_output = scheduler.schedule()

    assert len(scheduler.waiting) == 0
    assert len(scheduler.skipped_waiting) == 1
    assert scheduler.skipped_waiting.peek_request().request_id == request.request_id
    assert request.num_computed_tokens == num_external_computed_tokens
    assert request.status == RequestStatus.WAITING_FOR_REMOTE_KVS
    assert scheduler.connector.get_num_new_matched_tokens.call_count == 1

    min_invalid_block_idx = max(invalid_block_idxs) + 1
    # Simulate failures when progressively loading request blocks.
    for invalid_block_idx in invalid_block_idxs:
        (req_block_ids,) = scheduler.kv_cache_manager.get_block_ids(request.request_id)
        invalid_block_ids = {req_block_ids[invalid_block_idx]}
        model_runner_output = create_model_runner_output(
            reqs=[],
            finished_recving=set(),
            invalid_block_ids=invalid_block_ids,
            use_eos=True,
        )

        scheduler.update_from_output(scheduler_output, model_runner_output)

        min_invalid_block_idx = min(min_invalid_block_idx, invalid_block_idx)

        assert len(scheduler.waiting) == 0
        assert len(scheduler.skipped_waiting) == 1
        assert scheduler.skipped_waiting.peek_request().request_id == request.request_id
        assert request.num_computed_tokens == (
            min_invalid_block_idx * scheduler.block_size
        )
        assert request.status == RequestStatus.WAITING_FOR_REMOTE_KVS
        assert scheduler.failed_recving_kv_req_ids == {request.request_id}
        assert scheduler.connector.get_num_new_matched_tokens.call_count == 1


def _schedule_hybrid_async_load(
    scheduler: Scheduler, num_prompt_blocks: int, num_external_computed_blocks: int
) -> Request:
    """Put one request into an async external load on a hybrid model."""
    request = create_request(num_tokens=num_prompt_blocks * scheduler.block_size)
    scheduler.add_request(request=request)

    scheduler.connector = Mock()
    scheduler.connector.get_num_new_matched_tokens.side_effect = (
        _make_get_num_new_matched_tokens(
            {request.request_id: num_external_computed_blocks * scheduler.block_size},
            async_load=True,
        )
    )
    scheduler.connector.take_events.return_value = ()
    return request


def _report_invalid_blocks(
    scheduler: Scheduler, scheduler_output, invalid_block_ids: set[int]
) -> None:
    scheduler.update_from_output(
        scheduler_output,
        create_model_runner_output(
            reqs=[],
            finished_recving=set(),
            invalid_block_ids=invalid_block_ids,
            use_eos=True,
        ),
    )


@pytest.mark.parametrize("failed_group_idx", [0, 1])
def test_hybrid_load_failure_recomputes_whole_request(
    hybrid_scheduler: Scheduler, failed_group_idx: int
):
    """A hybrid model must recover, not crash.

    Its groups sit on different block grids, so there is no single truncation
    point; the request restarts from scratch instead.
    """
    num_prompt_blocks, num_external_computed_blocks = 10, 9
    request = _schedule_hybrid_async_load(
        hybrid_scheduler, num_prompt_blocks, num_external_computed_blocks
    )
    scheduler_output = hybrid_scheduler.schedule()

    block_ids_per_group = hybrid_scheduler.kv_cache_manager.get_block_ids(
        request.request_id
    )
    assert len(block_ids_per_group) == 2, "expected a hybrid (multi-group) layout"
    null_block_id = hybrid_scheduler.kv_cache_manager.block_pool.null_block.block_id
    # The Mamba group backs only its aligned snapshot with a real block, so
    # pick a block that actually belongs to this request.
    failed_block = next(
        block_id
        for block_id in block_ids_per_group[failed_group_idx]
        if block_id != null_block_id
    )

    _report_invalid_blocks(hybrid_scheduler, scheduler_output, {failed_block})

    assert request.num_computed_tokens == 0
    assert hybrid_scheduler.failed_recving_kv_req_ids == {request.request_id}
    assert request.status == RequestStatus.WAITING_FOR_REMOTE_KVS


def test_hybrid_load_failure_ignores_null_block(hybrid_scheduler: Scheduler):
    """The null block is shared by every request and holds no KV, so reporting
    it must not restart anyone."""
    num_prompt_blocks, num_external_computed_blocks = 10, 9
    request = _schedule_hybrid_async_load(
        hybrid_scheduler, num_prompt_blocks, num_external_computed_blocks
    )
    scheduler_output = hybrid_scheduler.schedule()

    null_block_id = hybrid_scheduler.kv_cache_manager.block_pool.null_block.block_id
    _, mamba_block_ids = hybrid_scheduler.kv_cache_manager.get_block_ids(
        request.request_id
    )
    # The Mamba group parks its unaligned positions on the null block, so a
    # request that never failed would otherwise be restarted by this report.
    assert mamba_block_ids[0] == null_block_id

    num_computed_tokens = request.num_computed_tokens
    _report_invalid_blocks(hybrid_scheduler, scheduler_output, {null_block_id})

    assert request.num_computed_tokens == num_computed_tokens
    assert not hybrid_scheduler.failed_recving_kv_req_ids


def _make_deepseek_v4_five_group_config(num_blocks: int) -> KVCacheConfig:
    """Build the scheduler-side projection of V4-Flash's packed KV layout."""

    def mla_spec() -> MLAAttentionSpec:
        return MLAAttentionSpec(
            block_size=256,
            num_kv_heads=1,
            head_size=512,
            dtype=torch.bfloat16,
            tokens_per_state=4,
            model_version="deepseek_v4",
        )

    def swa_spec(
        *, block_size: int, sliding_window: int, head_size: int
    ) -> SlidingWindowMLASpec:
        return SlidingWindowMLASpec(
            block_size=block_size,
            num_kv_heads=1,
            head_size=head_size,
            dtype=torch.float32,
            sliding_window=sliding_window,
            model_version="deepseek_v4",
        )

    # DeepSeek-V4 packs these into five physical groups. The two SWA groups
    # have identical scheduling semantics but are split to align layer tuples.
    groups = [
        KVCacheGroupSpec(["full_mla_and_indexer"], mla_spec()),
        KVCacheGroupSpec(
            ["c4_state"],
            swa_spec(block_size=4, sliding_window=8, head_size=2048),
        ),
        KVCacheGroupSpec(
            ["c128_state"],
            swa_spec(block_size=8, sliding_window=128, head_size=2048),
        ),
        KVCacheGroupSpec(
            ["swa.0"],
            swa_spec(block_size=64, sliding_window=512, head_size=512),
        ),
        KVCacheGroupSpec(
            ["swa.1"],
            swa_spec(block_size=64, sliding_window=512, head_size=512),
        ),
    ]
    return KVCacheConfig(
        num_blocks=num_blocks,
        kv_cache_tensors=[],
        kv_cache_groups=groups,
    )


def _create_deepseek_v4_scheduler(
    kv_load_failure_policy: Literal["recompute", "fail"] = "recompute",
) -> Scheduler:
    num_blocks = 10000
    vllm_config = create_vllm_config(
        block_size=256,
        max_num_batched_tokens=4096,
        max_model_len=8192,
        # max_model_len only reaches SchedulerConfig; opt-125m still caps the
        # model at 2048, which is below the 9-block requests used here.
        hf_overrides={"max_position_embeddings": 8192},
        kv_load_failure_policy=kv_load_failure_policy,
    )
    return create_scheduler(
        vllm_config,
        num_blocks=num_blocks,
        kv_cache_config=_make_deepseek_v4_five_group_config(num_blocks),
        hash_block_size=4,
    )


@pytest.fixture
def deepseek_v4_scheduler() -> Scheduler:
    return _create_deepseek_v4_scheduler()


def _schedule_deepseek_v4_async_load(
    scheduler: Scheduler,
) -> tuple[Request, SchedulerOutput]:
    num_external_tokens = 8 * scheduler.block_size
    request = create_request(num_tokens=9 * scheduler.block_size, block_size=4)
    scheduler.add_request(request)

    scheduler.connector = Mock()
    scheduler.connector.get_num_new_matched_tokens.side_effect = (
        _make_get_num_new_matched_tokens(
            {request.request_id: num_external_tokens}, async_load=True
        )
    )
    scheduler.connector.take_events.return_value = ()
    return request, scheduler.schedule()


@pytest.mark.parametrize("failed_group_idx", range(5))
def test_deepseek_v4_load_failure_recomputes_whole_request(
    deepseek_v4_scheduler: Scheduler, failed_group_idx: int
):
    """A failed load in any V4-Flash KV group must not kill EngineCore."""
    request, scheduler_output = _schedule_deepseek_v4_async_load(deepseek_v4_scheduler)

    block_ids_per_group = deepseek_v4_scheduler.kv_cache_manager.get_block_ids(
        request.request_id
    )
    assert len(block_ids_per_group) == 5
    null_block_id = (
        deepseek_v4_scheduler.kv_cache_manager.block_pool.null_block.block_id
    )
    failed_block_id = next(
        block_id
        for block_id in block_ids_per_group[failed_group_idx]
        if block_id != null_block_id
    )

    deepseek_v4_scheduler.update_from_output(
        scheduler_output,
        create_model_runner_output(
            reqs=[],
            finished_recving=set(),
            invalid_block_ids={failed_block_id},
            use_eos=True,
        ),
    )

    assert request.num_computed_tokens == 0
    assert request.status == RequestStatus.WAITING_FOR_REMOTE_KVS
    assert deepseek_v4_scheduler.failed_recving_kv_req_ids == {request.request_id}


def test_deepseek_v4_load_failure_ignores_shared_null_block(
    deepseek_v4_scheduler: Scheduler,
):
    """The shared null block contains no request KV and cannot fail a load."""
    request, scheduler_output = _schedule_deepseek_v4_async_load(deepseek_v4_scheduler)
    null_block_id = (
        deepseek_v4_scheduler.kv_cache_manager.block_pool.null_block.block_id
    )
    block_ids_per_group = deepseek_v4_scheduler.kv_cache_manager.get_block_ids(
        request.request_id
    )
    assert any(null_block_id in group for group in block_ids_per_group[1:])
    num_computed_tokens = request.num_computed_tokens

    deepseek_v4_scheduler.update_from_output(
        scheduler_output,
        create_model_runner_output(
            reqs=[],
            finished_recving=set(),
            invalid_block_ids={null_block_id},
            use_eos=True,
        ),
    )

    assert request.num_computed_tokens == num_computed_tokens
    assert not deepseek_v4_scheduler.failed_recving_kv_req_ids


def test_deepseek_v4_sync_load_failure_fails_and_evicts_real_blocks():
    """Fail policy must terminate cleanly and never evict the null block."""
    scheduler = _create_deepseek_v4_scheduler(kv_load_failure_policy="fail")
    num_external_tokens = 8 * scheduler.block_size
    request = create_request(num_tokens=9 * scheduler.block_size, block_size=4)
    scheduler.add_request(request)

    scheduler.connector = Mock()
    scheduler.connector.get_num_new_matched_tokens.side_effect = (
        _make_get_num_new_matched_tokens(
            {request.request_id: num_external_tokens}, async_load=False
        )
    )
    scheduler.connector.request_finished.return_value = (False, None)
    scheduler.connector.take_events.return_value = ()
    scheduler_output = scheduler.schedule()

    block_ids_per_group = scheduler.kv_cache_manager.get_block_ids(request.request_id)
    assert len(block_ids_per_group) == 5
    null_block_id = scheduler.kv_cache_manager.block_pool.null_block.block_id
    real_block_ids = {
        block_id
        for group_block_ids in block_ids_per_group
        for block_id in group_block_ids
        if block_id != null_block_id
    }
    failed_block_id = next(
        block_id for block_id in block_ids_per_group[2] if block_id != null_block_id
    )

    evicted_block_ids: list[set[int]] = []
    original_evict_blocks = scheduler.kv_cache_manager.evict_blocks

    def evict_blocks_spy(block_ids: set[int]) -> None:
        evicted_block_ids.append(set(block_ids))
        original_evict_blocks(block_ids)

    with (
        patch.object(
            scheduler.kv_cache_manager,
            "evict_blocks",
            side_effect=evict_blocks_spy,
        ),
        patch.object(scheduler, "_connector_finished", return_value=(False, None)),
    ):
        outputs = scheduler.update_from_output(
            scheduler_output,
            create_model_runner_output(
                [request],
                invalid_block_ids={failed_block_id},
                use_eos=True,
            ),
        )

    assert request.status == RequestStatus.FINISHED_ERROR
    assert request.get_finished_reason() == FinishReason.ERROR
    assert request.request_id not in scheduler.requests
    assert evicted_block_ids == [real_block_ids]
    assert null_block_id not in evicted_block_ids[0]

    engine_outputs = next(iter(outputs.values()))
    assert len(engine_outputs.outputs) == 1
    assert engine_outputs.outputs[0].request_id == request.request_id
    assert engine_outputs.outputs[0].finish_reason == FinishReason.ERROR

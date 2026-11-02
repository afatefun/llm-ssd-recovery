# SPDX-License-Identifier: Apache-2.0

from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch

from vllm.v1.core.sched.output import KVRangedPrefillPlan, SchedulerOutput
from vllm.v1.worker.gpu import model_runner as model_runner_module
from vllm.v1.worker.gpu.model_runner import GPUModelRunner
from vllm.v1.worker.gpu.ranged_recovery import RangedForwardImplementation


class _Counter:
    def __init__(self) -> None:
        self.writes: list[tuple[int, int]] = []
        self.apply_count = 0

    def stage_write_elem(self, index: int, value: int) -> None:
        self.writes.append((index, value))

    def apply_write(self) -> None:
        self.apply_count += 1


class _Model:
    def __init__(self) -> None:
        self.calls: list[dict] = []

    def ranged_prefill_support_error(self):
        return None

    def forward_ranged(self, **kwargs):
        self.calls.append(kwargs)


class _GenericModel:
    def __init__(self) -> None:
        self.calls: list[dict] = []

    def forward(self, **kwargs):
        self.calls.append(kwargs)

    __call__ = forward


class _Pipeline:
    def __init__(self) -> None:
        self.chunks = [
            SimpleNamespace(start=index * 16, end=(index + 1) * 16)
            for index in range(5)
        ]
        self.states = [
            "cpu_ready",
            "read_failed",
            "cpu_ready",
            "read_failed",
            "cpu_ready",
        ]
        self.waited_copies: list[int] = []
        self.consumed: list[int] = []
        self.forward_intervals = []

    def poll_read(self, index):
        return self.states[index]

    def wait_read(self, index):
        return self.states[index]

    def submit_all_cpu_ready(self, start=0, limit=None):
        return None

    def wait_copy(self, index):
        self.waited_copies.append(index)
        return "gpu_ready"

    def poll_copy_completions(self):
        return None

    def mark_recompute_required(self, _index):
        return None

    def mark_consumed(self, indices):
        self.consumed.extend(indices)

    def record_forward(self, start, end):
        self.forward_intervals.append((start, end))

    def profile(self):
        return {
            "pipeline_read_forward_overlap_ms": 1.0,
            "pipeline_copy_forward_overlap_ms": 0.5,
        }


class _TPGroup:
    rank_in_group = 0

    def all_reduce(self, value):
        return value


def test_pipelined_recovery_batches_known_holes_and_commits_once(monkeypatch):
    runner = GPUModelRunner.__new__(GPUModelRunner)
    runner.model = _GenericModel()
    runner.vllm_config = SimpleNamespace(
        kv_transfer_config=SimpleNamespace(
            get_from_extra_config=lambda _key, default: default
        )
    )
    runner.parallel_config = SimpleNamespace(pipeline_parallel_size=1)
    runner.dcp_size = 1
    runner.lora_config = None
    runner.speculative_config = None
    runner.device = torch.device("cpu")
    pipeline = _Pipeline()
    runner.kv_connector = Mock()
    runner.kv_connector.get_range_load_pipeline.return_value = pipeline
    runner.kv_connector.post_forward.return_value = None
    counter = _Counter()
    runner.req_states = SimpleNamespace(
        req_id_to_index={"req": 0},
        num_computed_tokens_np=np.array([16]),
        num_computed_prefill_tokens=np.array([16]),
        num_computed_tokens=counter,
        prefill_len=SimpleNamespace(np=np.array([80])),
    )
    runner.block_tables = SimpleNamespace(block_tables=[object()])
    calls = []
    monkeypatch.setattr(
        model_runner_module,
        "generic_ranged_forward_support_error",
        lambda _model, _config: None,
    )
    monkeypatch.setattr(model_runner_module, "get_tp_group", lambda: _TPGroup())

    def run_group(_idx, ranges, _end, _group_size):
        calls.append(list(ranges))
        return (100, 200)

    runner._run_generic_pipeline_group = run_group
    plan = KVRangedPrefillPlan(
        request_id="req",
        execution_id=7,
        ranges=((16, 32),),
        recoverable_end=80,
        pipeline_id="pipe",
        reserved_num_tokens=64,
        group_size=4,
    )
    output = runner._execute_pipelined_prefill(
        SimpleNamespace(
            ranged_prefill_plans={"req": plan},
            finished_req_ids=set(),
            profile_step_id=1,
        )
    )

    assert calls == [[(16, 32), (48, 64)]]
    assert pipeline.consumed == [1, 3]
    completion = output.pipelined_prefill_completed["req"]
    assert completion.holes == [(16, 32), (48, 64)]
    assert completion.loaded_ranges == [(32, 48), (64, 80)]
    assert completion.recoverable_end == 80
    assert completion.recomputed_tokens == 32
    assert completion.group_count == 1
    assert output.sampled_token_ids == []
    assert counter.writes == [(0, 80)]
    runner.kv_connector.cancel_range_load_pipeline.assert_called_once_with(
        "req", "pipe"
    )


@pytest.mark.parametrize("use_generic", [False, True])
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA events")
def test_multi_request_ranged_prefill_uses_one_forward_and_commits_only_final(
    monkeypatch, use_generic
):
    runner = GPUModelRunner.__new__(GPUModelRunner)
    runner.model = _GenericModel() if use_generic else _Model()
    generic_context: dict = {}
    if use_generic:
        runner.vllm_config = SimpleNamespace()
        monkeypatch.setattr(
            model_runner_module,
            "get_requested_ranged_forward_implementation",
            lambda _config: RangedForwardImplementation.GENERIC,
        )
        monkeypatch.setattr(
            model_runner_module,
            "generic_ranged_forward_support_error",
            lambda _model, _config: None,
        )

        @contextmanager
        def fake_context(_config, metadata, slots, num_tokens, group_size):
            generic_context.update(
                metadata=metadata,
                slots=slots,
                num_tokens=num_tokens,
                group_size=group_size,
            )
            yield

        monkeypatch.setattr(
            model_runner_module, "set_generic_ranged_forward_context", fake_context
        )
    runner.parallel_config = SimpleNamespace(pipeline_parallel_size=1)
    runner.dcp_size = 1
    runner.lora_config = None
    runner.speculative_config = None
    runner.max_num_tokens = 8192
    runner.device = torch.device("cuda")
    runner.kv_connector = Mock()
    runner.kv_connector.post_forward.return_value = None

    all_token_ids = torch.arange(256, device="cuda").reshape(2, 128)
    counter = _Counter()
    runner.req_states = SimpleNamespace(
        req_id_to_index={"r0": 0, "r1": 1},
        all_token_ids=SimpleNamespace(gpu=all_token_ids),
        num_computed_tokens_np=np.array([16, 16]),
        num_computed_prefill_tokens=np.array([16, 16]),
        num_computed_tokens=counter,
        prefill_len=SimpleNamespace(np=np.array([64, 80])),
    )
    block_rows = torch.tensor(
        [[1, 2, 3, 4, 5, 6], [10, 11, 12, 13, 14, 15]],
        dtype=torch.int32,
        device="cuda",
    )
    runner.block_tables = SimpleNamespace(
        kernel_block_sizes=[16],
        block_tables=[SimpleNamespace(gpu=block_rows)],
    )

    plans = {
        "r0": KVRangedPrefillPlan(
            request_id="r0",
            execution_id=1,
            ranges=((16, 32),),
            recoverable_end=64,
            group_end_index=1,
            total_group_count=1,
            is_final_slice=True,
            range_groups_override=(((16, 32),),),
        ),
        "r1": KVRangedPrefillPlan(
            request_id="r1",
            execution_id=2,
            ranges=((32, 48),),
            recoverable_end=80,
            group_start_index=0,
            group_end_index=1,
            total_group_count=2,
            is_final_slice=False,
            range_groups_override=(((32, 48),),),
        ),
    }
    scheduler_output = SchedulerOutput.make_empty()
    scheduler_output.ranged_prefill_plans = plans
    scheduler_output.num_scheduled_tokens = {"r0": 16, "r1": 16}
    scheduler_output.total_num_scheduled_tokens = 32

    output = GPUModelRunner._execute_ranged_prefill(runner, scheduler_output)

    assert len(runner.model.calls) == 1
    call = runner.model.calls[0]
    assert call["positions"].tolist() == list(range(16, 32)) + list(range(32, 48))
    metadata = generic_context["metadata"] if use_generic else call["attn_metadata"]
    assert metadata.query_start_loc.tolist() == [0, 16, 32]
    assert metadata.seq_lens.tolist() == [32, 48]
    assert metadata.block_table[0, :4].tolist() == [1, 2, 3, 4]
    assert metadata.block_table[1, :4].tolist() == [10, 11, 12, 13]
    if use_generic:
        assert generic_context["num_tokens"] == 32
        assert generic_context["group_size"] == 4
        assert "attn_metadata" not in call
    assert runner.kv_connector.pre_forward.call_count == 1
    assert runner.kv_connector.finish_forward.call_count == 1
    assert runner.kv_connector.post_forward.call_count == 1
    assert counter.writes == [(0, 64)]
    assert counter.apply_count == 1
    assert runner.req_states.num_computed_tokens_np.tolist() == [64, 16]
    assert output.sampled_token_ids == []
    assert output.ranged_prefill_completed == {"r0": 1, "r1": 2}


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_multi_request_ranged_prefill_rejects_whole_batch_before_forward():
    runner = GPUModelRunner.__new__(GPUModelRunner)
    runner.model = SimpleNamespace()
    runner.parallel_config = SimpleNamespace(pipeline_parallel_size=1)
    runner.dcp_size = 1
    runner.lora_config = None
    runner.speculative_config = None
    runner.max_num_tokens = 8192
    runner.block_tables = SimpleNamespace(block_tables=[object()])
    runner.req_states = SimpleNamespace(req_id_to_index={"r0": 0, "r1": 1})
    plans = {
        request_id: KVRangedPrefillPlan(
            request_id=request_id,
            execution_id=index,
            ranges=((16, 32),),
            recoverable_end=64,
        )
        for index, request_id in enumerate(("r0", "r1"), start=1)
    }
    scheduler_output = SchedulerOutput.make_empty()
    scheduler_output.ranged_prefill_plans = plans

    output = GPUModelRunner._execute_ranged_prefill(runner, scheduler_output)

    assert set(output.ranged_prefill_rejected) == {"r0", "r1"}
    assert output.ranged_prefill_completed == {}

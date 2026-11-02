# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest

from vllm.distributed.kv_transfer.kv_connector.utils import KVOutputAggregator
from vllm.v1.outputs import (
    KVConnectorOutput,
    KVHoleRecoveryPlan,
    KVPipelinedRecoveryRegistration,
    KVRangeLoadReport,
    ModelRunnerOutput,
)

pytestmark = pytest.mark.cpu_test


class DummyModelRunnerOutput(ModelRunnerOutput):
    def __init__(
        self,
        finished_sending: set[str] | None = None,
        finished_recving: set[str] | None = None,
        invalid_block_ids: set[int] | None = None,
        failed_recving: set[str] | None = None,
        expected_finished_count: int = 0,
        hole_recovery_plans: list[KVHoleRecoveryPlan] | None = None,
        range_load_reports: list[KVRangeLoadReport] | None = None,
        pipeline_registrations: list[KVPipelinedRecoveryRegistration] | None = None,
    ):
        self.kv_connector_output = KVConnectorOutput(
            finished_sending=finished_sending,
            finished_recving=finished_recving,
            invalid_block_ids=invalid_block_ids or set(),
            failed_recving=failed_recving or set(),
            expected_finished_count=expected_finished_count,
            hole_recovery_plans=hole_recovery_plans or [],
            range_load_reports=range_load_reports or [],
            pipelined_recovery_registrations=pipeline_registrations or [],
        )

    def __repr__(self):
        return (
            f"DummyModelRunnerOutput("
            f"finished_sending={self.kv_connector_output.finished_sending},"
            f"finished_recving={self.kv_connector_output.finished_recving})"
            f"invalid_block_ids={self.kv_connector_output.invalid_block_ids})"
        )


def test_aggregate_workers_output():
    aggregator = KVOutputAggregator(expected_finished_count=2)

    output1 = DummyModelRunnerOutput()
    output2 = DummyModelRunnerOutput()

    aggregated = aggregator.aggregate([output1, output2])

    assert aggregated is output1
    aggregated = aggregated.kv_connector_output
    assert aggregated.finished_sending is None
    assert aggregated.finished_recving is None
    assert not aggregated.invalid_block_ids

    output1 = DummyModelRunnerOutput(
        finished_sending={"req1"}, finished_recving={"req2"}
    )
    output2 = DummyModelRunnerOutput(invalid_block_ids={1})

    aggregated = aggregator.aggregate([output1, output2])

    assert aggregated is output1
    aggregated = aggregated.kv_connector_output
    assert aggregated.finished_sending is None
    assert aggregated.finished_recving is None
    assert aggregated.invalid_block_ids == {1}

    output1 = DummyModelRunnerOutput(invalid_block_ids={2})
    output2 = DummyModelRunnerOutput(finished_sending={"req1"})

    aggregated = aggregator.aggregate([output1, output2])

    assert aggregated is output1
    aggregated = aggregated.kv_connector_output
    assert aggregated.finished_sending == {"req1"}
    assert aggregated.finished_recving is None
    assert aggregated.invalid_block_ids == {2}

    output1 = DummyModelRunnerOutput(invalid_block_ids={3, 4})
    output2 = DummyModelRunnerOutput(
        finished_recving={"req2"},
        invalid_block_ids={4, 5},
        failed_recving={"req3"},
    )

    aggregated = aggregator.aggregate([output1, output2])

    assert aggregated is output1
    aggregated = aggregated.kv_connector_output
    assert aggregated.finished_sending is None
    assert aggregated.finished_recving == {"req2"}
    assert aggregated.invalid_block_ids == {3, 4, 5}
    assert not aggregated.failed_recving

    output1 = DummyModelRunnerOutput(finished_recving={"req3"})
    output2 = DummyModelRunnerOutput(finished_recving={"req3"})
    aggregated = aggregator.aggregate([output1, output2])
    assert aggregated.kv_connector_output.failed_recving == {"req3"}


def test_aggregate_workers_output_with_expected_finished_count():
    # We create the aggregator expecting to collect from 4 workers
    aggregator = KVOutputAggregator(expected_finished_count=4)
    assert aggregator._expected_finished_count == 4
    # Some request with default expected finished requests
    output1 = DummyModelRunnerOutput(finished_sending={"req1"})
    aggregated = aggregator.aggregate([output1])
    # still expecting to collect from 4 workers
    assert aggregator._send_remaining_count["req1"] == 3
    assert not aggregated.kv_connector_output.finished_sending
    assert not aggregated.kv_connector_output.finished_recving

    # Workers discover and find that in this setup they only need to
    # collect from 2
    output1 = DummyModelRunnerOutput(
        finished_sending={"req1"}, expected_finished_count=2
    )
    output2 = DummyModelRunnerOutput(
        finished_recving={"req2"}, expected_finished_count=2
    )
    output3 = DummyModelRunnerOutput(finished_recving={"req2"})
    # Req2 only needs 2 acks
    aggregated = aggregator.aggregate([output1, output2, output3])
    assert aggregated.kv_connector_output.expected_finished_count == 2

    assert not aggregated.kv_connector_output.finished_sending

    # Req2 is finished
    assert "req2" not in aggregator._recv_remaining_count
    assert aggregated.kv_connector_output.finished_recving == {"req2"}

    # Req1 is still waiting for 2 more acks (expected_finished_count has no effect)
    # NOTE: This is to showcase dynamic update. Workers are responsible for
    # ensuring "req1" termination in this case
    assert aggregator._send_remaining_count["req1"] == 2


@pytest.mark.skip_global_cleanup
def test_aggregate_workers_output_with_hole_recovery_plans():
    aggregator = KVOutputAggregator(expected_finished_count=1)
    plan1 = KVHoleRecoveryPlan(
        request_id="req1",
        recoverable_end=768,
        holes=[(256, 512)],
        loaded_ranges=[(512, 768)],
    )
    plan2 = KVHoleRecoveryPlan(
        request_id="req2",
        recoverable_end=1024,
        holes=[(0, 256)],
        loaded_ranges=[(256, 1024)],
    )

    output1 = DummyModelRunnerOutput(hole_recovery_plans=[plan1])
    output2 = DummyModelRunnerOutput(hole_recovery_plans=[plan2])

    aggregated = aggregator.aggregate([output1, output2]).kv_connector_output

    assert aggregated.hole_recovery_plans == [plan1, plan2]
    assert not aggregated.is_empty()


def test_aggregate_tp_range_reports_conservatively():
    aggregator = KVOutputAggregator(expected_finished_count=2)
    rank0 = KVRangeLoadReport(
        request_id="req",
        expected_range=(0, 1280),
        loaded_ranges=[(0, 256), (512, 1280)],
        failed_ranges=[(256, 512)],
        recoverable_end=1280,
    )
    rank1 = KVRangeLoadReport(
        request_id="req",
        expected_range=(0, 1280),
        loaded_ranges=[(0, 768), (1024, 1280)],
        failed_ranges=[(768, 1024)],
        recoverable_end=1280,
    )

    aggregated = aggregator.aggregate(
        [
            DummyModelRunnerOutput(range_load_reports=[rank0]),
            DummyModelRunnerOutput(range_load_reports=[rank1]),
        ]
    ).kv_connector_output

    assert aggregated.hole_recovery_plans == [
        KVHoleRecoveryPlan(
            request_id="req",
            recoverable_end=1280,
            holes=[(256, 512), (768, 1024)],
            loaded_ranges=[(512, 768), (1024, 1280)],
        )
    ]


def test_aggregate_no_hole_reports_does_not_create_plan():
    aggregator = KVOutputAggregator(expected_finished_count=2)
    report = KVRangeLoadReport(
        request_id="req",
        expected_range=(0, 1024),
        loaded_ranges=[(0, 1024)],
        failed_ranges=[],
        recoverable_end=1024,
    )

    aggregated = aggregator.aggregate(
        [
            DummyModelRunnerOutput(range_load_reports=[report]),
            DummyModelRunnerOutput(range_load_reports=[report]),
        ]
    ).kv_connector_output

    assert aggregated.hole_recovery_plans == []
    assert aggregated.range_load_reports == [report, report]


def test_aggregate_tp_pipeline_registration_uses_earliest_failure():
    aggregator = KVOutputAggregator(expected_finished_count=2)
    rank0 = KVPipelinedRecoveryRegistration(
        request_id="req",
        pipeline_id="req",
        expected_range=(0, 1280),
        first_failed_range=(256, 512),
        reserved_end=1280,
    )
    rank1 = KVPipelinedRecoveryRegistration(
        request_id="req",
        pipeline_id="req",
        expected_range=(0, 1280),
        first_failed_range=(768, 1024),
        reserved_end=1280,
    )

    aggregated = aggregator.aggregate(
        [
            DummyModelRunnerOutput(pipeline_registrations=[rank0]),
            DummyModelRunnerOutput(pipeline_registrations=[rank1]),
        ]
    ).kv_connector_output

    assert aggregated.pipelined_recovery_registrations == [
        KVPipelinedRecoveryRegistration(
            request_id="req",
            pipeline_id="req",
            expected_range=(0, 1280),
            first_failed_range=(256, 512),
            reserved_end=1280,
        )
    ]

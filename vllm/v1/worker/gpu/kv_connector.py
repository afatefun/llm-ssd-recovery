# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import os
import time
from typing import TYPE_CHECKING, Any

import torch

from vllm.config import VllmConfig
from vllm.distributed.kv_transfer import (
    get_kv_transfer_group,
    has_kv_transfer_group,
    kv_transfer_state,
)
from vllm.distributed.kv_transfer.kv_connector.utils import copy_kv_blocks
from vllm.distributed.parallel_state import get_tp_group
from vllm.forward_context import (
    get_forward_context,
    is_forward_context_available,
    set_forward_context,
)
from vllm.logger import init_logger
from vllm.v1.outputs import (
    EMPTY_MODEL_RUNNER_OUTPUT,
    KVConnectorOutput,
    ModelRunnerOutput,
)

if TYPE_CHECKING:
    from vllm.v1.core.sched.output import SchedulerOutput

logger = init_logger(__name__)


class KVConnector:
    """KVConnector interface used by GPUModelRunner."""

    def pre_forward(self, scheduler_output: "SchedulerOutput", **kwargs: Any) -> None:
        pass

    def finish_forward(self) -> None:
        pass

    def post_forward(
        self, finished_req_ids: set[str], wait_for_save: bool = True
    ) -> KVConnectorOutput | None:
        return None

    def no_forward(self, scheduler_output: "SchedulerOutput") -> ModelRunnerOutput:
        return EMPTY_MODEL_RUNNER_OUTPUT

    def should_skip_forward(self, scheduler_output: "SchedulerOutput") -> bool:
        return False

    def set_disabled(self, disabled: bool) -> None:
        pass

    def reset_capture_state(self) -> None:
        pass

    def get_range_load_pipeline(self, request_id: str, pipeline_id: str):
        return None

    def cancel_range_load_pipeline(self, request_id: str, pipeline_id: str) -> None:
        pass

    def store_repaired_kv(
        self,
        request_id: str,
        pipeline_id: str,
        execution_id: int,
        ranges: list[tuple[int, int]],
    ) -> None:
        pass


class ActiveKVConnector(KVConnector):
    def __init__(
        self, vllm_config: VllmConfig, kv_caches_dict: dict[str, torch.Tensor]
    ):
        self.vllm_config = vllm_config
        self.kv_connector = get_kv_transfer_group()
        # Register kv caches with KV Connector if applicable.
        self.kv_connector.register_kv_caches(kv_caches_dict)
        self.kv_connector.set_host_xfer_buffer_ops(copy_kv_blocks)

        self._pending_load_kwargs: dict[str, Any] | None = None
        self._disabled = False

    def pre_forward(self, scheduler_output: "SchedulerOutput", **kwargs: Any) -> None:
        if self._disabled:
            return

        kv_connector_metadata = scheduler_output.kv_connector_metadata
        assert kv_connector_metadata is not None
        self.kv_connector.handle_preemptions(kv_connector_metadata)
        self.kv_connector.bind_connector_metadata(kv_connector_metadata)
        self._pending_load_kwargs = kwargs

        if scheduler_output.has_sync_kv_loads:
            # Sync loads need to run before this step's forward.
            self._start_load_kv()
        # Otherwise start the async load after forward to keep submission
        # off the critical path.

    def _start_load_kv(self) -> None:
        load_kwargs = self._pending_load_kwargs
        assert load_kwargs is not None
        self._pending_load_kwargs = None
        # TODO: sort out KV Connectors' use of forward_context
        if is_forward_context_available():
            self.kv_connector.start_load_kv(get_forward_context(), **load_kwargs)
        else:
            with set_forward_context(None, self.vllm_config):
                self.kv_connector.start_load_kv(get_forward_context(), **load_kwargs)

    def finish_forward(self) -> None:
        if not self._disabled:
            self.kv_connector.finish_forward()

    def reset_capture_state(self) -> None:
        self.kv_connector.reset_capture_state()

    def post_forward(
        self, finished_req_ids: set[str], wait_for_save: bool = True
    ) -> KVConnectorOutput | None:
        if self._disabled:
            return None

        if self._pending_load_kwargs is not None:
            self._start_load_kv()

        output = KVConnectorOutput()
        if wait_for_save:
            self.kv_connector.wait_for_save()
        transfer_results = self.kv_connector.get_transfer_results(finished_req_ids)
        output.finished_sending = transfer_results.finished_sending or None
        output.finished_recving = transfer_results.finished_recving or None
        output.failed_recving = transfer_results.failed_recving
        output.invalid_block_ids = self.kv_connector.get_block_ids_with_load_errors()
        get_hole_recovery_plans = getattr(
            self.kv_connector, "get_hole_recovery_plans", None
        )
        if get_hole_recovery_plans is not None:
            output.hole_recovery_plans = get_hole_recovery_plans()
        get_range_load_reports = getattr(
            self.kv_connector, "get_range_load_reports", None
        )
        if get_range_load_reports is not None:
            output.range_load_reports = get_range_load_reports()
        get_pipeline_registrations = getattr(
            self.kv_connector, "get_pipelined_recovery_registrations", None
        )
        if get_pipeline_registrations is not None:
            output.pipelined_recovery_registrations = get_pipeline_registrations()
        output.kv_connector_stats = self.kv_connector.get_kv_connector_stats()
        output.kv_cache_events = self.kv_connector.get_kv_connector_kv_cache_events()
        output.kv_connector_worker_meta = (
            self.kv_connector.build_connector_worker_meta()
        )
        self.kv_connector.clear_connector_metadata()
        return output

    def get_range_load_pipeline(self, request_id: str, pipeline_id: str):
        method = getattr(self.kv_connector, "get_range_load_pipeline", None)
        if not callable(method):
            return None
        return method(request_id, pipeline_id)

    def cancel_range_load_pipeline(self, request_id: str, pipeline_id: str) -> None:
        method = getattr(self.kv_connector, "cancel_range_load_pipeline", None)
        if callable(method):
            method(request_id, pipeline_id)

    def store_repaired_kv(
        self,
        request_id: str,
        pipeline_id: str,
        execution_id: int,
        ranges: list[tuple[int, int]],
    ) -> None:
        method = getattr(self.kv_connector, "store_repaired_kv", None)
        if callable(method):
            method(request_id, pipeline_id, execution_id, ranges)

    def should_skip_forward(self, scheduler_output: "SchedulerOutput") -> bool:
        if self._disabled or not scheduler_output.has_sync_kv_loads:
            return False
        kv_config = self.vllm_config.kv_transfer_config
        if kv_config is None or not kv_config.get_from_extra_config(
            "skip_failed_sync_forward", False
        ):
            return False
        has_reports = getattr(self.kv_connector, "has_range_load_reports", None)
        if not callable(has_reports) or not has_reports():
            return False
        peek_failed = getattr(self.kv_connector, "peek_sync_load_failed", None)
        local_failed = bool(peek_failed()) if callable(peek_failed) else False
        check_start_ns = time.perf_counter_ns()
        flag = torch.tensor(
            [int(local_failed)], dtype=torch.int32, device=torch.cuda.current_device()
        )
        global_failed = bool(get_tp_group().all_reduce(flag).item())
        if os.getenv("KV_HOLE_PROFILE") == "1":
            logger.info(
                "KV_HOLE_LOAD_STATUS step_id=%s tp_rank=%s "
                "load_status_check_us=%.3f failed=%s",
                scheduler_output.profile_step_id,
                get_tp_group().rank_in_group,
                (time.perf_counter_ns() - check_start_ns) / 1000,
                global_failed,
            )
        if global_failed:
            logger.info(
                "KV_HOLE_RECOVERY initial_forward_skipped step_id=%s",
                scheduler_output.profile_step_id,
            )
        return global_failed

    def no_forward(self, scheduler_output: "SchedulerOutput") -> ModelRunnerOutput:
        if self._disabled:
            return EMPTY_MODEL_RUNNER_OUTPUT

        self.pre_forward(scheduler_output)
        self.finish_forward()
        finished_req_ids = scheduler_output.finished_req_ids
        kv_connector_output = self.post_forward(finished_req_ids, wait_for_save=False)
        return ModelRunnerOutput.with_kv_conn_output_only(kv_connector_output)

    def set_disabled(self, disabled: bool) -> None:
        # Ensure that layer-wise connector hooks aren't called when disabled.
        kv_transfer_state._KV_CONNECTOR_AGENT = None if disabled else self.kv_connector
        self._disabled = disabled


NO_OP_KV_CONNECTOR = KVConnector()


def get_kv_connector(
    vllm_config: VllmConfig, kv_caches_dict: dict[str, torch.Tensor]
) -> KVConnector:
    if not has_kv_transfer_group():
        # No-op connector.
        return NO_OP_KV_CONNECTOR

    return ActiveKVConnector(vllm_config, kv_caches_dict)

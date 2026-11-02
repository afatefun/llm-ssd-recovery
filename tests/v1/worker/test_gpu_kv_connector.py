# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

import vllm.v1.worker.gpu.kv_connector as kv_connector_module
from vllm.config import KVTransferConfig
from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorTransferResults
from vllm.v1.worker.gpu.kv_connector import ActiveKVConnector


def _make_connector(
    monkeypatch: pytest.MonkeyPatch,
    events: list[str],
    extra_config: dict | None = None,
) -> ActiveKVConnector:
    backend = Mock()
    backend.handle_preemptions.side_effect = lambda _: events.append("handle")
    backend.bind_connector_metadata.side_effect = lambda _: events.append("bind")
    backend.start_load_kv.side_effect = lambda *_args, **_kwargs: events.append("start")
    backend.wait_for_save.side_effect = lambda: events.append("wait")
    backend.get_transfer_results.return_value = KVConnectorTransferResults()
    backend.get_block_ids_with_load_errors.return_value = set()
    backend.get_kv_connector_stats.return_value = None
    backend.get_kv_connector_kv_cache_events.return_value = None
    backend.build_connector_worker_meta.return_value = None
    backend.clear_connector_metadata.side_effect = lambda: events.append("clear")
    monkeypatch.setattr(kv_connector_module, "get_kv_transfer_group", lambda: backend)
    monkeypatch.setattr(
        kv_connector_module, "is_forward_context_available", lambda: True
    )
    monkeypatch.setattr(kv_connector_module, "get_forward_context", object)

    kv_config = KVTransferConfig(
        kv_connector="NixlConnector",
        kv_role="kv_consumer",
        kv_buffer_device="cpu",
        kv_connector_extra_config=extra_config or {},
    )
    connector = ActiveKVConnector(  # type: ignore[arg-type]
        SimpleNamespace(kv_transfer_config=kv_config), {}
    )
    events.clear()
    return connector


def _scheduler_output(has_sync_kv_loads: bool) -> SimpleNamespace:
    return SimpleNamespace(
        kv_connector_metadata=object(),
        finished_req_ids=set(),
        has_sync_kv_loads=has_sync_kv_loads,
        profile_step_id=7,
    )


@pytest.mark.parametrize("has_sync_kv_loads", [False, True])
def test_load_start_phase(
    monkeypatch: pytest.MonkeyPatch,
    has_sync_kv_loads: bool,
):
    events: list[str] = []
    connector = _make_connector(monkeypatch, events)
    output = _scheduler_output(has_sync_kv_loads)

    request_indices = torch.tensor([3, 1])
    request_ids = ["first", "second"]
    attn_metadata = {"layer": object()}
    connector.pre_forward(  # type: ignore[arg-type]
        output,
        request_state_indices=request_indices,
        request_ids=request_ids,
        attn_metadata=attn_metadata,
    )
    assert events == (
        ["handle", "bind", "start"] if has_sync_kv_loads else ["handle", "bind"]
    )

    connector.post_forward(set())
    assert events == ["handle", "bind", "start", "wait", "clear"]

    kwargs = connector.kv_connector.start_load_kv.call_args.kwargs
    assert kwargs["request_state_indices"] is request_indices
    assert kwargs["request_ids"] is request_ids
    assert kwargs["attn_metadata"] is attn_metadata

    # A subsequent step without a forward must not reuse the prior batch.
    connector.no_forward(_scheduler_output(False))  # type: ignore[arg-type]
    assert connector.kv_connector.start_load_kv.call_count == 2
    assert connector.kv_connector.start_load_kv.call_args.kwargs == {}


def test_no_forward_starts_deferred_load_once(monkeypatch: pytest.MonkeyPatch):
    events: list[str] = []
    connector = _make_connector(monkeypatch, events)

    connector.no_forward(_scheduler_output(False))  # type: ignore[arg-type]

    assert events == ["handle", "bind", "start", "clear"]


def test_sync_load_failure_uses_tp_consensus_to_skip_forward(monkeypatch):
    connector = _make_connector(monkeypatch, [], {"skip_failed_sync_forward": True})
    connector.kv_connector.has_range_load_reports.return_value = True
    connector.kv_connector.peek_sync_load_failed.return_value = True
    fake_flag = SimpleNamespace(item=lambda: 1)
    fake_group = Mock()
    fake_group.all_reduce.return_value = fake_flag
    monkeypatch.setattr(kv_connector_module, "get_tp_group", lambda: fake_group)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch, "tensor", lambda *_args, **_kwargs: fake_flag)

    assert connector.should_skip_forward(_scheduler_output(True))
    fake_group.all_reduce.assert_called_once_with(fake_flag)


def test_normal_request_does_not_enter_tp_consensus(monkeypatch):
    connector = _make_connector(monkeypatch, [])
    connector.kv_connector.has_range_load_reports.return_value = True
    get_tp_group = Mock()
    monkeypatch.setattr(kv_connector_module, "get_tp_group", get_tp_group)

    assert not connector.should_skip_forward(_scheduler_output(True))
    get_tp_group.assert_not_called()


def test_recovery_enabled_no_hole_checks_status_without_skipping(monkeypatch):
    connector = _make_connector(monkeypatch, [], {"skip_failed_sync_forward": True})
    connector.kv_connector.has_range_load_reports.return_value = True
    connector.kv_connector.peek_sync_load_failed.return_value = False
    fake_flag = SimpleNamespace(item=lambda: 0)
    fake_group = Mock()
    fake_group.all_reduce.return_value = fake_flag
    monkeypatch.setattr(kv_connector_module, "get_tp_group", lambda: fake_group)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch, "tensor", lambda *_args, **_kwargs: fake_flag)

    assert not connector.should_skip_forward(_scheduler_output(True))
    fake_group.all_reduce.assert_called_once_with(fake_flag)

# SPDX-License-Identifier: Apache-2.0

from dataclasses import dataclass, field
from types import SimpleNamespace

import torch

from vllm.model_executor.models.qwen3 import _run_ranged_paged_attention
from vllm.v1.worker.gpu.ranged_recovery import (
    KVRangeReadiness,
    make_loaded_range_groups,
)


@dataclass
class _Metadata:
    num_actual_tokens: int
    max_query_len: int
    query_start_loc: torch.Tensor
    max_seq_len: int
    seq_lens: torch.Tensor
    block_table: torch.Tensor
    slot_mapping: torch.Tensor
    extra: dict = field(default_factory=dict)


class _Impl:
    def __init__(self) -> None:
        self.calls: list[tuple[int, int]] = []

    def forward(self, _layer, q, _k, _v, _cache, metadata, output) -> None:
        self.calls.append((q.shape[0], metadata.seq_lens.shape[0]))
        output.zero_()


def _inputs():
    query_start_loc = torch.tensor([0, 2, 4, 6, 8, 10], dtype=torch.int32)
    slot_mapping = torch.arange(10, dtype=torch.int64)
    metadata = _Metadata(
        num_actual_tokens=10,
        max_query_len=2,
        query_start_loc=query_start_loc,
        max_seq_len=10,
        seq_lens=torch.tensor([2, 4, 6, 8, 10], dtype=torch.int32),
        block_table=torch.arange(20, dtype=torch.int32).reshape(5, 4),
        slot_mapping=slot_mapping,
    )
    q = torch.randn(10, 2, 4)
    return q, metadata, slot_mapping, torch.empty_like(q)


def test_ranged_attention_prefers_one_varlen_call():
    impl = _Impl()
    q, metadata, slot_mapping, output = _inputs()

    _run_ranged_paged_attention(
        impl,
        SimpleNamespace(kv_cache=object()),
        q,
        metadata,
        slot_mapping,
        output,
        group_size=4,
        force_grouped=False,
    )

    assert impl.calls == [(10, 5)]


def test_ranged_attention_grouped_fallback_uses_static_groups():
    impl = _Impl()
    q, metadata, slot_mapping, output = _inputs()

    _run_ranged_paged_attention(
        impl,
        SimpleNamespace(kv_cache=object()),
        q,
        metadata,
        slot_mapping,
        output,
        group_size=4,
        force_grouped=True,
    )

    assert impl.calls == [(8, 4), (2, 1)]


def test_range_groups_keep_stable_ids_and_overlap_boundaries():
    groups = make_loaded_range_groups((((256, 512), (768, 1024)), ((1280, 1536),)))

    assert [group.group_id for group in groups] == [0, 1]
    assert [group.readiness for group in groups] == [
        KVRangeReadiness.GPU_READY,
        KVRangeReadiness.GPU_READY,
    ]
    assert groups[0].storage_read_completion is None
    assert groups[0].gpu_copy_completion is None
    assert groups[0].kv_scatter_done is None

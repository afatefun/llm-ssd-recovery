# SPDX-License-Identifier: Apache-2.0
"""Model-agnostic execution helpers for ranged KV recovery.

The scheduler and model runner describe non-contiguous query ranges.  The
model itself should remain unaware of why those ranges are being evaluated.
For standard paged-attention decoder models, a normal model forward is enough
as long as every attention layer receives the ranged metadata and slot
mapping through :mod:`vllm.forward_context`.
"""

import inspect
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any

import torch

from vllm.config import VllmConfig
from vllm.config.compilation import CUDAGraphMode
from vllm.forward_context import get_forward_context, set_forward_context
from vllm.model_executor.layers.attention import Attention
from vllm.v1.attention.backends.flash_attn import FlashAttentionMetadata


class KVRangeReadiness(StrEnum):
    NOT_REQUESTED = "not_requested"
    READING = "reading"
    CPU_READY = "cpu_ready"
    GPU_COPYING = "gpu_copying"
    GPU_READY = "gpu_ready"
    KV_SCATTERED = "kv_scattered"
    CONSUMED = "consumed"


@dataclass
class KVRangeExecutionGroup:
    group_id: int
    ranges: tuple[tuple[int, int], ...]
    readiness: KVRangeReadiness = KVRangeReadiness.NOT_REQUESTED
    storage_read_completion: Any = None
    gpu_copy_completion: Any = None
    kv_scatter_done: Any = None


@dataclass
class PipelinedRecoveryProgress:
    """Worker-owned progress retained across streaming recovery slices."""

    request_id: str
    pipeline_id: str
    pipeline: Any
    scan_index: int = 0
    slice_index: int = 0
    loaded_indices: list[int] = field(default_factory=list)
    pending_tail_holes: list[int] = field(default_factory=list)
    ready_holes: list[int] = field(default_factory=list)
    holes: list[tuple[int, int]] = field(default_factory=list)
    recomputed_tokens: int = 0
    group_count: int = 0
    wait_read_ns: int = 0
    wait_copy_ns: int = 0
    group_size: int = 4
    recoverable_end: int = 0

    def promote_pending_tail_holes(self) -> None:
        """Make terminal failed chunks schedulable for recomputation.

        A failed run is normally promoted when the scanner encounters the
        next successfully loaded chunk.  At end-of-range there is no such
        sentinel, so leaving the run in ``pending_tail_holes`` would let the
        pipeline report final completion without ever recomputing or repair-
        storing those chunks.
        """
        if not self.pending_tail_holes:
            return
        for hole_index in self.pending_tail_holes:
            chunk = self.pipeline.chunks[hole_index]
            self.holes.append((chunk.start, chunk.end))
        self.ready_holes.extend(self.pending_tail_holes)
        self.pending_tail_holes.clear()

class RangedForwardImplementation(StrEnum):
    """Available ranged-forward implementations during migration."""

    GENERIC = "generic"
    MODEL = "model"


@dataclass(frozen=True)
class GenericRangedForwardContext:
    """Per-layer context consumed by the standard ``Attention.forward``."""

    attn_metadata: dict[str, FlashAttentionMetadata]
    slot_mapping: dict[str, torch.Tensor]
    layer_names: tuple[str, ...]


def make_loaded_range_groups(
    groups: tuple[tuple[tuple[int, int], ...], ...],
) -> list[KVRangeExecutionGroup]:
    """Build synchronous-v1 groups at the post-load GPU_READY boundary."""
    return [
        KVRangeExecutionGroup(
            group_id=group_id,
            ranges=ranges,
            readiness=KVRangeReadiness.GPU_READY,
        )
        for group_id, ranges in enumerate(groups)
    ]


def get_requested_ranged_forward_implementation(
    vllm_config: VllmConfig | None,
) -> RangedForwardImplementation:
    """Return the requested implementation.

    A runner assembled directly by unit tests may not have a ``VllmConfig``;
    retain the legacy model-owned path for those callers.  Real services use
    the generic path by default and may explicitly select ``model`` while the
    Qwen-specific compatibility implementation is still present.
    """
    if vllm_config is None or vllm_config.kv_transfer_config is None:
        return RangedForwardImplementation.MODEL
    value = vllm_config.kv_transfer_config.get_from_extra_config(
        "kv_hole_recovery_ranged_forward_impl", "generic"
    )
    try:
        return RangedForwardImplementation(str(value))
    except ValueError as exc:
        raise ValueError(
            "kv_hole_recovery_ranged_forward_impl must be 'generic' or 'model'"
        ) from exc


def _standard_attention_layers(
    vllm_config: VllmConfig,
) -> list[tuple[str, Attention]]:
    return [
        (name, layer)
        for name, layer in vllm_config.compilation_config.static_forward_context.items()
        if isinstance(layer, Attention)
    ]


def generic_ranged_forward_support_error(
    model: Any,
    vllm_config: VllmConfig | None,
) -> str | None:
    """Validate the generic path before any KV cache mutation occurs."""
    if vllm_config is None:
        return "generic ranged forward requires VllmConfig"
    layers = _standard_attention_layers(vllm_config)
    if not layers:
        return "model has no standard paged-attention layers"
    for name, layer in layers:
        if layer.impl.__class__.__name__ != "FlashAttentionImpl":
            return (
                f"attention layer {name} uses unsupported backend "
                f"{type(layer.impl).__name__}"
            )
        if layer.kv_sharing_target_layer_name is not None:
            return f"attention layer {name} uses cross-layer KV sharing"

    forward = getattr(model, "forward", None)
    if forward is None:
        return f"model {type(model).__name__} has no forward method"
    try:
        signature = inspect.signature(forward)
    except (TypeError, ValueError):
        return None
    parameters = signature.parameters
    accepts_kwargs = any(
        value.kind == inspect.Parameter.VAR_KEYWORD for value in parameters.values()
    )
    for required in ("input_ids", "positions"):
        if required not in parameters and not accepts_kwargs:
            return f"model forward does not accept {required}"
    for name, parameter in parameters.items():
        if name in {"input_ids", "positions"}:
            continue
        if parameter.kind in (
            inspect.Parameter.VAR_POSITIONAL,
            inspect.Parameter.VAR_KEYWORD,
        ):
            continue
        if parameter.default is inspect.Parameter.empty:
            return f"model forward requires unsupported argument {name}"
    return None


def build_generic_ranged_forward_context(
    vllm_config: VllmConfig,
    attn_metadata: FlashAttentionMetadata,
    slot_mapping: torch.Tensor,
) -> GenericRangedForwardContext:
    """Map one ranged layout onto every standard attention layer."""
    layers = _standard_attention_layers(vllm_config)
    if not layers:
        raise ValueError("model has no standard paged-attention layers")
    names = tuple(name for name, _ in layers)
    return GenericRangedForwardContext(
        attn_metadata={name: attn_metadata for name in names},
        slot_mapping={name: slot_mapping for name in names},
        layer_names=names,
    )


@contextmanager
def set_generic_ranged_forward_context(
    vllm_config: VllmConfig,
    attn_metadata: FlashAttentionMetadata,
    slot_mapping: torch.Tensor,
    num_tokens: int,
    group_size: int,
) -> Iterator[GenericRangedForwardContext]:
    """Install ranged metadata while executing the ordinary model forward."""
    context = build_generic_ranged_forward_context(
        vllm_config, attn_metadata, slot_mapping
    )
    with set_forward_context(
        context.attn_metadata,
        vllm_config,
        num_tokens=num_tokens,
        cudagraph_runtime_mode=CUDAGraphMode.NONE,
        slot_mapping=context.slot_mapping,
        # Ranged shapes are dynamic and currently execute eagerly.  This also
        # keeps the migration behavior aligned with the legacy model path.
        skip_compiled=True,
    ):
        # The standard Attention layer consumes this marker and takes its
        # model-agnostic eager ranged path.  Keeping the dispatch here avoids
        # duplicating QKV/norm/MLP code in every model while also avoiding the
        # two opaque custom-op dispatches per layer used by ordinary serving.
        get_forward_context().additional_kwargs["kv_hole_ranged_recovery"] = {
            "group_size": group_size,
            "force_grouped": False,
        }
        yield context

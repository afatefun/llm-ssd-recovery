# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace

import torch

from vllm.model_executor.layers.attention import Attention
from vllm.v1.worker.gpu.ranged_recovery import (
    build_generic_ranged_forward_context,
    generic_ranged_forward_support_error,
)


class FlashAttentionImpl:
    pass


class UnsupportedImpl:
    pass


class _GenericModel:
    def forward(
        self,
        input_ids,
        positions,
        intermediate_tensors=None,
        inputs_embeds=None,
    ):
        raise AssertionError("support validation must not execute the model")


def _attention(impl) -> Attention:
    layer = Attention.__new__(Attention)
    torch.nn.Module.__init__(layer)
    layer.impl = impl
    layer.kv_sharing_target_layer_name = None
    return layer


def _config(layers: dict[str, Attention]):
    return SimpleNamespace(
        compilation_config=SimpleNamespace(static_forward_context=layers)
    )


def test_generic_ranged_context_maps_metadata_and_slots_to_every_layer():
    config = _config(
        {
            "model.layers.0.self_attn.attn": _attention(FlashAttentionImpl()),
            "model.layers.1.self_attn.attn": _attention(FlashAttentionImpl()),
            # Non-attention entries in static_forward_context are ignored.
            "model.some_other_layer": object(),
        }
    )
    metadata = object()
    slots = torch.arange(8, dtype=torch.int64)

    assert generic_ranged_forward_support_error(_GenericModel(), config) is None
    context = build_generic_ranged_forward_context(config, metadata, slots)

    expected_names = (
        "model.layers.0.self_attn.attn",
        "model.layers.1.self_attn.attn",
    )
    assert context.layer_names == expected_names
    assert set(context.attn_metadata) == set(expected_names)
    assert set(context.slot_mapping) == set(expected_names)
    assert all(value is metadata for value in context.attn_metadata.values())
    assert all(value is slots for value in context.slot_mapping.values())


def test_generic_ranged_support_rejects_backend_before_execution():
    config = _config({"model.layers.0.self_attn.attn": _attention(UnsupportedImpl())})

    error = generic_ranged_forward_support_error(_GenericModel(), config)

    assert error is not None
    assert "unsupported backend UnsupportedImpl" in error


def test_generic_ranged_support_rejects_required_model_argument():
    class ModelWithExtraArgument:
        def forward(self, input_ids, positions, required_extra):
            raise AssertionError

    config = _config(
        {"model.layers.0.self_attn.attn": _attention(FlashAttentionImpl())}
    )

    error = generic_ranged_forward_support_error(ModelWithExtraArgument(), config)

    assert error == "model forward requires unsupported argument required_extra"

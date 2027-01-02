"""Fused sublayers preserve the public decoder, weight reload and graph contracts."""

import pytest
import torch

from tests.models.references.qwen3_8_flash_next import (
    QWEN3_8_FLASH_NEXT_CONFIG,
    decoder_inputs,
    random_layer,
)
from tileops.models._components.step import rope_cos_sin
from tileops.models.qwen3_8_flash_next.config import Qwen3_8FlashNextConfig
from tileops.models.qwen3_8_flash_next.layers import DecoderLayer, Step
from tileops.models.qwen3_8_flash_next.loader import load_layer
from tileops.models.qwen3_8_flash_next.ops import ModelOps

pytestmark = [pytest.mark.nightly, pytest.mark.sm90]


def test_fused_decoder_rejects_silu_gate():
    cfg = Qwen3_8FlashNextConfig(output_gate_type="silu")
    ModelOps(cfg)
    with pytest.raises(ValueError, match="fused_decode requires output_gate_type='sigmoid'"):
        ModelOps(cfg, fused_decode=True)


@pytest.mark.parametrize("layer_id", [0, 3], ids=["gdn-moe", "attention-moe"])
@pytest.mark.parametrize("seed", [19, 731])
@torch.inference_mode()
def test_fused_decoder_reload_and_graph(layer_id, seed):
    cfg = Qwen3_8FlashNextConfig()
    context, count = 64, 16
    inputs, ids = decoder_inputs(seed, context, count)
    layer = DecoderLayer(cfg, layer_id, context + count, inputs.device, pack_experts=True)
    table = rope_cos_sin(cfg, context + count, inputs.device)
    prefill = Step.build(0, context, table)
    steps = [Step.build(context + i, 1, table) for i in range(count)]
    ordinary, fused = ModelOps(cfg), ModelOps(cfg, fused_decode=True)

    def prepare(ops):
        layer.reset()
        return layer(ops, inputs[:context], ids[:, :context], prefill)

    def decode(ops):
        return [
            layer(
                ops,
                inputs[context + i : context + i + 1],
                ids[:, context + i : context + i + 1],
                step,
            )
            for i, step in enumerate(steps)
        ]

    def states():
        mixer = layer.mixer
        return (
            (mixer.state, mixer.conv_state)
            if layer_id == 0
            else (mixer.keys, mixer.values, mixer.indexer.raw_keys, mixer.indexer.block_keys)
        )

    # A new draw loaded into the same components must rebuild packed mixing weights.
    for weight_seed in [seed, seed + 1]:
        load_layer(
            layer, random_layer(QWEN3_8_FLASH_NEXT_CONFIG, layer_id, weight_seed, inputs.device)
        )
        assert layer.pack_experts
        assert layer.mlp.gate_up.data_ptr() == layer.joint_gate_up.data_ptr()
        assert layer.mlp.shared_down.data_ptr() == layer.joint_down[-1].data_ptr()
        expected_prefill = prepare(ordinary).clone()
        expected = [x.clone() for x in decode(ordinary)]
        expected_states = [x.clone() for x in states()]
        torch.testing.assert_close(prepare(fused), expected_prefill, rtol=0, atol=0)

        def check(outputs, expected=expected, expected_states=expected_states):
            for actual, truth in zip(outputs, expected, strict=True):
                torch.testing.assert_close(actual, truth, rtol=0, atol=0)
            for actual, truth in zip(states(), expected_states, strict=True):
                torch.testing.assert_close(actual, truth, rtol=0, atol=0)

        check(decode(fused))
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            prepare(fused)
            decode(fused)
        torch.cuda.current_stream().wait_stream(stream)
        prepare(fused)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            outputs = decode(fused)
        prepare(fused)
        graph.replay()
        check(outputs)
        del graph, outputs

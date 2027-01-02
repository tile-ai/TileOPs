"""Four Flash-Next layers against HF qwen4_exp: three GDN, one indexed attention,
with PLE in the second layer. Real channel widths, sixteen experts (top ten), a small
vocabulary and PLE table, on the same random bf16 weights in both implementations.
"""

from dataclasses import replace

import pytest
import torch

from tests.models.conftest import (
    Recorded,
    check_generate_takes_the_hf_argmax,
    check_request_after_another,
    check_request_logits_match,
)
from tests.models.references.checkpoint import read_tensors, write_checkpoint
from tests.models.references.qwen3_8_flash_next import (
    QWEN3_8_FLASH_NEXT_CONFIG,
    ReferenceRequest,
    gdn_torch_paths,
    hf_indexer_keys,
    random_checkpoint,
    reference_model,
)
from tests.models.references.rounding import check_within_rounding
from tileops.attention import NSAVarlenFwdOp
from tileops.models.qwen3_8_flash_next import Qwen3_8FlashNextConfig, Qwen3_8FlashNextForCausalLM
from tileops.models.qwen3_8_flash_next.layers import GatedDeltaNet
from tileops.models.qwen3_8_flash_next.loader import load_outside
from tileops.validation.workloads.device import run_device

pytestmark = pytest.mark.nightly

_TEXT = QWEN3_8_FLASH_NEXT_CONFIG["text_config"]


def _config(**changes):
    return {**QWEN3_8_FLASH_NEXT_CONFIG, "text_config": {**_TEXT, **changes}}


_SMALL = _config(
    num_hidden_layers=4,
    layer_types=_TEXT["layer_types"][:4],
    vocab_size=1024,
    eos_token_id=2,
    num_experts=16,
    ngram_vocab_size_base=67,
)
_TINY = _config(
    num_hidden_layers=2,
    layer_types=["linear_attention", "linear_attention"],
    hidden_size=128,
    hc_lowrank=32,
    vocab_size=64,
    eos_token_id=2,
    num_experts=2,
    num_experts_per_tok=1,
    moe_intermediate_size=64,
    shared_expert_intermediate_size=64,
    ple_embed_dim=128,
    ngram_vocab_size_base=17,
    num_attention_heads=2,
    num_key_value_heads=1,
    linear_num_key_heads=1,
    linear_num_value_heads=2,
    linear_key_head_dim=16,
    linear_value_head_dim=16,
)


@pytest.fixture(scope="module")
def checkpoint(tmp_path_factory):
    path = tmp_path_factory.mktemp("flash-next-small")
    write_checkpoint(path, _SMALL, random_checkpoint(_SMALL, seed=0))
    return path


@pytest.mark.parametrize(
    ("eos", "expected"),
    [(248044, 248044), ([248044, 248046], (248044, 248046))],
    ids=["scalar-eos", "multiple-eos"],
)
def test_config_reads_the_published_text_config(eos, expected):
    config = _config(eos_token_id=eos)
    cfg = Qwen3_8FlashNextConfig.from_hf(config)
    assert cfg == Qwen3_8FlashNextConfig.from_hf(config["text_config"])
    assert cfg == replace(Qwen3_8FlashNextConfig(), eos_token_id=expected)
    assert cfg.ple_eos_token_id == 248044
    assert cfg.num_hidden_layers == 48 and cfg.layer_types.count("linear_attention") == 36
    assert cfg.ple_layer_ids == (2,) and (cfg.num_experts, cfg.num_experts_per_tok) == (512, 10)


@pytest.mark.parametrize(
    ("change", "match"),
    [
        ({"attention_bias": True}, "attention_bias"),
        ({"output_gate_type": "silu"}, "output_gate_type"),
        ({"output_gate_type": None}, "output_gate_type"),
        ({"indexer_kv_heads": 2}, "indexer_kv_heads"),
        ({"norm_topk_prob": False}, "norm_topk_prob"),
        ({"tie_word_embeddings": True}, "tie_word_embeddings"),
        ({"dtype": "float16"}, "dtype"),
        ({"eos_token_id": []}, "eos_token_id"),
        ({"ple_layer_ids": [0]}, "ple_layer_ids"),
        ({"ple_layer_ids": [2, 2]}, "ple_layer_ids"),
        ({"ple_layer_ids": [4]}, "PLE"),
        ({"layer_types": ["linear_attention"]}, "layer_types"),
        ({"hidden_act": "gelu"}, "hidden_act"),
        ({"mamba_ssm_dtype": "bfloat16"}, "mamba_ssm_dtype"),
        ({"rope_parameters": {**_TEXT["rope_parameters"], "rope_type": "linear"}}, "rope_type"),
        (
            {"rope_parameters": {**_TEXT["rope_parameters"], "mrope_interleaved": False}},
            "mrope_interleaved",
        ),
        ({"layer_types": ["unknown", *_TEXT["layer_types"][1:]]}, "unsupported layer_types"),
        ({"ple_layer_ids": [49]}, "ple_layer_ids"),
        ({"num_experts_per_tok": 0}, "num_experts_per_tok"),
        ({"num_experts_per_tok": 513}, "num_experts_per_tok"),
        (
            {"rope_parameters": {**_TEXT["rope_parameters"], "mrope_section": [10, 10, 10]}},
            "mrope_section",
        ),
        ({"linear_value_head_dim": 64}, "GDN key and value head dimensions"),
    ],
)
def test_config_refuses_unsupported_semantics(change, match):
    with pytest.raises(ValueError, match=match):
        Qwen3_8FlashNextConfig.from_hf(_config(**change))


def test_config_refuses_quantized_weights():
    with pytest.raises(ValueError, match="quantization_config"):
        Qwen3_8FlashNextConfig.from_hf({**_config(), "quantization_config": {}})


def test_config_refuses_missing_output_gate_type():
    config = _config()
    del config["text_config"]["output_gate_type"]
    with pytest.raises(ValueError, match="output_gate_type"):
        Qwen3_8FlashNextConfig.from_hf(config)


@pytest.mark.parametrize("bad", ["missing-ple", "extra-layer", "extra-outside"])
def test_loader_refuses_missing_or_unused_tensors(tmp_path, bad):
    tensors = random_checkpoint(_TINY, 0)
    if bad == "missing-ple":
        del tensors["model.language_model.layers.1.ple.key_proj.weight"]
    elif bad == "extra-layer":
        tensors["model.language_model.layers.1.extra"] = torch.zeros(1)
    else:
        tensors["model.language_model.extra"] = torch.zeros(1)
    write_checkpoint(tmp_path, _TINY, tensors)
    with pytest.raises(ValueError, match="missing|unused"):
        Qwen3_8FlashNextForCausalLM.from_pretrained(tmp_path, device=run_device(), max_seq_len=16)


def test_loader_places_ple_by_layer_id_and_skips_vision_and_mtp(tmp_path):
    write_checkpoint(tmp_path, _TINY, random_checkpoint(_TINY, 0))
    model = Qwen3_8FlashNextForCausalLM.from_pretrained(
        tmp_path, device=run_device(), max_seq_len=16
    )
    assert model._layers[0].ple is None and model._layers[1].ple is not None
    assert model._embed.shape == model._lm_head.shape == (64, 128)


_REQUESTS = {"short": ([5], 6), "chunked": ([130, 67, 64], 4), "long": ([2051], 5)}


@pytest.mark.sm90
@pytest.mark.parametrize(("chunks", "decode_steps"), list(_REQUESTS.values()), ids=list(_REQUESTS))
@pytest.mark.parametrize("fused_decode", [False, True], ids=["public-ops", "fused-decode"])
def test_layers_logits_and_state_match_hf(checkpoint, chunks, decode_steps, fused_decode):
    mine = Qwen3_8FlashNextForCausalLM.from_pretrained(
        checkpoint,
        device=run_device(),
        max_seq_len=2112,
        cuda_graph=False,
        fused_decode=fused_decode,
    )
    mine._ops.attention = NSAVarlenFwdOp(block_size=4, validate_inputs=True)
    records = [[] for _ in mine._layers]
    mine._layers = [
        Recorded(layer, lambda out, *_, r=r: r.append(out.clone()))
        for layer, r in zip(mine._layers, records, strict=True)
    ]
    lengths = chunks + [1] * decode_steps
    g = torch.Generator().manual_seed(1)
    ids = torch.randint(0, 1024, (1, sum(lengths)), generator=g).to(run_device())
    # EOS at a chunk boundary exercises the n-gram history's segment reset.
    ids[0, chunks[0] - 1] = 2
    with gdn_torch_paths() as ran:
        exact, rounded = (
            ReferenceRequest(reference_model(checkpoint, dtype, run_device()))
            for dtype in (torch.float32, torch.bfloat16)
        )
        logits = ([], [], [])
        layers = [([], [], []) for _ in mine._layers]
        start = 0
        for n in lengths:
            call = ids[:, start : start + n]
            for out, model in zip(logits, (mine, exact, rounded), strict=True):
                out.append(model(call, start))
            for i, (actual, expected, rnd) in enumerate(layers):
                actual.append(records[i].pop())
                expected.append(exact.layers[i][0])
                rnd.append(rounded.layers[i][0])
            start += n
    assert ran["torch_chunk_gated_delta_rule"] == 6 * len(chunks)
    assert ran["torch_recurrent_gated_delta_rule"] == 6 * decode_steps
    for i, outs in enumerate(layers):
        check_within_rounding(*outs, f"layer {i} hidden")
    check_within_rounding(*logits, "logits")
    for i, layer in enumerate(mine._layers):
        states = [ref.cache.layers[i] for ref in (exact, rounded)]
        if isinstance(layer.mixer, GatedDeltaNet):
            mixer = layer.mixer
            width = mixer.conv_state.shape[-1]
            check_within_rounding(
                [mixer.state], *([s.recurrent_states[0]] for s in states), f"GDN {i}"
            )
            check_within_rounding(
                [mixer.conv_state], *([s.conv_states[0][..., -width:]] for s in states), f"conv {i}"
            )
        else:
            for name in ("keys", "values"):
                ours = getattr(layer.mixer, name)[:start].permute(1, 0, 2)
                check_within_rounding(
                    [ours], *([getattr(s, name)[0]] for s in states), f"attention {name}"
                )
            indexer = layer.mixer.indexer
            ratio = indexer.cfg.indexer_compress_ratio
            (exact_blocks, exact_tail), (rounded_blocks, rounded_tail) = (
                hf_indexer_keys(s, start, indexer.cfg) for s in states
            )
            complete = exact_blocks.shape[0]
            check_within_rounding(
                [indexer.block_keys[:complete]], [exact_blocks], [rounded_blocks], "indexer keys"
            )
            tail = torch.arange(complete * ratio, start, device=indexer.raw_keys.device) % ratio
            check_within_rounding(
                [indexer.raw_keys[tail]],
                [exact_tail],
                [rounded_tail],
                "indexer tail keys",
            )
        if layer.ple is not None:
            for ref in (exact, rounded):
                assert torch.equal(layer.ple.context, ref.cache.get_conv_state(i, state_idx=2))
            width = layer.ple.conv_state.shape[-1]
            check_within_rounding(
                [layer.ple.conv_state],
                *(
                    [ref.cache.get_conv_state(i, state_idx=1)[..., -width:]]
                    for ref in (exact, rounded)
                ),
                "PLE conv",
            )


@pytest.mark.sm90
def test_generate_takes_the_hf_argmax(checkpoint):
    check_generate_takes_the_hf_argmax(
        Qwen3_8FlashNextForCausalLM,
        checkpoint,
        1024,
        ReferenceRequest,
        reference_model,
        gdn_torch_paths,
    )


@pytest.mark.sm90
def test_decode_graph_replays_across_blocks_and_requests(checkpoint, graph_calls):
    """One captured step follows moving positions, block closures and top-k eviction,
    including reuse after a reset and after chunked prefill."""
    eager, graph = (
        Qwen3_8FlashNextForCausalLM.from_pretrained(
            checkpoint, device=run_device(), max_seq_len=2112, cuda_graph=capture
        )
        for capture in (False, True)
    )
    ids = torch.randint(0, 1024, (1, 2112), generator=torch.Generator().manual_seed(3)).to(
        run_device()
    )
    for lengths in ([3] + [1] * 14, [130, 67, 64] + [1] * 14, [2051] + [1] * 14):
        check_request_logits_match(eager, graph, ids, lengths)
    assert graph_calls == {"capture_end": 1, "replay": 41}


@pytest.mark.sm90
def test_reset_clears_gdn_ple_and_attention_history(checkpoint):
    used, fresh = (
        Qwen3_8FlashNextForCausalLM.from_pretrained(
            checkpoint, device=run_device(), max_seq_len=32, cuda_graph=False
        )
        for _ in range(2)
    )
    ids = torch.randint(0, 1024, (2, 12), generator=torch.Generator().manual_seed(4)).to(
        run_device()
    )
    check_request_after_another(used, fresh, (ids[:1], [11, 1]), (ids[1:], [5, 6, 1]))


@pytest.mark.sm90
@pytest.mark.parametrize("fused_decode", [False, True], ids=["public-ops", "fused-decode"])
def test_layer_by_layer_timing_runs_the_same_forward(checkpoint, fused_decode):
    from scripts.model_throughput_rows.common import sample_layer, sample_outside
    from scripts.model_throughput_rows.qwen3_8_flash_next import flash_next_layer_by_layer

    whole = Qwen3_8FlashNextForCausalLM.from_pretrained(
        checkpoint,
        device=run_device(),
        max_seq_len=20,
        cuda_graph=False,
        fused_decode=fused_decode,
    )
    alone = Qwen3_8FlashNextForCausalLM(
        whole.config, device=whole.device, max_seq_len=20, fused_decode=fused_decode
    )
    tensors = read_tensors(checkpoint, "cpu", ("model.visual.", "mtp."))
    load_outside(alone, sample_outside(tensors, alone.device))
    ids = torch.randint(0, 1024, (1, 20), generator=torch.Generator().manual_seed(5)).to(
        alone.device
    )
    prompt, tokens, lengths = ids[:, :13], ids[:, 13:].split(1, dim=1), (5, 13)
    with torch.accelerator.device_index(alone.device.index), torch.inference_mode():
        prefill, decode, pl, dl = flash_next_layer_by_layer(
            alone, lambda i: sample_layer(tensors, i, alone.device), prompt, tokens, lengths
        )
    for n in lengths:
        assert torch.equal(pl[n], whole(prompt[:, :n], 0))
    for i, (token, actual) in enumerate(zip(tokens, dl, strict=True)):
        assert torch.equal(actual, whole(token, 13 + i))
    assert alone._layers == [None] * 4
    assert min(prefill.values()) > 0 and decode > 0

"""Flash-Next components against the runner's unmodified Transformers qwen4_exp.

Every component uses real channel widths; the long QwenAtten boundary test narrows only the
projection input width. Floating outputs and states use the reference's own rounding
noise; integer histories and selected token sets are exact.
"""

import importlib
import json
from dataclasses import asdict, replace

import pytest
import torch

from models.qwen3_8_flash_next.config import Qwen3_8FlashNextConfig
from models.qwen3_8_flash_next.layers import (
    PLE,
    GatedDeltaNet,
    GatedResidual,
    MoE,
    QwenAtten,
    QwenAttenIndexer,
    Step,
)
from models.qwen3_8_flash_next.loader import (
    load_gated_residual,
    load_gdn,
    load_indexer,
    load_moe,
    load_ple,
    load_qwen_atten,
)
from models.qwen3_8_flash_next.ops import ModelOps
from workloads.device import run_device
from workloads.models.qwen3_8_flash_next import (
    gdn_torch_paths,
    indexer_scores,
    inject_residual,
    make_case,
    selection_mask,
)
from workloads.models.rounding import check_within_rounding

pytestmark = pytest.mark.nightly


@torch.no_grad()
def test_moe_outputs_match_hf():
    """All 512 experts at published widths, with multi-token and single-token calls.

    Reusing the component across calls exercises the stateless decode path; the shared
    expert has a nonconstant sigmoid gate, and routed weights are renormalized top-10.
    """
    cfg = Qwen3_8FlashNextConfig()
    case = make_case("moe", asdict(cfg), 17, run_device())
    ops, component = ModelOps(cfg), MoE(cfg)
    weights = case.rounded.state_dict()
    load_moe(component, weights)
    assert not weights
    for x in (case.x, case.x[:1]):
        actual = component(ops, x)
        assert actual.shape == x.shape and actual.dtype == x.dtype and actual.device == x.device
        check_within_rounding(
            [actual],
            [case.reference(x.float()[None]).squeeze(0)],
            [case.rounded(x[None]).squeeze(0)],
            "MoE routed and gated shared outputs",
        )


@pytest.fixture(scope="module")
def gdn_case():
    cfg = Qwen3_8FlashNextConfig()
    return cfg, make_case("gdn", asdict(cfg), 71, run_device())


@pytest.mark.sm90
@pytest.mark.parametrize("chunks", [(65,), (1, 2, 62, 1, 5)], ids=["prefill", "chunk-and-decode"])
@torch.no_grad()
def test_gdn_outputs_and_states_match_hf(gdn_case, chunks):
    """Published widths, a partial prefill tile, short cached chunks and cached decode, each
    chunk checked on its own."""
    cfg, case = gdn_case
    ops, component = ModelOps(cfg), GatedDeltaNet(cfg, case.x.device)
    load_gdn(component, case.rounded.state_dict())
    ref_cache, bf_cache = case.cache(), case.cache()
    width = component.conv_state.shape[-1]
    actual, position, decodes = [], 0, 0
    with gdn_torch_paths() as ran:
        for i, count in enumerate(chunks):
            x = case.x[position : position + count]
            out = component(ops, x, Step.build(position, count, case.cos, case.sin))
            assert out.shape == x.shape and out.dtype == x.dtype and out.device == x.device
            actual.append(out)
            check_within_rounding(
                [out],
                [case.reference(x.float()[None], cache_params=ref_cache).squeeze(0)],
                [case.rounded(x[None], cache_params=bf_cache).squeeze(0)],
                f"GDN outputs of chunk {i}",
            )
            check_within_rounding(
                [component.state],
                [ref_cache.get_recurrent_state(0)],
                [bf_cache.get_recurrent_state(0)],
                f"GDN recurrent state after chunk {i}",
            )
            check_within_rounding(
                [component.conv_state],
                [ref_cache.get_conv_state(0)[..., -width:]],
                [bf_cache.get_conv_state(0)[..., -width:]],
                f"GDN convolution history after chunk {i}",
            )
            decodes += count == 1 and position > 0
            position += count
        full_x = case.x[:position]
        full_ref = case.reference(full_x.float()[None]).squeeze(0)
        full_bf = case.rounded(full_x[None]).squeeze(0)
    # Both references run each decode step on HF's torch recurrence and convolution update.
    assert ran["torch_recurrent_gated_delta_rule"] == ran["causal_conv1d_update"] == 2 * decodes
    check_within_rounding([torch.cat(actual)], [full_ref], [full_bf], "GDN chunk equivalence")


@pytest.mark.sm90
@torch.no_grad()
def test_gdn_reset_clears_both_histories(gdn_case):
    """A new request reproduces its fresh output and states after unrelated cached tokens."""
    cfg, case = gdn_case
    ops, component = ModelOps(cfg), GatedDeltaNet(cfg, case.x.device)
    load_gdn(component, case.rounded.state_dict())
    step = Step.build(0, 3, case.cos, case.sin)
    fresh = component(ops, case.x[:3], step)
    state, conv = component.state.clone(), component.conv_state.clone()
    component(ops, case.x[3:4], Step.build(3, 1, case.cos, case.sin))
    component.reset()
    assert torch.count_nonzero(component.state) == 0
    assert torch.count_nonzero(component.conv_state) == 0
    repeated = component(ops, case.x[:3], step)
    torch.testing.assert_close(repeated, fresh, rtol=0, atol=0)
    torch.testing.assert_close(component.state, state, rtol=0, atol=0)
    torch.testing.assert_close(component.conv_state, conv, rtol=0, atol=0)


def _gated_residual_case(kind):
    cfg = Qwen3_8FlashNextConfig()
    case = make_case(kind, asdict(cfg), 17, run_device())
    ops = ModelOps(cfg)
    component = GatedResidual(cfg, use_combine=kind != "final")
    load_gated_residual(component, case.rounded.state_dict())
    return case, ops, component


@torch.no_grad()
def test_gated_residual_mixing_and_injection_match_hf():
    case, ops, component = _gated_residual_case("residual")
    actual, injection = component.mix(ops, case.x)
    expected, rounded = case.reference(case.x.float()), case.rounded(case.x)
    check_within_rounding(
        [actual, injection],
        [expected[0], expected[2].unsqueeze(-1)],
        [rounded[0], rounded[2].unsqueeze(-1)],
        "residual mixing",
    )
    # Use the same supplied branch in all three paths to isolate residual injection.
    branch = case.x[:, : component.cfg.hidden_size].contiguous()
    result = component.combine(ops, case.x, branch, injection)
    truth = inject_residual(case.x.float(), branch.float(), expected[2])
    bf16 = inject_residual(case.x, branch, rounded[2])
    check_within_rounding([result], [truth], [bf16], "residual injection")


@torch.no_grad()
def test_final_residual_mixer_matches_hf_without_injection():
    case, ops, component = _gated_residual_case("final")
    actual, injection = component.mix(ops, case.x)
    expected, rounded = case.reference(case.x.float()), case.rounded(case.x)
    assert injection is None
    check_within_rounding([actual], [expected], [rounded], "final residual mixer")


@pytest.mark.parametrize("chunks", [(19,), (1, 2, 6, 1, 9)], ids=["prefill", "chunk-and-decode"])
@torch.no_grad()
def test_ple_outputs_and_history_match_hf(chunks):
    cfg = Qwen3_8FlashNextConfig()
    case = make_case("ple", asdict(cfg), sum(chunks), run_device())
    ops, component = ModelOps(cfg), PLE(cfg, case.x.device)
    load_ple(component, case.rounded.state_dict())
    ref_cache, bf_cache = case.cache(), case.cache()
    actual, position = [], 0
    for i, count in enumerate(chunks):
        x, ids = case.x[position : position + count], case.tokens[position : position + count]
        actual.append(component(ops, x, ids, Step.build(position, count, case.cos, case.sin)))
        check_within_rounding(
            actual[-1:],
            [case.reference(x.float()[None], ids[None], ref_cache).squeeze(0)],
            [case.rounded(x[None], ids[None], bf_cache).squeeze(0)],
            f"PLE outputs of chunk {i}",
        )
        assert torch.equal(component.context, bf_cache.get_conv_state(0, state_idx=2))
        check_within_rounding(
            [component.conv_state],
            [ref_cache.get_conv_state(0, state_idx=1)],
            [bf_cache.get_conv_state(0, state_idx=1)],
            f"PLE convolution history after chunk {i}",
        )
        position += count
    full_expected = case.reference(case.x.float()[None], case.tokens[None], None).squeeze(0)
    full_rounded = case.rounded(case.x[None], case.tokens[None], None).squeeze(0)
    check_within_rounding(
        [torch.cat(actual)], [full_expected], [full_rounded], "PLE chunk equivalence"
    )
    component.reset()
    assert torch.all(component.context == cfg.eos_token_id)
    assert torch.count_nonzero(component.conv_state) == 0
    reset_output = component(
        ops, case.x, case.tokens, Step.build(0, case.x.shape[0], case.cos, case.sin)
    )
    check_within_rounding([reset_output], [full_expected], [full_rounded], "PLE reset")


@pytest.mark.parametrize("long", [False, True], ids=["published-width", "selection-boundary"])
@torch.no_grad()
def test_qwen_atten_outputs_selection_and_cache_match_hf(long):
    cfg = replace(Qwen3_8FlashNextConfig(), hidden_size=128) if long else Qwen3_8FlashNextConfig()
    chunks = (2049, 1, 1, 1, 1, 3) if long else (1, 2, 1, 5, 1)
    case = make_case("qwen_atten", asdict(cfg), sum(chunks), run_device())
    ops, component = ModelOps(cfg), QwenAtten(cfg, sum(chunks), case.x.device)
    load_qwen_atten(component, case.rounded.state_dict())
    ref_cache, bf_cache = case.cache(), case.cache()
    actual, selected = [], []
    hook = case.rounded.indexer.register_forward_hook(
        lambda module, args, output: selected.append(output)
    )
    position = 0
    try:
        for i, count in enumerate(chunks):
            x = case.x[position : position + count]
            out, blocks = component(ops, x, Step.build(position, count, case.cos, case.sin))
            actual.append(out)
            check_within_rounding(
                [out],
                [case.attention_call(case.reference, x.float(), position, ref_cache)],
                [case.attention_call(case.rounded, x, position, bf_cache)],
                f"QwenAtten output of chunk {i}",
            )
            end = position + count
            mask = selection_mask(blocks, position, end, cfg.indexer_compress_ratio)
            assert torch.equal(mask, selected[-1][0, 0] == 0)
            check_within_rounding(
                [component.indexer.raw_keys[:end]],
                [ref_cache.layers[1].indexer_keys[0]],
                [bf_cache.layers[1].indexer_keys[0]],
                "QwenAtten raw indexer keys",
            )
            complete = end // cfg.indexer_compress_ratio
            if complete:
                check_within_rounding(
                    [component.indexer.block_keys[:complete]],
                    [case.block_keys(case.reference, ref_cache)],
                    [case.block_keys(case.rounded, bf_cache)],
                    "QwenAtten compressed indexer keys",
                )
            for name in ("keys", "values"):
                check_within_rounding(
                    [getattr(component, name)[:end]],
                    [getattr(ref_cache.layers[1], name)[0].transpose(0, 1)],
                    [getattr(bf_cache.layers[1], name)[0].transpose(0, 1)],
                    f"QwenAtten {name} cache after chunk {i}",
                )
            position = end
    finally:
        hook.remove()
    component.reset()
    assert torch.count_nonzero(component.indexer.raw_keys) == 0
    assert torch.count_nonzero(component.indexer.block_keys) == 0
    assert torch.count_nonzero(component.keys) == 0
    assert torch.count_nonzero(component.values) == 0
    full, _ = component(ops, case.x, Step.build(0, case.x.shape[0], case.cos, case.sin))
    truth = case.attention_call(case.reference, case.x.float(), 0, case.cache())
    bf16 = case.attention_call(case.rounded, case.x, 0, case.cache())
    check_within_rounding([full], [truth], [bf16], "QwenAtten reset")
    check_within_rounding([torch.cat(actual)], [truth], [bf16], "QwenAtten chunk equivalence")


@torch.no_grad()
def test_indexer_scores_keep_float32_and_relu_each_head():
    cfg = replace(Qwen3_8FlashNextConfig(), hidden_size=128)
    case = make_case("qwen_atten", asdict(cfg), 8, run_device())
    weights = case.rounded.indexer.state_dict()
    ops, indexer = ModelOps(cfg), QwenAttenIndexer(cfg, 8, case.x.device)
    load_indexer(indexer, weights)
    q = case.x.view(2, 4, 128)
    keys = case.x
    actual = indexer.scores(ops, q, keys)
    expected = indexer_scores(q, keys)
    assert actual.dtype == torch.float32
    torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("bad", ["rank", "dtype", "capacity", "rotary-width"])
@torch.no_grad()
def test_qwen_atten_refuses_invalid_calls_before_mutating_state(bad):
    cfg = replace(Qwen3_8FlashNextConfig(), hidden_size=128)
    case = make_case("qwen_atten", asdict(cfg), 4, run_device())
    ops, component = ModelOps(cfg), QwenAtten(cfg, 3, case.x.device)
    load_qwen_atten(component, case.rounded.state_dict())
    x, cos, sin = case.x[:2], case.cos, case.sin
    if bad == "rank":
        x = x.unsqueeze(0)
    elif bad == "dtype":
        x = x.float()
    elif bad == "capacity":
        x = case.x
    else:
        cos, sin = cos[:, :1], sin[:, :1]
    with pytest.raises(ValueError):
        component(ops, x, Step.build(0, x.shape[0], cos, sin))
    assert torch.count_nonzero(component.indexer.raw_keys) == 0
    assert torch.count_nonzero(component.keys) == 0


@torch.no_grad()
def test_ple_refuses_misaligned_token_ids_before_mutating_history():
    cfg = replace(Qwen3_8FlashNextConfig(), hidden_size=128, ple_embed_dim=128)
    case = make_case("ple", asdict(cfg), 3, run_device())
    ops, component = ModelOps(cfg), PLE(cfg, case.x.device)
    load_ple(component, case.rounded.state_dict())
    with pytest.raises(ValueError, match="input_ids"):
        component(ops, case.x, case.tokens[:2], Step.build(0, 3, case.cos, case.sin))
    assert torch.all(component.context == cfg.eos_token_id)
    assert torch.count_nonzero(component.conv_state) == 0


@pytest.mark.parametrize("start, tokens", [(-1, 1), (0, 0)], ids=["negative-start", "no-tokens"])
def test_step_refuses_an_empty_or_negative_range(start, tokens):
    table = torch.zeros(4, 2, dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="nonnegative start_pos and positive token count"):
        Step.build(start, tokens, table, table)


@torch.no_grad()
def test_step_token_count_mismatch_does_not_mutate_caches():
    cfg = replace(Qwen3_8FlashNextConfig(), hidden_size=128, ple_embed_dim=128)
    case = make_case("ple", asdict(cfg), 3, run_device())
    ple = PLE(cfg, case.x.device)
    qwen_atten = QwenAtten(cfg, 3, case.x.device)
    gdn = GatedDeltaNet(cfg, case.x.device)
    # Deliberately leave weights unloaded: metadata must be checked before execution.
    ops = ModelOps(cfg)
    step = Step.build(0, 2, case.cos, case.sin)
    for component in (ple, qwen_atten, gdn):
        with pytest.raises(ValueError, match="token count"):
            if component is ple:
                ple(ops, case.x, case.tokens, step)
            else:
                component(ops, case.x[:, : cfg.hidden_size].contiguous(), step)
    assert torch.all(ple.context == cfg.eos_token_id)
    assert torch.count_nonzero(ple.conv_state) == 0
    assert torch.count_nonzero(qwen_atten.indexer.raw_keys) == 0
    assert torch.count_nonzero(qwen_atten.keys) == 0
    assert torch.count_nonzero(gdn.state) == 0
    assert torch.count_nonzero(gdn.conv_state) == 0


@pytest.mark.parametrize("bad", ["missing", "unused"])
@torch.no_grad()
def test_loader_rejects_incomplete_or_unused_tensors(bad):
    cfg = replace(
        Qwen3_8FlashNextConfig(),
        hidden_size=128,
        ple_embed_dim=128,
        num_experts=16,
        moe_intermediate_size=64,
        shared_expert_intermediate_size=64,
    )
    for kind, component, loader in (
        ("moe", MoE(cfg), load_moe),
        ("residual", GatedResidual(cfg), load_gated_residual),
        ("ple", PLE(cfg, run_device()), load_ple),
        ("qwen_atten", QwenAtten(cfg, 3, run_device()), load_qwen_atten),
        ("gdn", GatedDeltaNet(cfg, run_device()), load_gdn),
    ):
        case = make_case(kind, asdict(cfg), 3, run_device())
        weights = case.rounded.state_dict()
        if bad == "missing":
            weights.pop(next(iter(weights)))
        else:
            weights["unexpected.weight"] = case.x
        keys = set(weights)
        with pytest.raises(ValueError, match=rf"{bad} \['"):
            loader(component, weights)
        assert set(weights) == keys


@pytest.fixture
def component_throughput(monkeypatch, tmp_path):
    """Run a selected CLI row with short prefill/decode sequences on the real components."""
    throughput = importlib.import_module("scripts.model_throughput")
    cfg = replace(
        Qwen3_8FlashNextConfig(),
        hidden_size=128,
        ple_embed_dim=128,
        num_experts=16,
        moe_intermediate_size=64,
        shared_expert_intermediate_size=64,
    )
    monkeypatch.setattr(throughput, "Qwen3_8FlashNextConfig", lambda: cfg)
    monkeypatch.setattr(throughput, "PREFILL_LENGTHS", (3, 5))
    monkeypatch.setattr(throughput, "DECODE_STEPS", 2)
    output = tmp_path / "throughput.json"

    def run(kind):
        row = f"qwen3_8_flash_next/{kind}"
        monkeypatch.setattr(
            "sys.argv", ["model_throughput.py", "--models", row, "--output", str(output)]
        )
        status = throughput.main()
        return status, json.loads(output.read_text())

    return run


@pytest.mark.parametrize(
    "kind",
    [
        "residual",
        "final",
        "ple",
        "indexer",
        "qwen_atten",
        "moe",
        pytest.param("gdn", marks=pytest.mark.sm90),
    ],
)
def test_component_throughput_entrypoint_reports_selected_row(kind, component_throughput):
    status, results = component_throughput(kind)
    assert status == 0
    row = f"qwen3_8_flash_next/{kind}"
    assert set(results) == {row}
    result = results[row]
    assert result["test_suite"] == "qwen3_8_flash_next_components"
    for key in ("prefill_tokens_per_s", "decode_tokens_per_s"):
        assert set(result[key]) == {"3", "5"}
        assert all(value > 0 for value in result[key].values())


@pytest.mark.parametrize(
    "kind", ["ple", "indexer", "qwen_atten", pytest.param("gdn", marks=pytest.mark.sm90)]
)
def test_stateful_throughput_starts_each_reading_from_fresh_history(
    kind, component_throughput, monkeypatch
):
    positions, starts, resets = {}, [], []
    # Check nested QwenAtten indexer state too: a warmup must not leak its position into timing.
    for cls in (PLE, QwenAttenIndexer, QwenAtten, GatedDeltaNet):
        original_reset, original_call = cls.reset, cls.__call__

        def reset(self, original=original_reset):
            original(self)
            positions[self] = 0
            resets.append(self)

        def call(self, ops, x, *args, original=original_call):
            step = args[-1]
            assert step.start_pos == positions[self]
            starts.append(step.start_pos)
            out = original(self, ops, x, *args)
            positions[self] = step.end_pos
            return out

        monkeypatch.setattr(cls, "reset", reset)
        monkeypatch.setattr(cls, "__call__", call)
    status, _ = component_throughput(kind)
    assert status == 0
    assert resets and {0, 3, 4, 5, 6} <= set(starts)

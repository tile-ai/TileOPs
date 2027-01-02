"""Flash-Next components against the runner's unmodified Transformers qwen4_exp.

Every component uses real channel widths; the long QwenAtten boundary test narrows only the
projection input width. Floating outputs and states use the reference's own rounding
noise; integer histories and selected token sets are exact.
"""

from dataclasses import asdict, replace

import pytest
import torch

from tests.models.conftest import Recorded
from tests.models.references.qwen3_8_flash_next import (
    gdn_torch_paths,
    hf_indexer_keys,
    inject_residual,
    make_case,
    selection_mask,
)
from tests.models.references.rounding import check_within_rounding
from tileops.models._components.moe import MoE, load_moe
from tileops.models.qwen3_8_flash_next.config import Qwen3_8FlashNextConfig
from tileops.models.qwen3_8_flash_next.layers import (
    PLE,
    GatedDeltaNet,
    GatedResidual,
    QwenAtten,
    Step,
)
from tileops.models.qwen3_8_flash_next.loader import (
    load_gated_residual,
    load_gdn,
    load_ple,
    load_qwen_atten,
)
from tileops.models.qwen3_8_flash_next.ops import ModelOps
from tileops.validation.workloads.device import run_device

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
            out = component(ops, x, Step.build(position, count, case.cos_sin))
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
    step = Step.build(0, 3, case.cos_sin)
    fresh = component(ops, case.x[:3], step)
    state, conv = component.state.clone(), component.conv_state.clone()
    component(ops, case.x[3:4], Step.build(3, 1, case.cos_sin))
    component.reset()
    assert torch.count_nonzero(component.state) == 0
    assert torch.count_nonzero(component.conv_state) == 0
    repeated = component(ops, case.x[:3], step)
    torch.testing.assert_close(repeated, fresh, rtol=0, atol=0)
    torch.testing.assert_close(component.state, state, rtol=0, atol=0)
    torch.testing.assert_close(component.conv_state, conv, rtol=0, atol=0)


def _gated_residual_case(kind, cfg):
    case = make_case(kind, asdict(cfg), 17, run_device())
    ops = ModelOps(cfg)
    component = GatedResidual(cfg, use_combine=kind != "final")
    load_gated_residual(component, case.rounded.state_dict())
    return case, ops, component


@pytest.mark.parametrize("hc_count", [4, 2], ids=["fused", "composition"])
@torch.no_grad()
def test_gated_residual_mixing_and_injection_match_hf(hc_count):
    cfg = Qwen3_8FlashNextConfig(hc_count=hc_count)
    case, ops, component = _gated_residual_case("residual", cfg)
    assert (ops.gated_inject is not None) == (hc_count == 4)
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
    case, ops, component = _gated_residual_case("final", Qwen3_8FlashNextConfig())
    actual, injection = component.mix(ops, case.x)
    expected, rounded = case.reference(case.x.float()), case.rounded(case.x)
    assert injection is None
    check_within_rounding([actual], [expected], [rounded], "final residual mixer")


@pytest.mark.parametrize(
    ("chunks", "eos"),
    [((19,), 248044), ((1, 2, 6, 1, 9), 248044), ((1, 2, 6, 1, 9), (248044, 248046))],
    ids=["prefill", "chunk-and-decode", "multiple-eos"],
)
@torch.no_grad()
def test_ple_outputs_and_history_match_hf(chunks, eos):
    cfg = replace(Qwen3_8FlashNextConfig(), eos_token_id=eos)
    case = make_case("ple", asdict(cfg), sum(chunks), run_device())
    ops, component = ModelOps(cfg), PLE(cfg, case.x.device)
    load_ple(component, case.rounded.state_dict())
    assert torch.all(component.context == cfg.ple_eos_token_id)
    if isinstance(eos, tuple):
        # The other generation EOS is an ordinary token for HF n-gram segmentation.
        case.tokens[5] = eos[1]
    ref_cache, bf_cache = case.cache(), case.cache()
    actual, position = [], 0
    for i, count in enumerate(chunks):
        x, ids = case.x[position : position + count], case.tokens[position : position + count]
        actual.append(component(ops, x, ids, Step.build(position, count, case.cos_sin)))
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
    assert torch.all(component.context == cfg.ple_eos_token_id)
    assert torch.count_nonzero(component.conv_state) == 0
    reset_output = component(ops, case.x, case.tokens, Step.build(0, case.x.shape[0], case.cos_sin))
    check_within_rounding([reset_output], [full_expected], [full_rounded], "PLE reset")


@pytest.mark.parametrize("long", [False, True], ids=["published-width", "selection-boundary"])
@torch.no_grad()
def test_qwen_atten_outputs_selection_and_cache_match_hf(long):
    from transformers.masking_utils import build_selection_mask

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
    position, scored_until = 0, 0

    def record_scores(scores, q, k, starts, ends):
        nonlocal scored_until
        expected = torch.arange(scored_until, scored_until + q.shape[1], device=q.device)
        expected = ((expected + 1) // cfg.indexer_compress_ratio).to(torch.int32)
        assert torch.equal(ends[0], expected)
        assert torch.count_nonzero(starts) == 0
        future = torch.arange(k.shape[1], device=k.device) >= ends[..., None]
        assert torch.isneginf(scores.masked_select(future)).all()
        scored_until += q.shape[1]

    ops.index_scores = Recorded(ops.index_scores, record_scores)
    try:
        for i, count in enumerate(chunks):
            scored_until = position
            x = case.x[position : position + count]
            out, blocks = component(ops, x, Step.build(position, count, case.cos_sin))
            actual.append(out)
            check_within_rounding(
                [out],
                [case.attention_call(case.reference, x.float(), position, ref_cache)],
                [case.attention_call(case.rounded, x, position, bf_cache)],
                f"QwenAtten output of chunk {i}",
            )
            end = position + count
            if end >= cfg.indexer_compress_ratio:
                assert scored_until == end
            mask = selection_mask(blocks, position, end, cfg.indexer_compress_ratio)
            # HF's indexer returns the selected key positions; its attention masks the rest.
            assert torch.equal(mask, build_selection_mask(selected[-1][0], end))
            (exact_blocks, exact_tail), (rounded_blocks, rounded_tail) = (
                hf_indexer_keys(c.layers[1], end, cfg) for c in (ref_cache, bf_cache)
            )
            complete = exact_blocks.shape[0]
            check_within_rounding(
                [component.indexer.block_keys[:complete]],
                [exact_blocks],
                [rounded_blocks],
                "QwenAtten compressed indexer keys",
            )
            ratio = cfg.indexer_compress_ratio
            tail = torch.arange(complete * ratio, end, device=out.device) % ratio
            check_within_rounding(
                [component.indexer.raw_keys[tail]],
                [exact_tail],
                [rounded_tail],
                "QwenAtten tail indexer keys",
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
    scored_until = 0
    full, _ = component(ops, case.x, Step.build(0, case.x.shape[0], case.cos_sin))
    truth = case.attention_call(case.reference, case.x.float(), 0, case.cache())
    bf16 = case.attention_call(case.rounded, case.x, 0, case.cache())
    check_within_rounding([full], [truth], [bf16], "QwenAtten reset")
    check_within_rounding([torch.cat(actual)], [truth], [bf16], "QwenAtten chunk equivalence")


@pytest.mark.parametrize(
    "field, value, match",
    [
        ("hc_count", 0, "power of two"),
        ("hc_count", 3, "power of two"),
        ("num_key_value_heads", 5, "num_attention_heads"),
        ("linear_num_key_heads", 32, "linear_num_value_heads"),
        ("indexer_budget", 2047, "indexer_budget"),
        ("rotary_dim", 63, "rotary_dim"),
        ("rotary_dim", 192, "indexer_head_dim"),
        ("output_gate_type", "swish", "output_gate_type"),
    ],
)
def test_config_refuses_what_the_components_do_not_compute(field, value, match):
    with pytest.raises(ValueError, match=match):
        replace(Qwen3_8FlashNextConfig(), **{field: value})


@pytest.mark.parametrize(
    "bad",
    [
        "rank",
        "dtype",
        "capacity",
        "rotary-width",
        "rotary-lanes",
        "table-float8_e4m3fn",
        "negative-start",
        "no-tokens",
    ],
)
@torch.no_grad()
def test_qwen_atten_refuses_invalid_calls_before_mutating_state(bad):
    cfg = replace(Qwen3_8FlashNextConfig(), hidden_size=128)
    if bad == "rotary-lanes":
        # A width the config and table checks accept, whose head the fused q/k kernel cannot
        # hold in one warp.
        cfg = replace(cfg, rotary_dim=36)
    case = make_case("qwen_atten", asdict(cfg), 4, run_device())
    ops, component = ModelOps(cfg), QwenAtten(cfg, 3, case.x.device)
    load_qwen_atten(component, case.rounded.state_dict())
    x, cos_sin, start = case.x[:2], case.cos_sin, 0
    if bad == "rank":
        x = x.unsqueeze(0)
    elif bad == "dtype":
        x = x.float()
    elif bad == "capacity":
        x = case.x
    elif bad == "rotary-width":
        cos_sin = cos_sin[:, :2]
    elif bad == "negative-start":
        start = -1
    elif bad == "no-tokens":
        x = x[:0]
    elif bad.startswith("table-"):
        cos_sin = cos_sin.to(getattr(torch, bad.removeprefix("table-")))
    with pytest.raises(ValueError):
        component(ops, x, Step.build(start, x.shape[0], cos_sin))
    for cache in (component.indexer.raw_keys, component.indexer.block_keys):
        assert torch.count_nonzero(cache) == 0
    for cache in (component.keys, component.values):
        assert torch.count_nonzero(cache) == 0


@torch.no_grad()
def test_ple_refuses_misaligned_token_ids_before_mutating_history():
    cfg = replace(Qwen3_8FlashNextConfig(), hidden_size=128, ple_embed_dim=128)
    case = make_case("ple", asdict(cfg), 3, run_device())
    ops, component = ModelOps(cfg), PLE(cfg, case.x.device)
    load_ple(component, case.rounded.state_dict())
    with pytest.raises(ValueError, match="input_ids"):
        component(ops, case.x, case.tokens[:2], Step.build(0, 3, case.cos_sin))
    assert torch.all(component.context == cfg.ple_eos_token_id)
    assert torch.count_nonzero(component.conv_state) == 0


@torch.no_grad()
def test_step_token_count_mismatch_does_not_mutate_caches():
    cfg = replace(Qwen3_8FlashNextConfig(), hidden_size=128, ple_embed_dim=128)
    case = make_case("ple", asdict(cfg), 3, run_device())
    ple = PLE(cfg, case.x.device)
    qwen_atten = QwenAtten(cfg, 3, case.x.device)
    gdn = GatedDeltaNet(cfg, case.x.device)
    # Deliberately leave weights unloaded: metadata must be checked before execution.
    ops = ModelOps(cfg)
    step = Step.build(0, 2, case.cos_sin)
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


def _observable_state(kind, component):
    if kind == "gdn":
        return [component.state, component.conv_state]
    if kind == "ple":
        return [component.context, component.conv_state]
    if kind == "qwen_atten":
        indexer = component.indexer
        return [component.keys, component.values, indexer.raw_keys, indexer.block_keys]
    return []


@pytest.mark.parametrize(
    "kind",
    ["residual", "final", "ple", "qwen_atten", "moe", pytest.param("gdn", marks=pytest.mark.sm90)],
)
@torch.no_grad()
def test_component_throughput_rows_replay_the_eager_calls(kind):
    """The nightly's component rows (``scripts/model_throughput_rows``) time each component, and
    the prefill and decode they replay from CUDA graphs write the eager calls' outputs and
    state, after a reset and on updated inputs."""
    from scripts.model_throughput_rows import common
    from scripts.model_throughput_rows import qwen3_8_flash_next as rows

    cfg = replace(
        Qwen3_8FlashNextConfig(),
        hidden_size=128,
        ple_embed_dim=128,
        num_experts=16,
        moe_intermediate_size=64,
        shared_expert_intermediate_size=64,
    )
    row = rows.time_component(
        run_device(), common.RunSizes(prefill_lengths=(3, 5), decode_steps=2), kind=kind, config=cfg
    )
    assert row["test_suite"] == "qwen3_8_flash_next_components"
    for key in ("prefill_tokens_per_s", "decode_tokens_per_s"):
        assert set(row[key]) == {"3", "5"}, kind
        assert all(value > 0 for value in row[key].values()), kind

    case = make_case(kind, asdict(cfg), 7, run_device())
    component, call, reset = rows.flash_next_component(kind, cfg, case, 7)
    prefill = Step.build(0, 5, case.cos_sin)
    steps = [Step.build(5 + i, 1, case.cos_sin) for i in range(2)]

    def prefilled():
        reset()
        call(prefill)

    # (phase, untimed preparation, replayed calls, the tokens they read)
    phases = (
        ("prefill", reset, lambda: [call(prefill)], slice(0, 5)),
        ("decode", prefilled, lambda: [call(step) for step in steps], slice(5, 7)),
    )
    for phase, prepare, run, tokens in phases:
        prepare()
        graph, outputs = common.captured(run)
        for update in (False, True):
            if update:
                case.x[tokens].copy_(torch.randn_like(case.x[tokens]))
                case.tokens[tokens].copy_(torch.randint_like(case.tokens[tokens], 256))
            prepare()
            expected = [out.clone() for out in run()]
            expected_state = [t.clone() for t in _observable_state(kind, component)]
            prepare()
            graph.replay()
            where = f"{kind} {phase}, update={update}"
            for actual, truth in zip(outputs, expected, strict=True):
                assert torch.equal(actual, truth), f"{where}: output"
            for actual, truth in zip(
                _observable_state(kind, component), expected_state, strict=True
            ):
                assert torch.equal(actual, truth), f"{where}: state"

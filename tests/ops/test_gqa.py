import math

import pytest
import torch

from tests.compile_contract import assert_op_owns_graph_nodes
from tests.workload_test_base import FixtureBase, check, check_overlapping_streams
from tileops.attention import GQADenseBwdOp, GQADenseFwdOp, GQADenseWithLSEFwdOp, GQAVarlenFwdOp
from tileops.validation.workloads.attention.gqa.dense import (
    GQADensePrefillWorkload,
    dense_gqa_logits,
    dense_gqa_ref,
    dense_gqa_verification,
)
from tileops.validation.workloads.attention.gqa.dense_bwd import GQABwdCall, GQABwdWorkload
from tileops.validation.workloads.attention.gqa.varlen import GQAVarlenScaledWorkload
from tileops.validation.workloads.device import run_device
from tileops.validation.workloads.numerics import compare_outputs
from tileops.validation.workloads.workload_base import manifest_call


@pytest.mark.sm90
@pytest.mark.parametrize(
    "heads, has_sinks",
    [
        pytest.param(4, True, marks=pytest.mark.smoke, id="group4-sinks"),
        pytest.param(8, False, marks=pytest.mark.full, id="group8"),
    ],
)
def test_gqa_dense_fp8_long_causal_tails(heads: int, has_sinks: bool) -> None:
    """A causal call over 4097 keys overlaps softmax with PV, with partial Q and KV tiles."""
    workload = GQADensePrefillWorkload(
        1,
        129,
        4097,
        heads,
        1,
        128,
        torch.float8_e4m3fn,
        out_dtype=torch.float16,
        is_causal=True,
        has_sinks=has_sinks,
    )
    inputs = workload.gen_inputs()
    check(workload, GQADenseFwdOp(is_causal=True, out_dtype=torch.float16), *inputs)


def _quantize_fa3(x: torch.Tensor, heads_kv: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize ``x [B, S, H, D]`` to e4m3 with one descale per batch and KV head, the
    ``[B, H_kv]`` FA3 contract; the query heads of a KV head share its descale."""
    batch, seq_len, heads, dim = x.shape
    grouped = x.reshape(batch, seq_len, heads_kv, heads // heads_kv, dim)
    descale = grouped.abs().amax(dim=(1, 3, 4)).clamp(min=1e-4) / 448.0
    x_fp8 = torch.clamp(grouped / descale[:, None, :, None, None], -448.0, 448.0).to(
        torch.float8_e4m3fn
    )
    return x_fp8.reshape(batch, seq_len, heads, dim).contiguous(), descale.float().contiguous()


@pytest.mark.sm90
@pytest.mark.parametrize(
    "seq_len, out_dtype, is_causal",
    [
        pytest.param(897, torch.float16, False, marks=pytest.mark.smoke, id="s897-fp16-tail"),
        pytest.param(896, torch.bfloat16, False, marks=pytest.mark.smoke, id="s896-bf16"),
        pytest.param(897, torch.float16, True, marks=pytest.mark.full, id="s897-fp16-causal"),
    ],
)
def test_gqa_dense_fp8_matches_dequantized_reference(
    seq_len: int, out_dtype: torch.dtype, is_causal: bool
) -> None:
    """FP8 Q/K/V with ``[B, H_kv]`` descales match attention over their dequantized values."""
    batch, heads, heads_kv, dim = 1, 8, 2, 128
    torch.manual_seed(123)
    q, k, v = (
        torch.randn(batch, seq_len, h, dim, device=run_device(), dtype=torch.float16) * 0.25
        for h in (heads, heads_kv, heads_kv)
    )
    (q_fp8, q_scale), (k_fp8, k_scale), (v_fp8, v_scale) = (
        _quantize_fa3(q, heads_kv),
        _quantize_fa3(k, heads_kv),
        _quantize_fa3(v, heads_kv),
    )
    workload = GQADensePrefillWorkload(
        batch,
        seq_len,
        seq_len,
        heads,
        heads_kv,
        dim,
        torch.float8_e4m3fn,
        out_dtype=out_dtype,
        is_causal=is_causal,
    )
    inputs = (q_fp8, k_fp8, v_fp8, q_scale, k_scale, v_scale)
    # The reference returns out_dtype, which check() asserts.
    check(workload, GQADenseFwdOp(out_dtype=out_dtype, is_causal=is_causal), *inputs)


@pytest.mark.sm90
@pytest.mark.parametrize(
    "seq_len_q, seq_len_kv, heads, heads_kv, is_causal",
    [
        pytest.param(448, 448, 8, 2, False, marks=pytest.mark.smoke, id="noncausal-short"),
        pytest.param(128, 512, 8, 2, True, marks=pytest.mark.smoke, id="causal-below-diag"),
        pytest.param(6945, 6945, 2, 1, False, marks=pytest.mark.smoke, id="noncausal-long"),
    ],
)
def test_gqa_dense_fp8_preserves_running_max_across_kv_tiles(
    seq_len_q: int, seq_len_kv: int, heads: int, heads_kv: int, is_causal: bool
) -> None:
    """Earlier KV tiles with much larger logits than later tiles keep the running maximum
    monotone so ``scores_scale`` never overflows to inf/NaN across any FP8 softmax path."""
    workload = GQADensePrefillWorkload(
        1,
        seq_len_q,
        seq_len_kv,
        heads,
        heads_kv,
        128,
        torch.float8_e4m3fn,
        out_dtype=torch.bfloat16,
        is_causal=is_causal,
    )
    q, k, v, q_scale, k_scale, v_scale, *_ = workload.gen_inputs()
    # Exact powers of two in e4m3: tile 0 sits at +65.3 log2 and later tiles at -65.3 log2,
    # so dropping the running maximum overflows exp2(+130.6) to inf -> NaN.
    q.fill_(2.0)
    k.fill_(-2.0)
    k[:, :224].fill_(2.0)
    v.fill_(-1.0)
    v[:, :224].fill_(1.0)
    q_scale.fill_(1.0)
    k_scale.fill_(1.0)
    v_scale.fill_(1.0)

    op = GQADenseFwdOp(is_causal=is_causal, out_dtype=torch.bfloat16)
    check(workload, op, q, k, v, q_scale, k_scale, v_scale)


@pytest.mark.sm90
@pytest.mark.smoke
@pytest.mark.parametrize("batch", [1, 2])
def test_gqa_dense_serves_changing_sequence_lengths(batch: int) -> None:
    heads, heads_kv, dim = 8, 2, 128
    op = GQADenseFwdOp(is_causal=True)

    for seq_len_q, seq_len_kv in (
        (2, 270),
        (2, 271),
        (160, 270),
        (896, 896),
        (2, 270),
    ):
        workload = GQADensePrefillWorkload(
            batch, seq_len_q, seq_len_kv, heads, heads_kv, dim, torch.float16
        )
        check(workload, op, *workload.gen_inputs())


@pytest.mark.in_tree_kernels
@pytest.mark.sm90
@pytest.mark.parametrize(
    "shape, dtype",
    [
        pytest.param((2, 1, 1025, 8, 2, 128), torch.float16, id="decode", marks=pytest.mark.smoke),
        pytest.param(
            (1, 200, 1025, 8, 2, 64), torch.bfloat16, id="prefill", marks=pytest.mark.smoke
        ),
    ],
)
def test_gqa_dense_weighs_keys_equally_at_a_scale_fp32_rounds_to_zero(
    shape: tuple, dtype: torch.dtype
) -> None:
    """A score scale whose product with log2(e) rounds to zero in FP32 makes every logit zero;
    no program may multiply a masked key's infinite logit by that zero."""
    torch.manual_seed(0)
    workload = GQADensePrefillWorkload(*shape, dtype, sm_scale=1e-50)
    op = GQADenseFwdOp(is_causal=True, sm_scale=1e-50)
    check(workload, op, *workload.gen_inputs())


@pytest.mark.in_tree_kernels
@pytest.mark.sm90
@pytest.mark.smoke
def test_gqa_dense_weighs_keys_equally_when_the_scale_vanishes_under_a_cap_fp32_cannot_invert() -> (
    None
):
    """Every logit is zero whatever the cap, so a cap whose reciprocal overflows FP32 must not
    turn them into NaN; the output is the mean of the values, which a torch reference
    dividing by that cap cannot give."""
    torch.manual_seed(0)
    workload = GQADensePrefillWorkload(
        2, 1, 1025, 8, 2, 128, torch.float16, sm_scale=1e-50, softcap=1e-50
    )
    q, k, v = workload.gen_inputs()[:3]
    out = GQADenseFwdOp(is_causal=True, sm_scale=1e-50, softcap=1e-50)(q, k, v)
    mean = v.float().mean(dim=1, keepdim=True)
    mean = mean.repeat_interleave(workload.heads // workload.heads_kv, dim=2)
    compare_outputs(out, mean.to(out.dtype), workload.verification(q))


@pytest.mark.in_tree_kernels
@pytest.mark.sm90
@pytest.mark.smoke
def test_gqa_dense_follows_a_score_scale_changed_to_and_from_one_fp32_rounds_to_zero() -> None:
    """The zero query that stands in for a vanishing scale follows the op's current scale."""
    torch.manual_seed(0)
    op = GQADenseFwdOp(is_causal=True)
    for scale in (0.125, 1e-50, 0.125):
        workload = GQADensePrefillWorkload(2, 1, 1025, 8, 2, 128, torch.float16, sm_scale=scale)
        op.sm_scale = scale
        check(workload, op, *workload.gen_inputs())


@pytest.mark.smoke
def test_gqa_dense_decode_combines_splits_at_large_scores() -> None:
    """Queries and keys scaled by 4 put each split's base-2 log-sum-exp between about 40
    and 90, where bfloat16 steps by 0.25 or 0.5: the combine must read it in float32."""
    torch.manual_seed(0)
    workload = GQADensePrefillWorkload(8, 1, 2048, 8, 2, 128, torch.bfloat16)
    q, k, *rest = workload.gen_inputs()
    check(workload, GQADenseFwdOp(is_causal=True), q * 4, k * 4, *rest)


@pytest.mark.parametrize(
    "batch, heads, kv, dtype, softcap, rotary_dim, rope_layout, tune, dim",
    [
        pytest.param(
            1, 8, 63, torch.float16, 0.0, None, "neox", False, 256, marks=pytest.mark.smoke
        ),
        pytest.param(
            16, 8, 8192, torch.bfloat16, 0.0, None, "neox", False, 256, marks=pytest.mark.smoke
        ),
        pytest.param(
            2, 71, 129, torch.float16, 0.0, None, "neox", False, 256, marks=pytest.mark.full
        ),
        pytest.param(
            1, 8, 8193, torch.bfloat16, 50.0, None, "neox", False, 256, marks=pytest.mark.full
        ),
        pytest.param(
            3, 8, 129, torch.float16, 0.0, None, "neox", True, 256, marks=pytest.mark.full
        ),
        pytest.param(
            1,
            8,
            129,
            torch.float16,
            0.0,
            64,
            "neox",
            False,
            256,
            marks=[pytest.mark.full, pytest.mark.sm90],
        ),
        pytest.param(
            2,
            8,
            513,
            torch.bfloat16,
            2.0,
            256,
            "interleaved",
            False,
            256,
            marks=[pytest.mark.full, pytest.mark.sm90],
        ),
        # Fused RoPE with a softcap at D=128.
        pytest.param(
            2,
            8,
            513,
            torch.bfloat16,
            2.0,
            128,
            "interleaved",
            False,
            128,
            marks=[pytest.mark.full, pytest.mark.sm90],
            id="d128-rope-softcap",
        ),
    ],
)
def test_gqa_dense_decode_wide_heads(
    batch, heads, kv, dtype, softcap, rotary_dim, rope_layout, tune, dim
):
    """Dense decode with 256-wide heads, including short caches and fused RoPE."""
    workload = GQADensePrefillWorkload(
        batch,
        1,
        kv,
        heads,
        1,
        dim,
        dtype,
        softcap=softcap,
        rotary_dim=rotary_dim,
        rope_layout=rope_layout,
    )
    op = GQADenseFwdOp(
        is_causal=True,
        softcap=softcap,
        pos_encoding_mode="none" if rotary_dim is None else "rope",
        rotary_dim=rotary_dim,
        rope_layout=rope_layout,
    )
    if tune:
        op.request_tune()
    check(workload, op, *workload.gen_inputs())


@pytest.mark.smoke
@pytest.mark.usefixtures("isolated_dynamo")
def test_gqa_dense_decode_d256_compile():
    """One compiled Op serves short, split and trailing partial KV tiles."""
    workload = GQADensePrefillWorkload(1, 1, 1, 8, 1, 256, torch.bfloat16)
    inputs = workload.gen_inputs()
    op = GQADenseFwdOp(is_causal=True)
    assert_op_owns_graph_nodes(op, *inputs)
    compiled = torch.compile(op, fullgraph=True)
    check(workload, op, *inputs, runs=compiled)
    for kv in (129, 63):
        changed = GQADensePrefillWorkload(1, 1, kv, 8, 1, 256, torch.bfloat16)
        check(changed, op, *changed.gen_inputs(), runs=compiled)


class GQABwdFixture(FixtureBase):
    # Head dim 64 reaches the pipelined kernel, its heads_kv == heads case the one-group
    # path; head dim 128 reaches the warp-specialized kernel. On 132 SMs its grouped cases
    # take, in order: one query head per tile with dK/dV partials, two heads per tile with
    # partials, and the whole group per tile.
    PARAMS = [
        (
            "batch, seq_len, heads, heads_kv, dim, causal, dtype, tune",
            [
                pytest.param(
                    1, 1024, 8, 4, 64, False, torch.float16, False, marks=pytest.mark.smoke
                ),
                pytest.param(
                    1, 1024, 8, 4, 64, False, torch.bfloat16, False, marks=pytest.mark.smoke
                ),
                # Head dim 128: the warp-specialized backward.
                pytest.param(
                    1, 256, 8, 2, 128, True, torch.bfloat16, False, marks=pytest.mark.smoke
                ),
                pytest.param(
                    1, 1024, 8, 8, 64, False, torch.float16, False, marks=pytest.mark.full
                ),
                pytest.param(
                    1,
                    256,
                    4,
                    4,
                    128,
                    True,
                    torch.float16,
                    False,
                    marks=pytest.mark.full,
                    id="1-256-4-4-128-True-dtype5-False",
                ),
                pytest.param(
                    2,
                    1024,
                    32,
                    8,
                    128,
                    True,
                    torch.float16,
                    False,
                    marks=pytest.mark.full,
                    id="2-1024-32-8-128-True-dtype6-False",
                ),
                pytest.param(
                    4,
                    512,
                    32,
                    16,
                    128,
                    True,
                    torch.bfloat16,
                    False,
                    marks=pytest.mark.full,
                    id="4-512-32-16-128-True-dtype7-False",
                ),
                pytest.param(
                    4,
                    2048,
                    64,
                    4,
                    128,
                    False,
                    torch.float16,
                    False,
                    marks=[pytest.mark.full, pytest.mark.large_memory],
                    id="4-2048-64-4-128-False-dtype8-False",
                ),
                pytest.param(
                    16,
                    2048,
                    16,
                    16,
                    128,
                    False,
                    torch.float16,
                    False,
                    marks=[pytest.mark.full, pytest.mark.large_memory],
                    id="16-2048-16-16-128-False-dtype9-False",
                ),
                pytest.param(
                    4,
                    4096,
                    16,
                    16,
                    128,
                    False,
                    torch.bfloat16,
                    True,
                    marks=[pytest.mark.full, pytest.mark.large_memory],
                    id="4-4096-16-16-128-False-dtype10-True",
                ),
            ],
        ),
    ]


@GQABwdFixture
def test_gqa_bwd(
    batch: int,
    seq_len: int,
    heads: int,
    heads_kv: int,
    dim: int,
    causal: bool,
    dtype: torch.dtype,
    tune: bool,
) -> None:
    workload = GQABwdWorkload(batch, heads, heads_kv, seq_len, dim, causal, dtype)
    op = GQADenseBwdOp(causal)
    if tune:
        op.request_tune()
    check(workload, op, *workload.gen_inputs())


@pytest.mark.smoke
def test_gqa_bwd_call_builds_o_and_lse_at_its_sm_scale() -> None:
    """A call's ``sm_scale`` reaches the forward ``o`` and ``lse`` its inputs carry."""
    torch.manual_seed(0)
    call = manifest_call(
        "GQADenseBwdOp",
        {"T": "bfloat16"},
        B=1,
        S=256,
        H=8,
        H_kv=2,
        D=128,
        is_causal=True,
        sm_scale=0.05,
    )
    workload = GQABwdCall(call)
    op = GQADenseBwdOp(**workload.arguments())
    check(workload, op, *workload.gen_inputs())


@pytest.mark.sm90
@pytest.mark.parametrize(
    "dim",
    [
        pytest.param(16, marks=pytest.mark.smoke),
        pytest.param(80, marks=pytest.mark.full),
        pytest.param(192, marks=pytest.mark.full),
        pytest.param(256, marks=pytest.mark.full),
    ],
)
def test_gqa_bwd_serves_head_dims_off_the_widest_default(dim: int) -> None:
    """Dims the 256-thread, two-stage default cannot lay out or fit step down to a narrower
    default; 100 rows end part way through a block."""
    torch.manual_seed(123)
    workload = GQABwdWorkload(1, 4, 2, 100, dim, True, torch.float16)
    op = GQADenseBwdOp(is_causal=True)
    check(workload, op, *workload.gen_inputs())


@pytest.mark.sm90
@pytest.mark.smoke
def test_gqa_bwd_partials_return_to_zero_between_calls() -> None:
    """Key blocks whose query heads span several tiles add dK/dV partials into accumulators
    the last tile leaves zeroed, so a second call on the same op starts from zero; each call
    adds dQ into one of two accumulators and zeroes the other, so the third call adds into
    the first call's again. Non-causal full-length key blocks take the same partial path as
    causal ones."""
    workload = GQABwdWorkload(1, 8, 2, 256, 128, False, torch.bfloat16)
    op = GQADenseBwdOp(False)
    inputs = workload.gen_inputs()
    for _ in range(3):
        check(workload, op, *inputs)


@pytest.mark.sm90
@pytest.mark.smoke
@pytest.mark.parametrize(
    "heads, heads_kv, causal",
    [pytest.param(8, 2, False, id="grouped-partials"), pytest.param(4, 4, True, id="mha")],
)
def test_gqa_bwd_graph_replays_alternate_dq_accumulators(
    heads: int, heads_kv: int, causal: bool
) -> None:
    """The dQ accumulator a call adds into is chosen on the device, so each replay of a
    captured call adds into the one the previous replay zeroed."""
    workload = GQABwdWorkload(1, heads, heads_kv, 256, 128, causal, torch.bfloat16)
    op = GQADenseBwdOp(causal)
    inputs = workload.gen_inputs()
    check(workload, op, *inputs)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        outputs = op(*inputs)
    for _ in range(3):
        graph.replay()
        check(workload, op, *inputs, runs=lambda *args: outputs)


_FP8_VARLEN_SMOKE = ("uniform-causal", "non-causal")


@pytest.mark.parametrize(
    ("_architecture", "q_lens", "kv_lens", "params", "out_dtype"),
    [
        pytest.param(
            arch,
            *case.values,
            marks=[
                pytest.mark.sm89 if arch == 89 else pytest.mark.sm90,
                pytest.mark.smoke if case.id in _FP8_VARLEN_SMOKE else pytest.mark.full,
            ],
            id=f"{arch}-{case.id}",
        )
        # Smoke cases first: one a dtype on each architecture.
        for smoke in (True, False)
        for arch in (89, 90)
        for case in [
            pytest.param([512] * 2, [512] * 2, {}, torch.bfloat16, id="uniform-causal"),
            pytest.param([256], [1024], {"is_causal": False}, torch.float16, id="non-causal"),
            pytest.param(
                [192, 64],
                [192, 320],
                # The cap has to sit inside the score range to be observable: these rows
                # draw scores of magnitude about 2, and a cap of 30 is the identity on them.
                {"sm_scale": 0.05, "softcap": 1.0},
                torch.float16,
                id="sm-scale-softcap",
            ),
            pytest.param(
                [200] * 2,
                [200] * 2,
                {"is_causal": False, "window_size_left": 48, "window_size_right": 16},
                torch.bfloat16,
                id="window-both",
            ),
            # The window leaves the first key tile the block scans entirely invisible to
            # its last rows, so that tile's scores are all -infinity while the running
            # maximum still is: row 319 sees no key below 255, and the tile ends at 223.
            pytest.param(
                [320],
                [320],
                {"window_size_left": 64},
                torch.bfloat16,
                id="window-skips-first-tile",
            ),
            pytest.param(
                [1, 17, 0, 129], [1, 17, 3000, 129], {}, torch.float16, id="ragged-with-empty"
            ),
            pytest.param([4, 4], [0, 0], {"is_causal": False}, torch.bfloat16, id="empty-kv"),
            pytest.param(
                [128, 1],
                [384, 65],
                {"pos_encoding_mode": "rope", "rotary_dim": 64, "rope_layout": "interleaved"},
                torch.float16,
                id="rope-partial-interleaved",
            ),
            pytest.param(
                [128, 1],
                [384, 65],
                {"pos_encoding_mode": "rope"},
                torch.bfloat16,
                id="rope-full-neox",
            ),
        ]
        if (arch == 90 or case.values[2].get("pos_encoding_mode") != "rope")
        and (case.id in _FP8_VARLEN_SMOKE) == smoke
    ],
)
def test_gqa_varlen_fp8_matches_reference(
    _architecture: int, q_lens: list[int], kv_lens: list[int], params: dict, out_dtype: torch.dtype
) -> None:
    """Every branch the FP8 packed-varlen kernel serves agrees with the float32 reference."""
    heads, heads_kv, dim = 16, 4, 128
    workload = GQAVarlenScaledWorkload(
        len(q_lens),
        q_lens,
        kv_lens,
        heads,
        heads_kv,
        dim,
        params.get("is_causal", True),
        params.get("window_size_left", -1),
        params.get("window_size_right", -1),
        torch.float8_e4m3fn,
        sm_scale=params.get("sm_scale"),
        softcap=params.get("softcap"),
        out_dtype=out_dtype,
        rotary_dim=(
            params.get("rotary_dim", dim) if params.get("pos_encoding_mode") == "rope" else None
        ),
        rope_layout=params.get("rope_layout", "neox"),
    )
    inputs = workload.gen_inputs()
    op = GQAVarlenFwdOp(out_dtype=out_dtype, **{"is_causal": True, **params})
    check(workload, op, *inputs)


@pytest.mark.sm90
@pytest.mark.parametrize(
    ("seqlens", "heads", "heads_kv"),
    [
        pytest.param([512] * 2, 16, 4, marks=pytest.mark.smoke, id="uniform-causal"),
        # Long enough that the two streams' launches run at the same time.
        pytest.param([2048] * 8, 32, 8, marks=pytest.mark.full, id="overlapping"),
    ],
)
def test_gqa_varlen_fp8_calls_overlapping_on_two_streams_each_claim_every_item(
    seqlens: list[int], heads: int, heads_kv: int
) -> None:
    """A warm op launched on two streams at once claims each stream's items from that
    stream's counter, so neither call takes the other's."""
    workload = GQAVarlenScaledWorkload(
        len(seqlens),
        seqlens,
        seqlens,
        heads,
        heads_kv,
        128,
        True,
        -1,
        -1,
        torch.float8_e4m3fn,
        out_dtype=torch.bfloat16,
    )
    inputs = workload.gen_inputs()
    op = GQAVarlenFwdOp(is_causal=True, out_dtype=torch.bfloat16)
    check(workload, op, *inputs)
    check_overlapping_streams(op, inputs, rounds=2)


@pytest.mark.parametrize(
    "tune",
    [pytest.param(False, marks=pytest.mark.smoke), pytest.param(True, marks=pytest.mark.full)],
)
def test_gqa_dense_decode_under_tuning(tune: bool) -> None:
    workload = GQADensePrefillWorkload(2, 1, 4096, 32, 4, 128, torch.float16)
    op = GQADenseFwdOp(is_causal=True)
    if tune:
        op.request_tune()
    check(workload, op, *workload.gen_inputs())


@pytest.mark.parametrize(
    "case",
    [
        pytest.param(
            ((2, 129, 257, 8, 2, 64), torch.float16, {}),
            id="prefill-fp16",
            marks=[pytest.mark.smoke, pytest.mark.sm90],
        ),
        pytest.param(
            ((2, 129, 257, 8, 2, 64), torch.float16, {}),
            id="prefill-fp16-sm89",
            marks=[pytest.mark.smoke, pytest.mark.sm89],
        ),
        # A partial head group, and a split with a tail.
        pytest.param(
            ((2, 1, 17, 8, 2, 64), torch.float16, {}),
            id="decode-unsplit-sm89",
            marks=[pytest.mark.smoke, pytest.mark.sm89],
        ),
        pytest.param(
            ((2, 1, 257, 6, 2, 64), torch.bfloat16, {}),
            id="decode-split-tail-sm89",
            marks=[pytest.mark.smoke, pytest.mark.sm89],
        ),
        pytest.param(
            (
                (1, 257, 257, 8, 2, 128),
                torch.bfloat16,
                {
                    "is_causal": False,
                    "window_size_left": 32,
                    "window_size_right": 16,
                    "rotary_dim": 64,
                    "softcap": 2.0,
                },
            ),
            id="window-rope",
            marks=[pytest.mark.full, pytest.mark.sm90],
        ),
        pytest.param(
            ((2, 1, 17, 8, 2, 64), torch.float16, {}),
            id="decode-unsplit",
            marks=[pytest.mark.full, pytest.mark.sm90],
        ),
        pytest.param(
            ((1, 1, 16385, 64, 1, 128), torch.float16, {}),
            id="decode-batch1",
            marks=[pytest.mark.full, pytest.mark.sm90],
        ),
        pytest.param(
            ((1, 129, 225, 16, 2, 128), torch.float8_e4m3fn, {}),
            id="fp8-prefill",
            marks=[pytest.mark.full, pytest.mark.sm90],
        ),
        pytest.param(
            ((1, 1, 2049, 8, 2, 128), torch.float8_e4m3fn, {}),
            id="fp8-decode",
            marks=[pytest.mark.full, pytest.mark.sm90],
        ),
        pytest.param(
            ((1, 129, 257, 8, 2, 128), torch.bfloat16, {"is_causal": False, "softcap": 2.0}),
            id="prefill-bf16-softcap",
            marks=[pytest.mark.full, pytest.mark.sm90],
        ),
        pytest.param(
            ((2, 1, 257, 6, 2, 64), torch.bfloat16, {}),
            id="decode-split-tail",
            marks=[pytest.mark.full, pytest.mark.sm90],
        ),
        pytest.param(
            ((1, 1, 1025, 8, 2, 128), torch.float16, {"rotary_dim": 64}),
            id="decode-rope-split",
            marks=[pytest.mark.full, pytest.mark.sm90],
        ),
        pytest.param(
            ((1, 129, 225, 8, 2, 128), torch.float8_e4m3fn, {"softcap": 2.0, "rotary_dim": 64}),
            id="fp8-softcap-rope",
            marks=[pytest.mark.full, pytest.mark.sm90],
        ),
        pytest.param(
            ((1, 129, 3136, 8, 1, 128), torch.float8_e4m3fn, {}),
            id="fp8-causal-long",
            marks=[pytest.mark.full, pytest.mark.sm90],
        ),
        pytest.param(
            ((1, 6945, 6945, 4, 1, 128), torch.float8_e4m3fn, {"is_causal": False}),
            id="fp8-noncausal-long",
            marks=[pytest.mark.full, pytest.mark.sm90],
        ),
        pytest.param(
            (
                (1, 257, 257, 8, 2, 128),
                torch.bfloat16,
                {
                    "is_causal": False,
                    "window_size_left": 32,
                    "window_size_right": 16,
                    "rotary_dim": 64,
                    "softcap": 2.0,
                },
            ),
            id="window-rope-sm89",
            marks=[pytest.mark.full, pytest.mark.sm89],
        ),
        pytest.param(
            ((1, 129, 257, 8, 2, 128), torch.bfloat16, {"is_causal": False, "softcap": 2.0}),
            id="prefill-bf16-softcap-sm89",
            marks=[pytest.mark.full, pytest.mark.sm89],
        ),
        # The D256 split with no assigned keys.
        pytest.param(
            ((1, 1, 17, 64, 1, 256), torch.float16, {}),
            id="decode-empty-split-sm89",
            marks=[pytest.mark.full, pytest.mark.sm89],
        ),
    ],
)
def test_gqa_dense_sinks(case):
    """Sinks of -inf, +inf and a large finite logit, then a sink as heavy as all the keys
    together, enter each head's softmax denominator once."""
    shape, dtype, options = case
    workload = GQADensePrefillWorkload(
        *shape,
        dtype,
        out_dtype=torch.bfloat16 if dtype == torch.float8_e4m3fn else None,
        sm_scale=0.125,
        has_sinks=True,
        **options,
    )
    op_options = dict(options)
    if "rotary_dim" in options:
        op_options["pos_encoding_mode"] = "rope"
    op = GQADenseFwdOp(
        **{"is_causal": True, **op_options},
        sm_scale=workload.sm_scale,
        out_dtype=workload.out_dtype if dtype == torch.float8_e4m3fn else None,
    )
    inputs = workload.gen_inputs()
    # Large finite sinks must suppress output without overflow; -inf disables
    # only that head's sink. Other heads keep distinct, finite logits.
    inputs[-1][0] = -float("inf")
    inputs[-1][1] = float("inf")
    inputs[-1][-1] = 3e38
    check(workload, op, *inputs)

    # Give the sink the same mass as all keys together: counting it twice
    # changes the result from 1/2 to 1/3, including with an empty split.
    inputs[0].zero_()
    inputs[1].zero_()
    inputs[2].fill_(1)
    inputs[-1].fill_(math.log(shape[2]))
    check(workload, op, *inputs)


@pytest.mark.parametrize(
    "case",
    [
        pytest.param(
            ((2, 17, 33, 8, 2, 64), torch.float16, True),
            id="prefill-fp16",
            marks=[pytest.mark.smoke, pytest.mark.sm90],
        ),
        pytest.param(
            ((2, 17, 33, 8, 2, 64), torch.float16, True),
            id="prefill-fp16-sm89",
            marks=[pytest.mark.smoke, pytest.mark.sm89],
        ),
        pytest.param(
            ((2, 1, 17, 8, 2, 64), torch.float16, True),
            id="decode-unsplit-sm89",
            marks=[pytest.mark.full, pytest.mark.sm89],
        ),
        pytest.param(
            ((2, 1, 257, 6, 2, 64), torch.bfloat16, True),
            id="decode-split-sm89",
            marks=[pytest.mark.full, pytest.mark.sm89],
        ),
        pytest.param(
            ((1, 6945, 6945, 4, 1, 128), torch.float8_e4m3fn, False),
            id="fp8-noncausal-long",
            marks=[pytest.mark.full, pytest.mark.sm90],
        ),
    ],
)
def test_gqa_dense_sink_reuse(case):
    """One op accepts absent, strided and changed sinks in successive calls."""
    shape, dtype, is_causal = case
    out_dtype = torch.bfloat16 if dtype == torch.float8_e4m3fn else None
    workload = GQADensePrefillWorkload(
        *shape, dtype, out_dtype=out_dtype, is_causal=is_causal, has_sinks=True
    )
    op = GQADenseFwdOp(is_causal=is_causal, out_dtype=out_dtype)
    inputs = workload.gen_inputs()
    sinks = inputs[-1].repeat_interleave(2)[::2]
    for current_sinks in (None, sinks, sinks + 1, None):
        check(workload, op, *inputs[:-1], current_sinks)


@pytest.mark.parametrize(
    "case",
    [
        pytest.param(
            ((2, 1, 17, 8, 2, 64), torch.float16, True),
            id="decode-unsplit-equal",
            marks=[pytest.mark.smoke, pytest.mark.sm90],
        ),
        pytest.param(
            ((2, 1, 257, 6, 2, 64), torch.bfloat16, False),
            id="decode-split-tail",
            marks=[pytest.mark.full, pytest.mark.sm90],
        ),
        pytest.param(
            ((1, 1, 16385, 64, 1, 128), torch.float16, False),
            id="decode-batch1",
            marks=[pytest.mark.full, pytest.mark.sm90],
        ),
        pytest.param(
            ((1, 1, 2049, 8, 2, 128), torch.float8_e4m3fn, False),
            id="fp8-decode",
            marks=[pytest.mark.full, pytest.mark.sm90],
        ),
        pytest.param(
            ((2, 1, 17, 8, 2, 64), torch.float16, True),
            id="decode-unsplit-equal-sm89",
            marks=[pytest.mark.full, pytest.mark.sm89],
        ),
        pytest.param(
            ((2, 1, 257, 6, 2, 64), torch.bfloat16, False),
            id="decode-split-tail-sm89",
            marks=[pytest.mark.full, pytest.mark.sm89],
        ),
    ],
)
def test_gqa_dense_sink_large_logits(case):
    """Sink mass survives when absolute logits dwarf the log denominator."""
    shape, dtype, all_equal = case
    out_dtype = torch.bfloat16 if dtype == torch.float8_e4m3fn else None
    workload = GQADensePrefillWorkload(
        *shape, dtype, out_dtype=out_dtype, sm_scale=0.125, has_sinks=True
    )
    op = GQADenseFwdOp(is_causal=True, sm_scale=workload.sm_scale, out_dtype=out_dtype)
    inputs = workload.gen_inputs()
    if all_equal:
        # Equal ordinary and sink logits give 17 / 18 even when log(17)
        # is below one ULP of the FP32 maximum.
        inputs[0].fill_(4096)
        inputs[1].fill_(4096)
        inputs[2].fill_(1)
        inputs[-1].fill_(2**27)
    else:
        # One dominant token and an equal sink must each receive half the
        # weight, including when the absolute LSE cannot represent log2(2).
        is_fp8 = dtype == torch.float8_e4m3fn
        inputs[0].fill_(1 if is_fp8 else 4096)
        inputs[1].zero_()
        inputs[1][:, -1].fill_(1 if is_fp8 else 4096)
        inputs[2].fill_(1)
        if is_fp8:
            for scale, value in zip(inputs[3:6], (4096, 2048, 1), strict=True):
                scale.fill_(value)
        inputs[-1].fill_(2**27 if is_fp8 else shape[-1] * workload.sm_scale * 4096**2)
    check(workload, op, *inputs[:-1], None)
    check(workload, op, *inputs)


@pytest.mark.sm90
@pytest.mark.smoke
@pytest.mark.parametrize(
    "shape, is_causal, sm_scale",
    [
        pytest.param((2, 8, 2, 256, 128), True, None, id="d128-causal"),
        pytest.param((2, 8, 2, 256, 128), False, 0.1, id="d128-scaled"),
        pytest.param((4, 32, 8, 320, 64), True, 0.1, id="d64-causal-scaled"),
    ],
)
def test_gqa_dense_with_lse_fwd_feeds_the_bwd(
    shape: tuple, is_causal: bool, sm_scale: float | None
) -> None:
    """GQADenseWithLSEFwdOp's ``o`` and natural-log ``lse`` go into GQADenseBwdOp as they
    are, and the gradients are those of the same attention."""
    torch.manual_seed(0)
    dtype = torch.bfloat16
    workload = GQABwdWorkload(*shape, is_causal, dtype, sm_scale)
    do, *qkv, _, _ = workload.gen_inputs()
    q, k, v = (t.detach() for t in qkv)
    op = GQADenseWithLSEFwdOp(is_causal=is_causal, sm_scale=sm_scale)
    o, lse = op(q, k, v)
    _, heads, heads_kv, *_ = shape
    options = dict(heads=heads, heads_kv=heads_kv, is_causal=is_causal, sm_scale=sm_scale)
    expected_lse = dense_gqa_logits(q, k, **options).logsumexp(-1)
    # Row sums of 16-bit probabilities miss this bound; FP32 sums meet it.
    torch.testing.assert_close(lse, expected_lse, atol=1e-4, rtol=0)
    compare_outputs(o, dense_gqa_ref(q, k, v, **options), dense_gqa_verification(dtype))

    grads = GQADenseBwdOp(is_causal=is_causal, sm_scale=sm_scale)(do, q, k, v, o, lse)
    compare_outputs(grads, workload.ref_program(do, q, k, v, o, lse), workload.verification(do))


@pytest.mark.sm90
@pytest.mark.smoke
def test_gqa_bwd_gives_a_row_with_lse_minus_inf_zero_gradients() -> None:
    """``lse`` ``-inf`` marks a row that saw no key, as the forward writes it: the row gets a
    zero ``dq`` and adds nothing to ``dk`` and ``dv``."""
    torch.manual_seed(0)
    workload = GQABwdWorkload(1, 4, 2, 256, 64, True, torch.bfloat16)
    do, q, k, v, o, lse = (t.detach() for t in workload.gen_inputs())
    lse = lse.clone()
    lse[:, :, 7] = float("-inf")
    dq, dk, dv = GQADenseBwdOp(is_causal=True)(do, q, k, v, o, lse)
    assert (dq[:, 7] == 0).all()
    expected = workload.ref_program(do, q, k, v, o, lse)
    compare_outputs((dq, dk, dv), expected, workload.verification(do))


@pytest.mark.sm90
@pytest.mark.smoke
def test_gqa_dense_int32_max_right_window_is_no_window() -> None:
    """A right window of INT32_MAX keys hides none; added to a query position it overflows
    int32, so the output must equal the unwindowed one."""
    workload = GQADensePrefillWorkload(1, 270, 270, 8, 2, 128, torch.float16, is_causal=False)
    op = GQADenseFwdOp(window_size_right=2**31 - 1)
    check(workload, op, *workload.gen_inputs())


@pytest.mark.parametrize(
    "_architecture",
    [pytest.param(89, marks=pytest.mark.sm89), pytest.param(90, marks=pytest.mark.sm90)],
)
@pytest.mark.parametrize(
    "is_causal,use_rope",
    [
        pytest.param(True, False, marks=pytest.mark.smoke, id="causal"),
        pytest.param(True, True, marks=pytest.mark.full, id="causal-rope"),
        pytest.param(False, False, marks=pytest.mark.full, id="noncausal"),
    ],
)
def test_gqa_dense_sliding_window_matches_reference(
    _architecture: int, is_causal: bool, use_rope: bool
) -> None:
    batch, seq_len, heads, heads_kv, dim = 1, 270, 8, 2, 128
    window_size_left = 64
    window_size_right = 0 if is_causal else 32
    sm_scale = 0.125
    softcap = 2.0
    rotary_dim = 64
    workload = GQADensePrefillWorkload(
        batch,
        seq_len,
        seq_len,
        heads,
        heads_kv,
        dim,
        torch.float16,
        is_causal=is_causal,
        sm_scale=sm_scale,
        softcap=softcap,
        rotary_dim=rotary_dim if use_rope else None,
        window_size_left=window_size_left,
        window_size_right=window_size_right,
    )
    op = GQADenseFwdOp(
        is_causal=is_causal,
        window_size_left=window_size_left,
        window_size_right=window_size_right,
        sm_scale=sm_scale,
        softcap=softcap,
        pos_encoding_mode="rope" if use_rope else "none",
        rotary_dim=rotary_dim if use_rope else None,
    )
    check(workload, op, *workload.gen_inputs())


@pytest.mark.smoke
def test_gqa_dense_bwd_int32_max_right_window_is_no_window() -> None:
    """The forward serves a right window of INT32_MAX keys as no window, so the backward
    serves the same window and returns the unwindowed gradients."""
    workload = GQABwdWorkload(1, 4, 2, 128, 64, False, torch.bfloat16)
    check(workload, GQADenseBwdOp(window_size_right=2**31 - 1), *workload.gen_inputs())


@pytest.mark.parametrize(
    "_architecture",
    [pytest.param(89, marks=pytest.mark.sm89), pytest.param(90, marks=pytest.mark.sm90)],
)
@pytest.mark.parametrize(
    "is_causal, rope_layout, rotary_dim, dtype",
    [
        pytest.param(True, None, None, torch.float16, marks=pytest.mark.smoke),
        pytest.param(True, "neox", None, torch.bfloat16, marks=pytest.mark.smoke),
        pytest.param(True, "neox", 64, torch.float16, marks=pytest.mark.full),
        pytest.param(True, "interleaved", 64, torch.float16, marks=pytest.mark.full),
        pytest.param(False, None, None, torch.float16, marks=pytest.mark.full),
    ],
)
def test_gqa_dense_prefill_matches_reference(
    _architecture: int,
    is_causal: bool,
    rope_layout: str | None,
    rotary_dim: int | None,
    dtype: torch.dtype,
) -> None:
    dim = 128
    workload = GQADensePrefillWorkload(
        1,
        160,
        270,
        8,
        2,
        dim,
        dtype,
        is_causal=is_causal,
        rotary_dim=None if rope_layout is None else rotary_dim or dim,
        rope_layout=rope_layout or "neox",
    )
    if rope_layout is None:
        op = GQADenseFwdOp(is_causal=is_causal)
    else:
        op = GQADenseFwdOp(
            is_causal=is_causal,
            pos_encoding_mode="rope",
            rotary_dim=rotary_dim,
            rope_layout=rope_layout,
        )
    check(workload, op, *workload.gen_inputs())


@pytest.mark.parametrize(
    (
        "_architecture",
        "seq_len_q",
        "seq_len_kv",
        "sm_scale",
        "softcap",
        "rope_layout",
        "rotary_dim",
        "out_dtype",
    ),
    [
        pytest.param(
            arch,
            *case,
            marks=[
                pytest.mark.sm89 if arch == 89 else pytest.mark.sm90,
                pytest.mark.smoke if index < 3 else pytest.mark.full,
            ],
        )
        for index, case in enumerate(
            [
                (1, 2049, 0.125, 50.0, None, None, torch.bfloat16),
                (255, 1793, 0.0625, 50.0, "interleaved", 128, torch.bfloat16),
                (256, 1792, 0.125, 0.0, None, None, torch.float16),
                (255, 1793, 0.0625, 50.0, None, None, torch.float16),
                (256, 1792, 0.125, 0.0, "neox", 64, torch.float16),
            ]
        )
        for arch in (89, 90)
        if arch == 90 or case[0] != 1
    ],
)
def test_gqa_dense_fp8_causal_rectangular_matches_reference(
    _architecture: int,
    seq_len_q: int,
    seq_len_kv: int,
    sm_scale: float,
    softcap: float,
    rope_layout: str | None,
    rotary_dim: int | None,
    out_dtype: torch.dtype,
) -> None:
    """Two batches with their own per-KV-head scales: each row reads its batch's scales."""
    workload = GQADensePrefillWorkload(
        2,
        seq_len_q,
        seq_len_kv,
        8,
        2,
        128,
        torch.float8_e4m3fn,
        out_dtype=out_dtype,
        sm_scale=sm_scale,
        softcap=softcap,
        rotary_dim=rotary_dim,
        rope_layout="neox" if rope_layout is None else rope_layout,
    )
    op = GQADenseFwdOp(
        is_causal=True,
        out_dtype=out_dtype,
        sm_scale=sm_scale,
        softcap=softcap,
        pos_encoding_mode="rope" if rope_layout is not None else "none",
        rotary_dim=rotary_dim,
        rope_layout="neox" if rope_layout is None else rope_layout,
    )
    check(workload, op, *workload.gen_inputs())


@pytest.mark.sm89
@pytest.mark.smoke
def test_gqa_dense_fp8_prefill_under_tuning() -> None:
    """FP8 RoPE tuning supplies 16-bit Q/K and the packed program's unused sink."""
    workload = GQADensePrefillWorkload(
        2, 17, 129, 8, 2, 128, torch.float8_e4m3fn, out_dtype=torch.float16, rotary_dim=64
    )
    op = GQADenseFwdOp(
        is_causal=True,
        out_dtype=torch.float16,
        pos_encoding_mode="rope",
        rotary_dim=64,
    )
    op.request_tune()
    check(workload, op, *workload.gen_inputs())

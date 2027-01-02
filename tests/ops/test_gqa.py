import itertools
import math
from types import SimpleNamespace

import pytest
import torch

from tests.compile_contract import assert_op_owns_graph_nodes
from tests.workload_test_base import FixtureBase, check, check_overlapping_streams
from tileops._kernels.constants import BLOCK_SHARED_BYTES_OPT_IN
from tileops._kernels.kernel_base import Kernel
from tileops.attention import GQADenseBwdOp, GQADenseFwdOp, GQADenseWithLSEFwdOp, GQAVarlenFwdOp
from tileops.backend import BUILTIN, OpNotAvailableError
from tileops.contracts.attention import AttentionCall
from tileops.validation.workloads.attention.gqa.bwd import GQABwdCall, GQABwdWorkload
from tileops.validation.workloads.attention.gqa.dense import (
    GQADensePrefillWorkload,
    GQADenseWithLSECall,
    dense_gqa_logits,
    dense_gqa_ref,
    dense_gqa_verification,
)
from tileops.validation.workloads.attention.gqa.varlen import GQAVarlenScaledWorkload
from tileops.validation.workloads.device import run_device
from tileops.validation.workloads.numerics import compare_outputs
from tileops.validation.workloads.workload_base import manifest_call
from tileops_nvidia_h200.attention.gqa.decode import (
    GQADecodeKernel,
    GQADecodeNarrowGroupKernel,
    GQADecodeSplitKernel,
)
from tileops_nvidia_h200.attention.gqa.decode_bs1 import GQADecodeBs1Kernel
from tileops_nvidia_h200.attention.gqa.decode_fp8 import GQADenseFP8DecodeKernel
from tileops_nvidia_h200.attention.gqa.decode_ws import GQADecodeWSKernel
from tileops_nvidia_h200.attention.gqa.dense_persistent import GQADensePersistentWSKernel
from tileops_nvidia_h200.attention.gqa.dense_sliding_window import GQADenseSlidingWindowBandKernel
from tileops_nvidia_h200.attention.gqa.varlen_fp8 import (
    GQAVarlenFP8FwdKernel,
    GQAVarlenFP8WSFwdKernel,
)


@pytest.mark.in_tree_kernels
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
        op = GQADenseFwdOp(is_causal=is_causal, target=BUILTIN)
    else:
        op = GQADenseFwdOp(
            is_causal=is_causal,
            pos_encoding_mode="rope",
            rotary_dim=rotary_dim,
            rope_layout=rope_layout,
            target=BUILTIN,
        )
    check(workload, op, *workload.gen_inputs())


@pytest.mark.in_tree_kernels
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
        target=BUILTIN,
    )
    check(workload, op, *workload.gen_inputs())


@pytest.mark.in_tree_kernels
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
        target=BUILTIN,
    )
    op.request_tune()
    check(workload, op, *workload.gen_inputs())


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


def _fill_small_tail(q, k, v, scales, tail: slice) -> None:
    """Give one request, its key rows first in *k* and *v*, a peak key in row 0 and *tail* keys
    of relative weight exp(-7.07) < 2**-10, which only the tail's values make visible."""
    q.fill_(1.0)
    k.fill_(-1.0)
    k[0] = 1.0
    k[tail] = 0.375
    v.zero_()
    v[tail] = 2.0
    for scale in scales:
        scale.fill_(1.0)


@pytest.mark.in_tree_kernels
@pytest.mark.sm90
@pytest.mark.smoke
def test_gqa_dense_fp8_decode_preserves_small_tail_probabilities() -> None:
    """Small probabilities on KV tiles after the peak's do not flush to zero in float8_e4m3fn."""
    # 32 KV heads cap ctx_splits at 4 over 4096 keys (16 tiles of 256), giving split 0 four
    # tiles: tile 0 holds the peak key and tiles 1..3 the 768 tail keys.
    workload = GQADensePrefillWorkload(
        1,
        1,
        4096,
        128,
        32,
        128,
        torch.float8_e4m3fn,
        out_dtype=torch.bfloat16,
        is_causal=False,
    )
    q, k, v, *scales = workload.gen_inputs()[:6]
    _fill_small_tail(q, k[0], v[0], scales, slice(256, 1024))

    op = GQADenseFwdOp(is_causal=False, out_dtype=torch.bfloat16, target=BUILTIN)
    check(workload, op, q, k, v, *scales)
    assert [type(kernel) for kernel in op.iter_kernels()] == [GQADenseFP8DecodeKernel]


@pytest.mark.in_tree_kernels
@pytest.mark.sm90
@pytest.mark.parametrize(
    "heads, heads_kv, dim",
    [
        pytest.param(4, 4, 128, marks=pytest.mark.smoke, id="mha"),
        pytest.param(6, 2, 64, marks=pytest.mark.full, id="group3-d64"),
    ],
)
def test_gqa_dense_fp8_decode_serves_narrow_head_groups(
    heads: int, heads_kv: int, dim: int
) -> None:
    """Batch-1 FP8 decode serves one query head per KV head and non-power-of-two groups."""
    torch.manual_seed(0)
    workload = GQADensePrefillWorkload(
        1,
        1,
        2049,
        heads,
        heads_kv,
        dim,
        torch.float8_e4m3fn,
        out_dtype=torch.bfloat16,
    )
    op = GQADenseFwdOp(is_causal=True, out_dtype=torch.bfloat16, target=BUILTIN)
    inputs = workload.gen_inputs()
    check(workload, op, *inputs)
    assert [type(kernel) for kernel in op.iter_kernels()] == [GQADenseFP8DecodeKernel]


@pytest.mark.in_tree_kernels
@pytest.mark.sm90
@pytest.mark.parametrize(
    "batch, seq_len_q, seq_len_kv, heads, dim, is_causal, options",
    [
        pytest.param(
            1,
            1000,
            1500,
            32,
            64,
            True,
            {"sinks": True},
            marks=pytest.mark.smoke,
            id="d64-causal-sinks-lead",
        ),
        pytest.param(
            2, 650, 650, 32, 64, False, {}, marks=pytest.mark.full, id="d64-noncausal-tail"
        ),
        pytest.param(
            1,
            777,
            3001,
            32,
            128,
            True,
            {"softcap": 2.0},
            marks=pytest.mark.full,
            id="d128-causal-softcap",
        ),
        pytest.param(
            2,
            800,
            800,
            32,
            64,
            True,
            {"rotary_dim": 64},
            marks=pytest.mark.full,
            id="d64-causal-rope",
        ),
        # Sinks on the two-consumer D128 program, softcap on the three-consumer D64 program.
        pytest.param(
            1,
            300,
            900,
            32,
            128,
            True,
            {"sinks": True},
            marks=pytest.mark.full,
            id="d128-causal-sinks",
        ),
        pytest.param(
            2,
            500,
            700,
            32,
            64,
            True,
            {"softcap": 2.0},
            marks=pytest.mark.full,
            id="d64-causal-softcap",
        ),
        # Its query slots and key/value stages exceed shared memory: the WS kernel serves it.
        pytest.param(
            1,
            300,
            600,
            16,
            144,
            True,
            {"persistent": False},
            marks=pytest.mark.full,
            id="d144-causal-ws",
        ),
        # Keys and values of 32 MiB, over half of an H200's L2: a head's query blocks run on
        # neighbouring tiles, 18 blocks being one full group of 16 and two past it.
        pytest.param(
            1,
            2304,
            8192,
            32,
            128,
            True,
            {"grouped": True},
            marks=pytest.mark.full,
            id="d128-causal-grouped",
        ),
        # 32 tiles of eight key steps, the last partly past the keys: each splits in parts.
        pytest.param(
            1,
            128,
            1000,
            32,
            128,
            False,
            {"split": True},
            marks=pytest.mark.full,
            id="d128-noncausal-split",
        ),
    ],
)
def test_gqa_dense_persistent_prefill_matches_reference(
    monkeypatch: pytest.MonkeyPatch,
    batch: int,
    seq_len_q: int,
    seq_len_kv: int,
    heads: int,
    dim: int,
    is_causal: bool,
    options: dict,
) -> None:
    heads_kv = heads // 4
    served = []
    forward = GQADensePersistentWSKernel.forward

    def counted_forward(self, *args, **kwargs):
        served.append(type(self))
        return forward(self, *args, **kwargs)

    monkeypatch.setattr(GQADensePersistentWSKernel, "forward", counted_forward)
    softcap = options.get("softcap")
    rotary_dim = options.get("rotary_dim")
    op = GQADenseFwdOp(
        is_causal=is_causal,
        softcap=softcap,
        pos_encoding_mode="rope" if rotary_dim else "none",
        rotary_dim=rotary_dim,
        target=BUILTIN,
    )

    def check_at(seq_len_q: int, persistent: bool) -> None:
        served.clear()
        workload = GQADensePrefillWorkload(
            batch,
            seq_len_q,
            seq_len_kv,
            heads,
            heads_kv,
            dim,
            torch.bfloat16,
            is_causal=is_causal,
            softcap=softcap,
            rotary_dim=rotary_dim,
        )
        inputs = workload.gen_inputs()
        if options.get("sinks"):
            inputs = (*inputs[:-1], torch.randn(heads, device=run_device()))
        check(workload, op, *inputs)
        assert bool(served) == persistent

    # One wave of query tiles and several: the persistent kernel serves both where it fits.
    persistent = options.get("persistent", True)
    check_at(128, persistent=persistent)
    check_at(seq_len_q, persistent=persistent)
    if dim == 64:
        # 192-row tiles leave the busiest SM as many key steps in the one wave, fewer in several.
        # The 128 query rows are the 128-row program's cell without a log-sum-exp;
        # test_gqa_dense_with_lse_fwd_matches_reference[d64-rect-softcap-float16] has the one with.
        assert [kernel.block_m for kernel in op.iter_kernels()] == [128, 192]
    if options.get("grouped"):
        assert {kernel.rank_group for kernel in op.iter_kernels()} == {16}
    if options.get("split"):
        assert all(kernel.num_splits > 1 for kernel in op.iter_kernels())


@pytest.mark.in_tree_kernels
@pytest.mark.sm90
@pytest.mark.smoke
@pytest.mark.parametrize("batch", [1, 2])
def test_gqa_dense_reuses_one_kernel_across_sequence_lengths(batch: int) -> None:
    heads, heads_kv, dim = 8, 2, 128
    op = GQADenseFwdOp(is_causal=True, target=BUILTIN)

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
    "batch, head_shape, dim, dtype, seq_lens_kv, rope_layout, rotary_dim, kernel_type",
    [
        # 32-key parts below 2048 keys, 128-key parts from it.
        pytest.param(
            1,
            (24, 3),
            128,
            torch.float16,
            (1024, 4096),
            None,
            None,
            GQADecodeNarrowGroupKernel,
            marks=pytest.mark.smoke,
            id="narrow-group-fp16",
        ),
        # Every 64-key tile of both KV heads has its own CTA.
        pytest.param(
            1,
            (8, 2),
            128,
            torch.float16,
            (257, 1057),
            None,
            None,
            GQADecodeSplitKernel,
            marks=pytest.mark.smoke,
            id="split-every-key-tile",
        ),
        pytest.param(
            1,
            (64, 1),
            128,
            torch.bfloat16,
            (16385, 16449),
            None,
            None,
            GQADecodeBs1Kernel,
            marks=pytest.mark.smoke,
            id="batch1-one-kv-head",
        ),
        # The 32 parts of three KV heads fill between half and all of an SM90 part's 96 to
        # 132 SMs.
        pytest.param(
            1,
            (24, 3),
            128,
            torch.float16,
            (4097, 4161),
            None,
            None,
            GQADecodeSplitKernel,
            marks=pytest.mark.full,
            id="split-one-wave",
        ),
        pytest.param(
            32,
            (32, 8),
            128,
            torch.float16,
            (4096, 4097),
            None,
            None,
            GQADecodeWSKernel,
            marks=pytest.mark.full,
            id="batched-fp16-unsplit-tail",
        ),
        pytest.param(
            16,
            (64, 8),
            128,
            torch.bfloat16,
            (4096, 4161),
            None,
            None,
            GQADecodeWSKernel,
            marks=pytest.mark.full,
            id="batched-bf16-split-tail",
        ),
        # The last key tile holds 15 rows.
        pytest.param(
            1,
            (8, 2),
            128,
            torch.float16,
            (271, 1025),
            "neox",
            64,
            GQADecodeBs1Kernel,
            marks=pytest.mark.full,
            id="bs1-fp16-neox-partial",
        ),
        # Table rows of 12 bytes, too narrow for TMA.
        pytest.param(
            1,
            (8, 2),
            128,
            torch.float16,
            (271, 1025),
            "neox",
            12,
            GQADecodeBs1Kernel,
            marks=pytest.mark.full,
            id="bs1-fp16-neox-narrow-rope-table",
        ),
        pytest.param(
            1,
            (8, 2),
            128,
            torch.float16,
            (1057,),
            "neox",
            128,
            GQADecodeBs1Kernel,
            marks=pytest.mark.full,
            id="bs1-fp16-neox-full-ctx-tail",
        ),
        pytest.param(
            2,
            (8, 2),
            128,
            torch.bfloat16,
            (257,),
            "interleaved",
            128,
            GQADecodeSplitKernel,
            marks=pytest.mark.full,
            id="split-bf16-interleaved-full",
        ),
        pytest.param(
            2,
            (8, 2),
            64,
            torch.bfloat16,
            (257,),
            "neox",
            64,
            GQADecodeKernel,
            marks=pytest.mark.full,
            id="general-d64-rope",
        ),
    ],
)
def test_gqa_dense_decode_dispatch_and_dynamic_sequence_lengths(
    batch: int,
    head_shape: tuple[int, int],
    dim: int,
    dtype: torch.dtype,
    seq_lens_kv: tuple[int, ...],
    rope_layout: str | None,
    rotary_dim: int | None,
    kernel_type: type[Kernel],
) -> None:
    heads, heads_kv = head_shape
    op = GQADenseFwdOp(
        is_causal=True,
        pos_encoding_mode="rope" if rope_layout is not None else "none",
        rotary_dim=rotary_dim,
        rope_layout="neox" if rope_layout is None else rope_layout,
        target=BUILTIN,
    )

    for seq_len_kv in seq_lens_kv:
        workload = GQADensePrefillWorkload(
            batch,
            1,
            seq_len_kv,
            heads,
            heads_kv,
            dim,
            dtype,
            rotary_dim=rotary_dim,
            rope_layout=rope_layout or "neox",
        )
        inputs = workload.gen_inputs()
        check(workload, op, *inputs)
        call = op._dense_call(inputs)
        assert type(op.kernel_for("gqa_dense", lambda call=call: call)) is kernel_type


@pytest.mark.in_tree_kernels
@pytest.mark.sm90
@pytest.mark.parametrize(
    "dim, softcap",
    [
        pytest.param(64, None, marks=pytest.mark.smoke, id="d64"),
        pytest.param(128, 5.0, marks=pytest.mark.full, id="softcap"),
    ],
)
def test_gqa_dense_batch1_decode_serves_d64_and_softcap(dim: int, softcap: float | None) -> None:
    """Batch-1 decode serves D64 and a softcap without RoPE."""
    workload = GQADensePrefillWorkload(1, 1, 16385, 64, 1, dim, torch.float16, softcap=softcap)
    op = GQADenseFwdOp(is_causal=True, softcap=softcap, target=BUILTIN)
    inputs = workload.gen_inputs()
    check(workload, op, *inputs)
    call = op._dense_call(inputs)
    assert type(op.kernel_for("gqa_dense", lambda: call)) is GQADecodeBs1Kernel


def _group_case(heads, heads_kv, dim, dtype, tier, id):
    arch = pytest.mark.sm90 if dim == 64 else pytest.mark.sm89
    return pytest.param(heads, heads_kv, dim, dtype, marks=[tier, arch], id=id)


@pytest.mark.in_tree_kernels
@pytest.mark.parametrize(
    "heads, heads_kv, dim, dtype",
    [
        _group_case(72, 1, 64, torch.bfloat16, pytest.mark.smoke, "group-over-a-block-64-dtype0"),
        _group_case(72, 1, 256, torch.float16, pytest.mark.smoke, "group-over-a-block-256-dtype1"),
        _group_case(72, 1, 256, torch.bfloat16, pytest.mark.smoke, "group-over-a-block-256-dtype2"),
        _group_case(
            71, 1, 64, torch.bfloat16, pytest.mark.full, "group-over-a-block-odd-64-dtype0"
        ),
        _group_case(
            71, 1, 256, torch.float16, pytest.mark.full, "group-over-a-block-odd-256-dtype1"
        ),
        _group_case(
            142,
            2,
            64,
            torch.bfloat16,
            pytest.mark.full,
            "group-over-a-block-two-kv-heads-64-dtype0",
        ),
        _group_case(
            142,
            2,
            256,
            torch.float16,
            pytest.mark.full,
            "group-over-a-block-two-kv-heads-256-dtype1",
        ),
    ],
)
def test_gqa_dense_decode_covers_a_group_wider_than_one_head_block(
    heads: int, heads_kv: int, dim: int, dtype: torch.dtype
) -> None:
    """Every output head is written when the group needs more than one head block of 64."""
    lengths = (1, 63, 2048) if dim == 256 else (2048,)
    for seq_len_kv in lengths:
        workload = GQADensePrefillWorkload(2, 1, seq_len_kv, heads, heads_kv, dim, dtype)
        inputs = workload.gen_inputs()
        check(workload, GQADenseFwdOp(is_causal=True, target=BUILTIN), *inputs)
        if dim == 256:
            kernel = GQADecodeKernel(  # lint: test-placement allow: pins block_H to 64
                batch=2,
                heads=heads,
                heads_kv=heads_kv,
                seq_len_kv=seq_len_kv,
                dim=dim,
                dtype=dtype,
                config={
                    "block_H": 64,
                    "block_N": 64,
                    "num_split": 1,
                    "num_stages": 1,
                    "threads": 128,
                },
            )
            compare_outputs(
                kernel(*inputs[:3]), workload.ref_program(*inputs), workload.verification(*inputs)
            )


@pytest.mark.in_tree_kernels
@pytest.mark.sm90
@pytest.mark.parametrize(
    "shape, dtype, options, split",
    [
        pytest.param(
            (32, 1, 257, 8, 2, 128),
            torch.float16,
            {"softcap": 2.0},
            False,
            id="fused-softcap",
            marks=pytest.mark.smoke,
        ),
        pytest.param(
            (2, 1, 1025, 64, 8, 64),
            torch.bfloat16,
            {"has_sinks": True},
            True,
            id="split-sinks",
            marks=pytest.mark.smoke,
        ),
        pytest.param(
            (16, 1, 129, 64, 8, 64),
            torch.float16,
            {"has_sinks": True},
            False,
            id="fused-sinks",
            marks=pytest.mark.full,
        ),
        pytest.param(
            (16, 1, 1025, 8, 1, 256),
            torch.float16,
            {"sm_scale": 0.05, "has_sinks": True},
            True,
            id="split-d256-sinks",
            marks=pytest.mark.full,
        ),
        pytest.param(
            (4, 1, 2049, 71, 1, 64),
            torch.bfloat16,
            {},
            True,
            id="split-wide-group",
            marks=pytest.mark.full,
        ),
    ],
)
def test_gqa_dense_decode_ws_matches_reference(
    shape: tuple, dtype: torch.dtype, options: dict, split: bool
) -> None:
    """The warp-specialized decode serves batched SM90 calls with one split or several."""
    torch.manual_seed(0)
    workload = GQADensePrefillWorkload(*shape, dtype, **options)
    op = GQADenseFwdOp(is_causal=True, sm_scale=workload.sm_scale, softcap=options.get("softcap"))
    inputs = workload.gen_inputs()
    if options.get("has_sinks"):
        inputs[-1][0] = -float("inf")
        inputs[-1][1] = float("inf")
        inputs[-1][-1] = 20.0
    padded = (*inputs[:3], *([None] * 6))
    if options.get("has_sinks"):
        padded = (*padded[:8], inputs[-1])
    kernel = op.kernel_for("gqa_dense", lambda: op._dense_call(padded))
    assert isinstance(kernel, GQADecodeWSKernel)
    assert (kernel.plan(shape[2])[0] > 1) == split
    check(workload, op, *inputs)


def _p(shape, plan, id, tier=pytest.mark.full, **options):
    return pytest.param(shape, options, plan, id=id, marks=tier)


@pytest.mark.in_tree_kernels
@pytest.mark.sm90
@pytest.mark.parametrize(
    "shape, options, plan",
    [
        _p((16, 8, 4096, 64, 8, 128), (1, True), "alone", pytest.mark.smoke),
        _p((16, 8, 4160, 64, 8, 128), (2, False), "past-64-tiles", pytest.mark.smoke),
        _p((8, 8, 8192, 64, 8, 128), (2, True), "alone-two-splits"),
        _p((8, 9, 4096, 64, 8, 128), (2, False), "two-row-blocks"),
        _p((17, 8, 4096, 64, 8, 128), (1, False), "more-units-than-sms"),
        _p((2, 4, 1025, 32, 8, 128), (4, True), "tile-capped-grid"),
        _p((5, 1, 8192, 32, 8, 128), (4, False), "under-two-thirds-of-sms"),
        # Three key tiles: one split holds every tile, so the overlapped program serves.
        _p((16, 8, 129, 64, 8, 128), (1, True), "short-context"),
        _p((16, 8, 4096, 64, 8, 256), (1, False), "d256"),
        _p((16, 8, 4096, 64, 8, 128), (2, False), "softcap", softcap=2.0),
    ],
)
def test_gqa_dense_decode_ws_plan(shape: tuple, options: dict, plan: tuple) -> None:
    """The split count and the softmax overlap the warp-specialized decode picks at each
    boundary of its plan on a 132-SM device."""
    workload = GQADensePrefillWorkload(*shape, torch.float16, **options)
    op = GQADenseFwdOp(is_causal=True, softcap=options.get("softcap"))
    padded = (*workload.gen_inputs()[:3], *([None] * 6))
    kernel = op.kernel_for("gqa_dense", lambda: op._dense_call(padded))
    assert isinstance(kernel, GQADecodeWSKernel)
    if kernel._sm_count != 132:
        pytest.skip("the plan is checked on a 132-SM device")
    assert kernel.plan(shape[2]) == plan


@pytest.mark.in_tree_kernels
@pytest.mark.sm90
@pytest.mark.parametrize(
    "shape, dtype, options, kernel_type",
    [
        pytest.param(
            (2, 4, 1025, 32, 8, 128),
            torch.float16,
            {},
            GQADecodeWSKernel,
            id="causal-key-tail",
            marks=pytest.mark.smoke,
        ),
        pytest.param(
            (2, 3, 513, 32, 4, 128),
            torch.bfloat16,
            {"is_causal": False, "softcap": 2.0},
            GQADecodeWSKernel,
            id="noncausal-softcap",
            marks=pytest.mark.smoke,
        ),
        pytest.param(
            (2, 4, 33, 32, 8, 128),
            torch.float16,
            {},
            GQADecodeWSKernel,
            id="one-key-tile",
            marks=pytest.mark.full,
        ),
        pytest.param(
            (1, 16, 4097, 64, 8, 64),
            torch.bfloat16,
            {"has_sinks": True},
            GQADecodeWSKernel,
            id="d64-two-blocks-sinks",
            marks=pytest.mark.full,
        ),
        pytest.param(
            (2, 5, 2049, 8, 1, 256),
            torch.float16,
            {},
            GQADecodeWSKernel,
            id="d256",
            marks=pytest.mark.full,
        ),
        pytest.param(
            (64, 2, 257, 32, 8, 128),
            torch.bfloat16,
            {"has_sinks": True},
            GQADecodeWSKernel,
            id="unsplit-sinks",
            marks=pytest.mark.full,
        ),
        pytest.param(
            (1, 64, 1000, 8, 2, 128),
            torch.float16,
            {},
            GQADecodeWSKernel,
            id="most-positions",
            marks=pytest.mark.full,
        ),
        pytest.param(
            (1, 65, 1000, 8, 2, 128),
            torch.float16,
            {},
            GQADensePersistentWSKernel,
            id="past-the-packed-positions",
            marks=pytest.mark.full,
        ),
    ],
)
def test_gqa_dense_packs_few_query_positions_into_the_decode_program(
    shape: tuple, dtype: torch.dtype, options: dict, kernel_type: type[Kernel]
) -> None:
    """Up to 64 query positions run the warp-specialized decode program, a KV head's rows
    being its group's heads at every position, each causal row limited to its own keys."""
    torch.manual_seed(0)
    workload = GQADensePrefillWorkload(*shape, dtype, **options)
    op = GQADenseFwdOp(
        is_causal=workload.is_causal, sm_scale=workload.sm_scale, softcap=options.get("softcap")
    )
    inputs = workload.gen_inputs()
    kernel = op.kernel_for("gqa_dense", lambda: op._dense_call(inputs))
    assert type(kernel) is kernel_type
    check(workload, op, *inputs)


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


@pytest.mark.in_tree_kernels
@pytest.mark.sm90
@pytest.mark.smoke
def test_gqa_dense_decode_ws_leaves_a_scale_fp32_cannot_hold() -> None:
    """A scale whose base-2 form overflows FP32 stays on the general decode kernel."""
    workload = GQADensePrefillWorkload(16, 1, 1025, 8, 2, 128, torch.bfloat16, sm_scale=3e38)
    op = GQADenseFwdOp(is_causal=True, sm_scale=3e38)
    call = op._dense_call(workload.gen_inputs())
    assert op.key_for("gqa_dense", call) == "gqa_dense_decode"


@pytest.mark.in_tree_kernels
@pytest.mark.smoke
def test_gqa_dense_decode_combines_splits_at_large_scores() -> None:
    """Queries and keys scaled by 4 put each split's base-2 log-sum-exp between about 40
    and 90, where bfloat16 steps by 0.25 or 0.5: the combine must read it in float32."""
    torch.manual_seed(0)
    workload = GQADensePrefillWorkload(8, 1, 2048, 8, 2, 128, torch.bfloat16)
    q, k, *rest = workload.gen_inputs()
    check(workload, GQADenseFwdOp(is_causal=True, target=BUILTIN), q * 4, k * 4, *rest)


@pytest.mark.in_tree_kernels
@pytest.mark.smoke
def test_gqa_dense_decode_preserves_running_max_across_kv_tiles() -> None:
    """Earlier KV tiles with much larger logits than later tiles keep the running maximum
    monotone in ``GQADecodeKernel`` so ``make_online_softmax`` never overflows to inf/NaN."""
    # Head dim 80 leaves the SM90 warp-specialized and split decode kernels, batch 2 leaves
    # the batch-1 kernels, and 4096 keys keep at least two 128-key tiles per split at 16 splits.
    workload = GQADensePrefillWorkload(2, 1, 4096, 8, 2, 80, torch.float16, is_causal=False)
    q, k, v, *_ = workload.gen_inputs()
    # Tile 0 sits at +116.1 log2 and later tiles at -116.1 log2, so dropping the running
    # maximum overflows exp2(+232.3) to inf -> NaN within split 0.
    q.fill_(3.0)
    k.fill_(-3.0)
    k[:, :128].fill_(3.0)
    v.fill_(-1.0)
    v[:, :128].fill_(1.0)

    op = GQADenseFwdOp(is_causal=False, target=BUILTIN)
    check(workload, op, q, k, v)
    assert [type(kernel) for kernel in op.iter_kernels()] == [GQADecodeKernel]


@pytest.mark.in_tree_kernels
@pytest.mark.sm90
@pytest.mark.smoke
def test_gqa_dense_decode_tunes_the_fused_rope_programs(monkeypatch: pytest.MonkeyPatch) -> None:
    """Tuned fused-RoPE decode times the programs forward launches, which read the RoPE
    tables, rather than the plain split program. Each program's last candidate stands in
    for its tuning result, and the program timed last wins."""
    timed_parameters = []

    def record(self, jit_kernel, configs, **kwargs):
        prim_func = jit_kernel.get_tir(**configs[-1])
        timed_parameters.append({buffer.name for buffer in prim_func.buffer_map.values()})
        return SimpleNamespace(config=configs[-1], latency=-float(len(timed_parameters)))

    monkeypatch.setattr(Kernel, "tune_jit_kernel", record)
    torch.manual_seed(0)
    batch, heads, heads_kv, dim, seq_len_kv, dtype = 2, 8, 2, 128, 257, torch.bfloat16
    op = GQADenseFwdOp(is_causal=True, pos_encoding_mode="rope", rotary_dim=dim, target=BUILTIN)
    op.request_tune()
    workload = GQADensePrefillWorkload(
        batch, 1, seq_len_kv, heads, heads_kv, dim, dtype, rotary_dim=dim
    )
    check(workload, op, *workload.gen_inputs())

    assert timed_parameters
    assert all("rope_cos" in parameters for parameters in timed_parameters)


@pytest.mark.in_tree_kernels
@pytest.mark.sm90
@pytest.mark.smoke
def test_gqa_dense_split_decode_reuses_configuration_tiers() -> None:
    """A reused op crosses the tile-size boundary in both directions, including KV tails.

    The 32 parts of three KV heads fill between half and all of an SM90 part's 96 to 132
    SMs, so the split program serves on every SM90 part."""
    op = GQADenseFwdOp(is_causal=True, target=BUILTIN)
    for seq_len in (131072, 131073, 262145, 131071):
        workload = GQADensePrefillWorkload(1, 1, seq_len, 24, 3, 128, torch.float16)
        inputs = workload.gen_inputs()
        q, k, v = inputs[:3]
        out = op(*inputs)
        call = op._dense_call(inputs)
        assert type(op.kernel_for("gqa_dense", lambda call=call: call)) is GQADecodeSplitKernel
        # Grouped FP32 matmuls avoid materializing eight copies of the long KV.
        q_grouped = q[0, 0].reshape(workload.heads_kv, -1, workload.dim).float()
        scores = q_grouped @ k[0].permute(1, 2, 0).float() * workload.sm_scale
        ref = (scores.softmax(-1) @ v[0].transpose(0, 1).float()).reshape_as(out)
        compare_outputs(out, ref.to(out.dtype), workload.verification(*inputs))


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


@pytest.mark.in_tree_kernels
@pytest.mark.sm90
@pytest.mark.smoke
def test_gqa_dense_int32_max_right_window_is_no_window() -> None:
    """A right window of INT32_MAX keys hides none; added to a query position it overflows
    int32, so the output must equal the unwindowed one."""
    workload = GQADensePrefillWorkload(1, 270, 270, 8, 2, 128, torch.float16, is_causal=False)
    op = GQADenseFwdOp(window_size_right=2**31 - 1, target=BUILTIN)
    check(workload, op, *workload.gen_inputs())


@pytest.mark.in_tree_kernels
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
        target=BUILTIN,
    )
    check(workload, op, *workload.gen_inputs())


@pytest.mark.in_tree_kernels
@pytest.mark.sm90
@pytest.mark.smoke
def test_gqa_dense_sliding_window_tuned_tile_skips_two_masked_key_tiles(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A tuned 128x64 tile under a 129-key causal window starts each query tile's walk at
    its first row's window, so its last row meets two fully masked key tiles before any
    score: the online softmax must carry both without NaN. The tuner also only times
    tiles the kernel builds, two 64-row warpgroup halves for 256 threads."""
    tile = {"block_m": 128, "block_n": 64, "num_stages": 2, "threads": 128}
    timed = []

    def record(self, jit_kernel, configs, **kwargs):
        timed.extend(configs)
        return SimpleNamespace(config=tile, latency=1.0)

    monkeypatch.setattr(Kernel, "tune_jit_kernel", record)
    torch.manual_seed(0)
    batch, seq_len, heads, heads_kv, dim, window = 1, 512, 8, 2, 64, 129
    op = GQADenseFwdOp(is_causal=True, window_size_left=window, target=BUILTIN)
    op.request_tune()
    workload = GQADensePrefillWorkload(
        batch, seq_len, seq_len, heads, heads_kv, dim, torch.bfloat16, window_size_left=window
    )
    check(workload, op, *workload.gen_inputs())

    assert tile in timed
    assert all(config["block_m"] * 2 >= config["threads"] for config in timed)


@pytest.mark.in_tree_kernels
@pytest.mark.sm90
@pytest.mark.parametrize(
    ("shape", "dtype", "options", "band"),
    [
        pytest.param(
            (2, 300, 300, 16, 2, 64),
            torch.bfloat16,
            {"window_size_left": 127, "has_sinks": True},
            True,
            id="band-sinks-tail-group8",
            marks=pytest.mark.smoke,
        ),
        pytest.param(
            (1, 300, 300, 8, 2, 64),
            torch.float16,
            {"window_size_left": 0},
            True,
            id="band-diagonal-only",
            marks=pytest.mark.smoke,
        ),
        pytest.param(
            (2, 300, 300, 16, 2, 64),
            torch.bfloat16,
            {"window_size_left": 127, "has_sinks": True, "tune": True},
            True,
            id="band-tuned",
            marks=pytest.mark.full,
        ),
        pytest.param(
            (1, 300, 300, 8, 2, 64),
            torch.float16,
            {"window_size_left": 128},
            True,
            id="band-widest",
            marks=pytest.mark.full,
        ),
        pytest.param(
            (1, 300, 300, 8, 2, 64),
            torch.float16,
            {"window_size_left": 129},
            False,
            id="past-band",
            marks=pytest.mark.full,
        ),
        pytest.param(
            (1, 300, 300, 4, 4, 128),
            torch.bfloat16,
            {"window_size_left": 127, "softcap": 2.0},
            True,
            id="band-mha-d128-softcap",
            marks=pytest.mark.full,
        ),
    ],
)
def test_gqa_dense_window_band(shape, dtype, options, band):
    """A causal window of at most one key tile packs the KV head's query heads into one CTA."""
    options = dict(options)
    tune = options.pop("tune", False)
    workload = GQADensePrefillWorkload(*shape, dtype, is_causal=True, sm_scale=0.125, **options)
    op_options = {k: v for k, v in options.items() if k != "has_sinks"}
    op = GQADenseFwdOp(is_causal=True, sm_scale=workload.sm_scale, target=BUILTIN, **op_options)
    if tune:
        op.request_tune()
    inputs = workload.gen_inputs()
    check(workload, op, *inputs)
    call = op._dense_call(tuple(inputs) + (None,) * (9 - len(inputs)))
    assert (
        isinstance(
            op.kernel_for("gqa_dense", lambda call=call: call), GQADenseSlidingWindowBandKernel
        )
        is band
    )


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


@pytest.mark.in_tree_kernels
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
    op = GQADenseBwdOp(is_causal=True, target=BUILTIN)
    check(workload, op, *workload.gen_inputs())


@pytest.mark.in_tree_kernels
@pytest.mark.sm90
@pytest.mark.smoke
def test_gqa_bwd_partials_return_to_zero_between_calls() -> None:
    """Key blocks whose query heads span several tiles add dK/dV partials into accumulators
    the last tile leaves zeroed, so a second call on the same op starts from zero; each call
    adds dQ into one of two accumulators and zeroes the other, so the third call adds into
    the first call's again. Non-causal full-length key blocks take the same partial path as
    causal ones."""
    workload = GQABwdWorkload(1, 8, 2, 256, 128, False, torch.bfloat16)
    op = GQADenseBwdOp(False, target=BUILTIN)
    inputs = workload.gen_inputs()
    for _ in range(3):
        check(workload, op, *inputs)


@pytest.mark.in_tree_kernels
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
    op = GQADenseBwdOp(causal, target=BUILTIN)
    inputs = workload.gen_inputs()
    check(workload, op, *inputs)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        outputs = op(*inputs)
    for _ in range(3):
        graph.replay()
        check(workload, op, *inputs, runs=lambda *args: outputs)


@pytest.mark.in_tree_kernels
@pytest.mark.smoke
def test_gqa_bwd_refuses_a_head_dim_off_the_contraction_before_building() -> None:
    """Every backward kernel contracts the head dim in steps of 16, so head dim 24 is refused."""
    workload = GQABwdWorkload(1, 8, 2, 128, 24, True, torch.float16)
    op = GQADenseBwdOp(is_causal=True, target=BUILTIN)
    with pytest.raises(OpNotAvailableError, match="head dim must be a multiple of 16"):
        op(*workload.gen_inputs())
    for interface in GQADenseBwdOp.interfaces:
        assert not op._entries_built(interface)


_FP8_VARLEN_SMOKE = ("uniform-causal", "non-causal")


@pytest.mark.in_tree_kernels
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
    op = GQAVarlenFwdOp(out_dtype=out_dtype, target=BUILTIN, **{"is_causal": True, **params})
    check(workload, op, *inputs)


@pytest.mark.in_tree_kernels
@pytest.mark.parametrize(
    "heads, heads_kv, kernel_type",
    [
        pytest.param(
            4,
            1,
            GQAVarlenFP8WSFwdKernel,
            marks=[pytest.mark.sm90, pytest.mark.smoke],
            id="ws-sm90",
        ),
        # Group size 3 does not divide 64, leaving the warp-specialized kernel for the general one.
        pytest.param(
            3,
            1,
            GQAVarlenFP8FwdKernel,
            marks=[pytest.mark.sm90, pytest.mark.smoke],
            id="general-sm90",
        ),
        pytest.param(
            3,
            1,
            GQAVarlenFP8FwdKernel,
            marks=[pytest.mark.sm89, pytest.mark.smoke],
            id="general-sm89",
        ),
    ],
)
def test_gqa_varlen_fp8_preserves_small_tail_probabilities(
    heads: int, heads_kv: int, kernel_type: type[Kernel]
) -> None:
    """Small probabilities on KV tiles after the peak's do not flush to zero in either FP8
    varlen kernel."""
    workload = GQAVarlenScaledWorkload(
        1,
        [128],
        [1024],
        heads,
        heads_kv,
        128,
        False,
        -1,
        -1,
        torch.float8_e4m3fn,
        out_dtype=torch.bfloat16,
    )
    q, k, v, cu_q, cu_kv, *scales = workload.gen_inputs()[:8]
    # Every key tile is narrower than 256 keys, so the tail starts past the peak's.
    _fill_small_tail(q, k, v, scales, slice(256, None))

    op = GQAVarlenFwdOp(is_causal=False, out_dtype=torch.bfloat16, target=BUILTIN)
    check(workload, op, q, k, v, cu_q, cu_kv, *scales)
    assert [type(kernel) for kernel in op.iter_kernels()] == [kernel_type]


@pytest.mark.sm90
@pytest.mark.in_tree_kernels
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
    op = GQAVarlenFwdOp(is_causal=True, out_dtype=torch.bfloat16, target=BUILTIN)
    check(workload, op, *inputs)
    check_overlapping_streams(op, inputs, rounds=2)


@pytest.mark.sm89
@pytest.mark.in_tree_kernels
@pytest.mark.smoke
@pytest.mark.filterwarnings("error:Autotune:RuntimeWarning")
def test_gqa_varlen_fp8_tuned(monkeypatch: pytest.MonkeyPatch, uncached_tuning) -> None:
    """FP8 packed calls supply offsets and scales and launch the tuned program."""
    compile_program = GQAVarlenFP8FwdKernel._compile
    launch_compiles = []

    def record_compile(kernel, config):
        launch_compiles.append(config)
        return compile_program(kernel, config)

    monkeypatch.setattr(GQAVarlenFP8FwdKernel, "_compile", record_compile)
    workload = GQAVarlenScaledWorkload(
        2,
        [129, 17],
        [257, 33],
        8,
        2,
        128,
        True,
        -1,
        -1,
        torch.float8_e4m3fn,
        out_dtype=torch.float16,
    )
    op = GQAVarlenFwdOp(is_causal=True, out_dtype=torch.float16, target=BUILTIN)
    op.request_tune()
    check(workload, op, *workload.gen_inputs())
    assert not launch_compiles, "launch should reuse the autotuner's compiled winner"
    (kernel,) = op.iter_kernels()
    configs = kernel.autotune_configs
    assert kernel.tuning_candidates(configs) == [
        config for config in configs if (config["block_m"], config["block_n"]) != (128, 192)
    ]


@pytest.mark.sm90
@pytest.mark.in_tree_kernels
@pytest.mark.smoke
def test_gqa_varlen_refuses_fp8_off_head_dim_128() -> None:
    call = AttentionCall(
        arch=90,
        sm_count=132,
        dtype=torch.bfloat16,
        batch=2,
        heads=16,
        heads_kv=4,
        dim=64,
        is_causal=True,
        is_fp8=True,
        is_uniform=False,
    )
    with pytest.raises(ValueError, match="requires head dimension 128"):
        GQAVarlenFwdOp(is_causal=True).key_for("gqa_varlen", call)


def _sm89_fp8_call(**fields) -> AttentionCall:
    """An FP8 call on an SM89 block's shared memory, with *fields* overriding the defaults."""
    defaults = dict(
        arch=89,
        sm_count=128,
        smem_budget=BLOCK_SHARED_BYTES_OPT_IN[89],
        dtype=torch.bfloat16,
        batch=2,
        heads=16,
        heads_kv=4,
        dim=128,
        is_causal=True,
        is_fp8=True,
        is_uniform=False,
        device=torch.device(run_device()),
    )
    return AttentionCall(**(defaults | fields))


@pytest.mark.in_tree_kernels
@pytest.mark.smoke
@pytest.mark.parametrize(
    "batch, fits", [pytest.param(2, True, id="fits"), pytest.param(16384, False, id="no-tile")]
)
def test_gqa_varlen_fp8_refuses_the_calls_no_default_tile_fits(batch: int, fits: bool) -> None:
    """A call is refused when no candidate tile and its per-request prefix fit the block's
    shared memory."""
    call = _sm89_fp8_call(batch=batch)
    assert (GQAVarlenFP8FwdKernel.refusal(call) is None) == fits


@pytest.mark.in_tree_kernels
@pytest.mark.smoke
def test_gqa_varlen_refuses_fp8_with_fused_rope_on_sm89() -> None:
    """SM89 serves FP8 varlen only through the pipelined program, which does not rotate."""
    call = _sm89_fp8_call(fuse_rope=True, max_position=512, rotary_dim=64)
    with pytest.raises(ValueError, match="does not serve fused RoPE"):
        GQAVarlenFwdOp(is_causal=True, pos_encoding_mode="rope").key_for("gqa_varlen", call)


@pytest.mark.in_tree_kernels
@pytest.mark.smoke
def test_gqa_dense_refuses_fp8_sinks_on_sm89() -> None:
    """No SM89 dense implementation serves FP8 attention sinks."""
    call = _sm89_fp8_call(
        batch=1,
        heads=8,
        heads_kv=2,
        max_seqlen_q=129,
        seqlen_kv=257,
        has_sinks=True,
        is_uniform=True,
    )
    with pytest.raises(ValueError, match="FP8 attention sinks require SM90"):
        GQADenseFwdOp(is_causal=True).key_for("gqa_dense", call)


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


@pytest.mark.in_tree_kernels
@pytest.mark.sm90
@pytest.mark.smoke
@pytest.mark.parametrize(
    "shape, is_causal, sm_scale, block_m",
    [
        # Head dim 128 reaches the warp-specialized backward, 64 the pipelined one.
        pytest.param((2, 8, 2, 256, 128), True, None, 128, id="d128-causal"),
        pytest.param((2, 8, 2, 256, 128), False, 0.1, 128, id="d128-scaled"),
        # 192-row tiles, whose row sums stay in FP32 beside a log-sum-exp.
        pytest.param((4, 32, 8, 320, 64), True, 0.1, 192, id="d64-causal-scaled"),
    ],
)
def test_gqa_dense_with_lse_fwd_feeds_the_bwd(
    shape: tuple, is_causal: bool, sm_scale: float | None, block_m: int
) -> None:
    """GQADenseWithLSEFwdOp's ``o`` and natural-log ``lse`` go into GQADenseBwdOp as they
    are, and the gradients are those of the same attention."""
    torch.manual_seed(0)
    dtype = torch.bfloat16
    workload = GQABwdWorkload(*shape, is_causal, dtype, sm_scale)
    do, *qkv, _, _ = workload.gen_inputs()
    q, k, v = (t.detach() for t in qkv)
    op = GQADenseWithLSEFwdOp(is_causal=is_causal, sm_scale=sm_scale, target=BUILTIN)
    o, lse = op(q, k, v)
    assert [kernel.block_m for kernel in op.iter_kernels()] == [block_m]
    _, heads, heads_kv, *_ = shape
    options = dict(heads=heads, heads_kv=heads_kv, is_causal=is_causal, sm_scale=sm_scale)
    expected_lse = dense_gqa_logits(q, k, **options).logsumexp(-1)
    # Row sums of 16-bit probabilities miss this bound; FP32 sums meet it.
    torch.testing.assert_close(lse, expected_lse, atol=1e-4, rtol=0)
    compare_outputs(o, dense_gqa_ref(q, k, v, **options), dense_gqa_verification(dtype))

    grads = GQADenseBwdOp(is_causal=is_causal, sm_scale=sm_scale, target=BUILTIN)(
        do, q, k, v, o, lse
    )
    compare_outputs(grads, workload.ref_program(do, q, k, v, o, lse), workload.verification(do))


@pytest.mark.in_tree_kernels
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
    dq, dk, dv = GQADenseBwdOp(is_causal=True, target=BUILTIN)(do, q, k, v, o, lse)
    assert (dq[:, 7] == 0).all()
    expected = workload.ref_program(do, q, k, v, o, lse)
    compare_outputs((dq, dk, dv), expected, workload.verification(do))


@pytest.mark.smoke
@pytest.mark.in_tree_kernels
def test_gqa_dense_bwd_refuses_what_its_kernels_do_not_serve() -> None:
    """A window or softcap of the forward is refused by name, not silently dropped."""
    workload = GQABwdWorkload(1, 4, 2, 128, 64, True, torch.bfloat16)
    inputs = [t.detach() for t in workload.gen_inputs()]
    with pytest.raises(OpNotAvailableError, match="softcap"):
        GQADenseBwdOp(is_causal=True, softcap=30.0)(*inputs)
    with pytest.raises(OpNotAvailableError, match="sliding window"):
        GQADenseBwdOp(is_causal=True, window_size_left=32)(*inputs)


@pytest.mark.smoke
@pytest.mark.in_tree_kernels
def test_gqa_dense_bwd_int32_max_right_window_is_no_window() -> None:
    """The forward serves a right window of INT32_MAX keys as no window, so the backward
    serves the same window and returns the unwindowed gradients."""
    workload = GQABwdWorkload(1, 4, 2, 128, 64, False, torch.bfloat16)
    check(
        workload, GQADenseBwdOp(window_size_right=2**31 - 1, target=BUILTIN), *workload.gen_inputs()
    )


@pytest.mark.in_tree_kernels
@pytest.mark.sm90
@pytest.mark.parametrize(
    "row, plan, dtypes",
    [
        # Both lengths on 128-row boundaries: the first group scores its diagonal tile's lower
        # 64 keys alone. Each dtype runs here; the other D128 rows take one each.
        pytest.param(
            dict(B=1, S_q=256, S_kv=256, H=8, H_kv=2, D=128),
            dict(diag_aligned=True),
            ("float16",),
            marks=pytest.mark.smoke,
            id="square-float16",
        ),
        pytest.param(
            dict(B=1, S_q=256, S_kv=256, H=8, H_kv=2, D=128),
            dict(diag_aligned=True),
            ("bfloat16",),
            marks=pytest.mark.smoke,
            id="square-bfloat16",
        ),
        # More tiles than SMs, rows past the last full tile, and a softcap that bends the scores.
        pytest.param(
            dict(B=2, S_q=700, S_kv=1100, H=32, H_kv=8, D=128, softcap=2.0),
            {},
            ("float16",),
            marks=pytest.mark.full,
            id="d128-rect-softcap-float16",
        ),
        # Keys and values over half of an H200's L2: the grouped tile order.
        pytest.param(
            dict(B=1, S_q=2304, S_kv=8192, H=32, H_kv=8, D=128),
            dict(rank_group=16, diag_aligned=True),
            ("bfloat16",),
            marks=pytest.mark.full,
            id="d128-grouped-bfloat16",
        ),
        # Eight tiles, the first starting at row -64: each tile's keys split in parts, merged
        # with their log-sum-exp.
        pytest.param(
            dict(B=1, S_q=150, S_kv=1100, H=4, H_kv=1, D=128),
            dict(split=True),
            ("float16",),
            marks=pytest.mark.full,
            id="d128-split-float16",
        ),
        # One wave of tiles, where 192 rows leave the busiest SM as many key steps, and several.
        # The first is the 128-row program's cell with a log-sum-exp; the d64 cases of
        # test_gqa_dense_persistent_prefill_matches_reference have the ones without.
        pytest.param(
            dict(B=2, S_q=700, S_kv=1100, H=16, H_kv=4, D=64, softcap=30.0),
            dict(block_m={128: 128, 700: 192}),
            ("float16",),
            marks=pytest.mark.full,
            id="d64-rect-softcap-float16",
        ),
        # Two consumers, and query rows past the last full tile.
        pytest.param(
            dict(B=2, S_q=200, S_kv=333, H=8, H_kv=2, D=32, is_causal=False),
            {},
            ("bfloat16",),
            marks=pytest.mark.full,
            id="d32-noncausal-tail-bfloat16",
        ),
        # The persistent program's buffers exceed shared memory: the WS kernel serves it.
        pytest.param(
            dict(B=1, S_q=200, S_kv=333, H=8, H_kv=2, D=144, softcap=30.0),
            dict(persistent=False),
            ("float16", "bfloat16"),
            marks=pytest.mark.full,
            id="d144-ws-softcap",
        ),
    ],
)
def test_gqa_dense_with_lse_fwd_matches_reference(row: dict, plan: dict, dtypes: tuple) -> None:
    """A manifest call's ``(o, lse)`` against the FP32 reference; the persistent kernel
    serves it wherever its buffers fit, with the diagonal width, tile order and key parts that
    ``plan`` states. ``block_m`` maps the query lengths to run to their tile's rows."""
    op = None
    block_m = plan.get("block_m", {row["S_q"]: None})
    for dtype, seq_len_q in itertools.product(dtypes, block_m):
        torch.manual_seed(0)
        call = manifest_call(
            "GQADenseWithLSEFwdOp", {"T": dtype}, **{"is_causal": True, **row, "S_q": seq_len_q}
        )
        workload = GQADenseWithLSECall(call)
        op = op or GQADenseWithLSEFwdOp(**workload.arguments(), target=BUILTIN)
        check(workload, op, *workload.gen_inputs())
    persistent = [k for k in op.iter_kernels() if isinstance(k, GQADensePersistentWSKernel)]
    assert bool(persistent) == plan.get("persistent", True)
    if "block_m" in plan:
        assert [kernel.block_m for kernel in persistent] == list(block_m.values())
    for kernel in persistent:
        assert kernel.diag_aligned == plan.get("diag_aligned", False)
        if "rank_group" in plan:
            assert kernel.rank_group == plan["rank_group"]
        if plan.get("split"):
            assert kernel.num_splits > 1


@pytest.mark.in_tree_kernels
@pytest.mark.parametrize(
    "batch, seq_len_q, seq_len_kv, heads, is_causal, splits",
    [
        # 32 tiles of 16 key steps on 132 SMs: four parts each.
        pytest.param(1, 128, 2048, 32, True, 4, marks=pytest.mark.smoke, id="few-tiles"),
        # 256 tiles fill the SMs.
        pytest.param(8, 128, 2048, 32, True, 1, marks=pytest.mark.smoke, id="tiles-fill-sms"),
        # 150 rows align the first tile to row -64: it has eight key steps, the others nine.
        pytest.param(1, 150, 1100, 4, True, 8, marks=pytest.mark.smoke, id="partial-first-tile"),
        # Two parts would take one key step off two: less than the merge costs.
        pytest.param(1, 128, 256, 32, True, 1, marks=pytest.mark.full, id="saves-one-step"),
        # Three key steps cap the parts at three, which take two steps off.
        pytest.param(1, 128, 384, 32, False, 3, marks=pytest.mark.full, id="capped-by-steps"),
        # The first causal tile of a square call has one key step.
        pytest.param(1, 512, 512, 8, True, 1, marks=pytest.mark.full, id="shortest-tile-one-step"),
    ],
)
def test_gqa_dense_persistent_splits_the_keys_of_few_tiles(
    batch: int, seq_len_q: int, seq_len_kv: int, heads: int, is_causal: bool, splits: int
) -> None:
    """Parts a tile's key steps divide into: the SMs over the tiles, at most the shortest
    tile's key steps, and only where they take two key steps off the longest tile."""
    call = AttentionCall(
        arch=90,
        sm_count=132,
        dtype=torch.bfloat16,
        batch=batch,
        heads=heads,
        heads_kv=heads,
        dim=128,
        max_seqlen_q=seq_len_q,
        seqlen_kv=seq_len_kv,
        is_causal=is_causal,
    )
    assert GQADensePersistentWSKernel._num_splits(call) == splits


@pytest.mark.in_tree_kernels
@pytest.mark.smoke
def test_gqa_dense_persistent_bounds_choose_the_taller_tile() -> None:
    """Llama-3.2 1B's 1024 tiles of 128 rows on 132 SMs: the steps of each round's end CTAs
    alone show that 192-row tiles leave the busiest SM fewer."""
    call = AttentionCall(
        arch=90,
        sm_count=132,
        dtype=torch.bfloat16,
        batch=2,
        heads=32,
        heads_kv=8,
        dim=64,
        max_seqlen_q=2048,
        seqlen_kv=2048,
        is_causal=True,
    )
    assert GQADensePersistentWSKernel._block_m(call) == 192


@pytest.mark.in_tree_kernels
@pytest.mark.sm90
@pytest.mark.parametrize(
    "case, dtype",
    [
        # Three parts of 128 keys average 100.015625, -50 and -50: with the first rounded to
        # 16 bits, they merge to 0 instead of 0.0052.
        pytest.param("cancel", torch.float16, marks=pytest.mark.smoke, id="cancel-f16"),
        pytest.param("cancel", torch.bfloat16, marks=pytest.mark.smoke, id="cancel-bf16"),
        # Logits of 2^28 over parts of 256, 256, 256 and 232 keys: an FP32 log-sum-exp per
        # part rounds the key counts away and weighs the parts alike.
        pytest.param("large", torch.float16, marks=pytest.mark.full, id="large-logits"),
        # The same logits beside a sink of 2^28 over three parts of 128 keys.
        pytest.param("sink", torch.bfloat16, marks=pytest.mark.full, id="large-logits-sink"),
    ],
)
def test_gqa_dense_split_merges_parts_without_rounding(case: str, dtype: torch.dtype) -> None:
    """Merged parts match the reference where 16-bit part outputs or an FP32 log-sum-exp
    per part would lose the result."""
    heads, heads_kv, dim = 32, 8, 128
    seq_len_kv = 1000 if case == "large" else 384
    q = torch.zeros(1, 128, heads, dim, device=run_device(), dtype=dtype)
    k = torch.zeros(1, seq_len_kv, heads_kv, dim, device=run_device(), dtype=dtype)
    v = torch.zeros_like(k)
    sm_scale, sinks = None, None
    if case == "cancel":
        v[:, :32] = 100.0625 if dtype == torch.float16 else 100.5
        v[:, 32:128] = 100
        v[:, 128:] = -50
    else:
        # 4096 * 4096 * 128 * 0.125: every logit is 2^28.
        q.fill_(4096)
        k.fill_(4096)
        sm_scale = 0.125
        if case == "large":
            v[:, 768:] = 8
        else:
            v.fill_(1)
            sinks = torch.full((heads,), 2.0**28, device=run_device())
    op = GQADenseFwdOp(is_causal=False, sm_scale=sm_scale, target=BUILTIN)
    output = op(q, k, v, sinks=sinks) if sinks is not None else op(q, k, v)
    assert all(kernel.num_splits > 1 for kernel in op.iter_kernels())
    expected = dense_gqa_ref(
        q, k, v, heads=heads, heads_kv=heads_kv, is_causal=False, sm_scale=sm_scale, sinks=sinks
    )
    compare_outputs(output, expected, dense_gqa_verification(dtype))


@pytest.mark.in_tree_kernels
@pytest.mark.sm90
@pytest.mark.smoke
def test_gqa_dense_persistent_masks_the_keys_past_a_narrow_last_tile() -> None:
    """897 keys in four parts: the last part's last key tile holds one key, so its softmax
    covers only the lower 64 keys of that tile. Equal logits and unit values give an output
    of exactly 1; a key past the end that escapes the mask lowers it to 897 / 960."""
    heads, heads_kv, dim, seq_len_kv = 32, 8, 128, 897
    q = torch.zeros(1, 128, heads, dim, device=run_device(), dtype=torch.bfloat16)
    k = torch.zeros(1, seq_len_kv, heads_kv, dim, device=run_device(), dtype=torch.bfloat16)
    v = torch.ones_like(k)
    op = GQADenseFwdOp(is_causal=False, target=BUILTIN)
    output = op(q, k, v)
    assert all(kernel.num_splits == 4 for kernel in op.iter_kernels())
    torch.testing.assert_close(output, torch.ones_like(output), atol=0, rtol=0)


@pytest.mark.in_tree_kernels
@pytest.mark.smoke
def test_gqa_dense_with_lse_fwd_refuses_a_window_by_name() -> None:
    """No windowed kernel writes the log-sum-exp, so a windowed call is refused, naming it."""
    q = torch.randn(1, 128, 8, 64, device=run_device(), dtype=torch.bfloat16)
    k = torch.randn(1, 128, 2, 64, device=run_device(), dtype=torch.bfloat16)
    with pytest.raises(OpNotAvailableError, match="log-sum-exp"):
        GQADenseWithLSEFwdOp(is_causal=True, window_size_left=32, target=BUILTIN)(q, k, k)

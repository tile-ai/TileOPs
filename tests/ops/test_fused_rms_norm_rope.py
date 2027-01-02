import pytest
import torch

from tests.cuda_graph_contract import check_replay
from tests.workload_test_base import check
from tileops.backend import OpNotAvailableError
from tileops.contracts.norm import FusedRMSNormRoPECall
from tileops.norm import FusedRMSNormRoPEFwdOp, RMSNormFwdOp
from tileops.quantization import FP8QuantPerTokenGroupFwdOp
from tileops.rope import RoPECosSinFwdOp
from tileops.validation.workloads.device import run_device
from tileops.validation.workloads.norm import FusedRMSNormRoPEWorkload

_SMOKE = pytest.mark.smoke
_FULL = pytest.mark.full
_QUANT = {"quant_group_size": 64, "quant_eps": 1e-4}


@pytest.mark.parametrize(
    "workload",
    [
        pytest.param(
            FusedRMSNormRoPEWorkload(1, 1, 512, 32, 4096, 4095, **_QUANT),
            marks=_SMOKE,
            id="kv-decode-last-table-row",
        ),
        pytest.param(
            FusedRMSNormRoPEWorkload(1, 64, 512, 32, 4096, 100, has_weight=False),
            marks=_FULL,
            id="queries-decode",
        ),
        pytest.param(
            FusedRMSNormRoPEWorkload(7, 3, 512, 32, 16, 2, **_QUANT),
            marks=_FULL,
            id="row-tail-of-odd-heads",
        ),
        pytest.param(FusedRMSNormRoPEWorkload(0, 64, 512, 32, 8), marks=_FULL, id="empty-call"),
        pytest.param(
            FusedRMSNormRoPEWorkload(9, 1, 512, 32, 16, 12), marks=_FULL, id="offset-past-table"
        ),
        pytest.param(
            FusedRMSNormRoPEWorkload(4, 1, 512, 32, 16, 2**31 - 1),
            marks=_FULL,
            id="offset-int32-max",
        ),
        pytest.param(
            FusedRMSNormRoPEWorkload(9, 1, 512, 32, 16, -3), marks=_FULL, id="offset-before-table"
        ),
        pytest.param(
            FusedRMSNormRoPEWorkload(9, 1, 512, 32, 16, magnitude=1e-9, **_QUANT),
            marks=_FULL,
            id="rows-the-eps-shrinks-below-the-quantization-floor",
        ),
        pytest.param(
            FusedRMSNormRoPEWorkload(6, 2, 256, 32, 8, quant_group_size=32),
            marks=_FULL,
            id="narrowest-row",
        ),
        pytest.param(
            FusedRMSNormRoPEWorkload(5, 2, 2048, 128, 8, quant_group_size=256),
            marks=_FULL,
            id="widest-row",
        ),
        pytest.param(
            FusedRMSNormRoPEWorkload(6, 2, 256, 128, 8), marks=_FULL, id="whole-row-rotated"
        ),
    ],
)
def test_fused_rms_norm_rope(workload: FusedRMSNormRoPEWorkload) -> None:
    """Each stage of the reference rounds to bfloat16. ``offset-past-table`` starts nine tokens at
    row 12 of 16, so its last five read the last row, ``offset-int32-max`` has every token read
    it, and ``offset-before-table`` starts at row -3, so its first three read row 0."""
    check(workload, FusedRMSNormRoPEFwdOp(**workload.params), *workload.gen_inputs())


@pytest.mark.parametrize(
    "tokens, heads, dim, quantized",
    [
        pytest.param(1, 1, 512, True, marks=_SMOKE),
        pytest.param(513, 1, 512, True, marks=_FULL),
        pytest.param(5, 64, 512, False, marks=_FULL),
        pytest.param(5, 3, 256, True, marks=_FULL),
    ],
)
def test_fused_rms_norm_rope_equals_the_ops_it_replaces(tokens, heads, dim, quantized) -> None:
    """Rows of 256 and 512, DeepSeek-V4-Flash's KV rows and queries among them, equal
    ``RMSNormFwdOp``, ``RoPECosSinFwdOp`` and ``FP8QuantPerTokenGroupFwdOp`` run in turn, bit for
    bit."""
    workload = FusedRMSNormRoPEWorkload(tokens, heads, dim, 32, 1024, 7, has_weight=quantized)
    x, weight, cos, sin, offsets = workload.gen_inputs()
    eps, rotary = 1e-6, 2 * cos.shape[1]
    want = RMSNormFwdOp((dim,), eps)(x, weight)
    rope = RoPECosSinFwdOp(interleaved=True, inplace=True)
    rope(want.unsqueeze(0)[..., -rotary:], cos, sin, seqlen_offsets=offsets)
    if quantized:
        quant = FP8QuantPerTokenGroupFwdOp(
            _QUANT["quant_group_size"], eps=_QUANT["quant_eps"], use_ue8m0=True, inplace=True
        )
        quant(want[..., :-rotary])
    op = FusedRMSNormRoPEFwdOp(eps, **(_QUANT if quantized else {}))
    got = op(x, weight, cos, sin, offsets)
    assert torch.equal(got.view(torch.int16), want.view(torch.int16))


@pytest.mark.sm90
@pytest.mark.cuda_graph(op="FusedRMSNormRoPEFwdOp")
@pytest.mark.smoke
def test_fused_rms_norm_rope_graph_replay() -> None:
    """A decode step's KV row, the position read from the offset tensor at replay."""
    workload = FusedRMSNormRoPEWorkload(1, 1, 512, 32, 4096, 100, **_QUANT)
    x, weight, cos, sin, offsets = workload.gen_inputs()
    fresh = (x.flip(-1), weight.flip(0), -cos, -sin, offsets + 2900)
    check_replay(workload, FusedRMSNormRoPEFwdOp(**_QUANT), fresh)


@pytest.mark.smoke
@pytest.mark.in_tree_kernels
@pytest.mark.parametrize(
    "dim, rotary_half, group, reason",
    [
        (128, 32, None, "256 to 2048"),
        (768, 32, None, "power of two"),
        (512, 6, None, "whole vectors"),
        (2048, 256, None, "last step"),
        (512, 32, 4, "quant_group_size"),
        (1024, 64, 448, "quant_group_size"),
    ],
)
def test_fused_rms_norm_rope_refuses_what_no_kernel_serves(dim, rotary_half, group, reason) -> None:
    call = FusedRMSNormRoPECall(
        heads=1,
        dim=dim,
        rotary_half=rotary_half,
        has_weight=True,
        quant_group_size=group,
        device=run_device(),
    )
    with pytest.raises(OpNotAvailableError, match=reason):
        FusedRMSNormRoPEFwdOp().key_for("fused_rms_norm_rope", call)

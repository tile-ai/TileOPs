"""Input layouts and checks shared by the linear-attention tests of the ops and of their H200 kernels."""

import math

import pytest
import torch

from tests.workload_test_base import check
from tileops._utils.utils import device_facts
from tileops.linear_attention import KDAFwdOp
from tileops.validation.workloads.device import run_device
from tileops.validation.workloads.linear_attention.deltanet import (
    decode_verification,
    deltanet_decode_torch,
)
from tileops.validation.workloads.linear_attention.kda import KDAFwdCall, KDAFwdWorkload
from tileops.validation.workloads.numerics import compare_outputs
from tileops.validation.workloads.workload_base import manifest_call


def projection_columns(tensors: list[torch.Tensor], pad: int) -> list[torch.Tensor]:
    """*tensors*, each ``(B, S, *row)``, copied into the columns of one ``(B * S, width)``
    tensor, as a fused projection lays them out: each starts on a 16-byte boundary, and the
    rows hold *pad* columns past the last. Returns views of those columns."""
    first = tensors[0]
    widths = [math.prod(t.shape[2:]) for t in tensors]
    starts = [sum(-(-w // 8) * 8 for w in widths[:i]) for i in range(len(widths))]
    wide = torch.randn(
        first.shape[0] * first.shape[1], starts[-1] + widths[-1] + pad, device=first.device
    ).to(first.dtype)
    views = [
        wide[:, a : a + w].view(t.shape) for t, a, w in zip(tensors, starts, widths, strict=True)
    ]
    for view, t in zip(views, tensors, strict=True):
        view.copy_(t)
    return views


def check_deltanet_decode_steps(op, batch: int, heads: int, dim_k: int, dim_v: int, dtype) -> None:
    """Eight decode steps from a zero state, each output and state checked against the
    reference."""
    torch.manual_seed(42)
    device = run_device()
    state_op = torch.zeros(batch, heads, dim_k, dim_v, device=device, dtype=dtype)
    state_ref = torch.zeros(batch, heads, dim_k, dim_v, device=device, dtype=dtype)
    for _ in range(8):
        q = torch.randn(batch, heads, dim_k, device=device, dtype=dtype) * 0.1
        k = torch.randn(batch, heads, dim_k, device=device, dtype=dtype) * 0.1
        v = torch.randn(batch, heads, dim_v, device=device, dtype=dtype) * 0.1
        beta = torch.rand(batch, heads, device=device, dtype=dtype) * 0.5

        o_ref, state_ref = deltanet_decode_torch(q, k, v, beta, state_ref)
        o_ref = o_ref.to(dtype)
        state_ref = state_ref.to(dtype)

        with torch.no_grad():
            o_op, state_op = op(q, k, v, beta, state_op)

        compare_outputs(o_op, o_ref, decode_verification(dtype))
        compare_outputs(state_op, state_ref, decode_verification(dtype))


# Smoke runs the first state layout; the second is full.
STATE_LAYOUTS = [
    pytest.param(False, marks=pytest.mark.smoke, id="key-major"),
    pytest.param(True, marks=pytest.mark.full, id="value-major"),
]


QWEN_FLAGS = {
    "use_qk_l2norm_in_kernel": True,
    "use_beta_sigmoid_in_kernel": True,
    "use_gate_in_kernel": True,
}


def check_kda(*args, **kwargs):
    workload = KDAFwdWorkload(*args, **kwargs)
    check(workload, KDAFwdOp(use_qk_l2norm_in_kernel=True), *workload.gen_inputs())


def raw_gate_workload(
    batch,
    seqlen,
    dim,
    lower_bound,
    some=(),
    dtype="bfloat16",
    heads=4,
    value_heads=None,
    l2norm=True,
    **shape,
):
    """A raw-gate workload and the op it checks."""
    call = manifest_call(
        "KDAFwdOp",
        {"T": dtype},
        B=batch,
        S=seqlen,
        H=heads,
        HV=value_heads or heads,
        K=dim,
        V=dim,
        use_qk_l2norm_in_kernel=l2norm,
        use_gate_in_kernel=True,
        lower_bound=lower_bound,
        some=[*some, "A_log"],
        **shape,
    )
    return KDAFwdCall(call), KDAFwdOp(**call.arguments())


def strong_decays(dtype):
    """Uniform per-token log decays whose sum over a 16-row block overflows *dtype*."""
    return (-20.0, -12.0) if dtype == torch.bfloat16 else (-4.0, -2.0)


def one_wave_heads(sequences: int) -> int:
    """Value heads, a multiple of four, that give *sequences* sequences as many (sequence,
    value head) pairs as the device has SMs, rounded down."""
    return 4 * (device_facts().sm_count // (4 * sequences))


def check_strided_equals_packed(op: KDAFwdOp, strided) -> None:
    """*op* over *strided*, in signature order, returns bit for bit what it returns over the
    same inputs with ``q``, ``k``, ``v``, ``g`` and ``beta`` packed, each on a copy of the pool."""

    def run(inputs):
        *tensors, slots, accepted = inputs
        tensors[5] = tensors[5].clone()
        return op(*tensors, state_indices=slots, num_accepted_tokens=accepted)

    packed = (*(t.contiguous() for t in strided[:5]), *strided[5:])
    for got, want in zip(run(strided), run(packed), strict=True):
        assert torch.equal(got, want)


GLM_FLAGS = {
    "use_qk_l2norm_in_kernel": True,
    "use_gate_in_kernel": True,
    "lower_bound": -5.0,
}

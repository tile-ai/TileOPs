"""The H200 kernels behind causal_conv1d calls: selection, tuning and internals."""

import re

import pytest
import torch

from tests.ops.causal_conv1d_helpers import prefill_call
from tests.workload_test_base import check
from tileops._kernels.kernel_base import Kernel
from tileops.backend import OpNotAvailableError
from tileops.contracts.mamba import CausalConv1dCall, CausalConv1dUpdateCall
from tileops.mamba import CausalConv1dFwdOp, CausalConv1dUpdateFwdOp
from tileops.validation.workloads.device import run_device
from tileops.validation.workloads.mamba import (
    CausalConv1dFwdCall,
    CausalConv1dUpdateFwdCall,
)
from tileops.validation.workloads.workload_base import manifest_call, with_written_inputs
from tileops_nvidia_h200.constants import BLOCK_SHARED_BYTES_OPT_IN

_SMOKE = pytest.mark.smoke
_FULL = pytest.mark.full


@pytest.mark.smoke
@pytest.mark.in_tree_kernels
def test_causal_conv1d_prefill_refuses_a_ring_past_shared_memory() -> None:
    """A dilated filter lengthens the token ring a block stages in shared memory: dispatch
    refuses a ring past the budget before a build and names the budget."""
    (in_tree,) = Kernel.devices
    call = CausalConv1dCall(
        arch=89,
        sm_count=142,
        smem_budget=BLOCK_SHARED_BYTES_OPT_IN[89],
        dim=256,
        width=4,
        dtype=torch.bfloat16,
        weight_dtype=torch.bfloat16,
        state_len=210,
        dilation=70,
        x_stride=256,
        device=torch.device(in_tree),
    )
    with pytest.raises(
        OpNotAvailableError, match=f"bytes of tokens, past the {BLOCK_SHARED_BYTES_OPT_IN[89]}"
    ):
        CausalConv1dFwdOp(dilation=70).key_for("causal_conv1d", call)


@pytest.mark.smoke
@pytest.mark.in_tree_kernels
def test_causal_conv1d_prefill_refuses_tokens_closer_than_a_row() -> None:
    """A call spec whose x rows lie closer than its channels, the op's own calls never
    among them, is refused before a build: the program would read overlapping rows."""
    (in_tree,) = Kernel.devices
    call = CausalConv1dCall(
        dim=256,
        width=4,
        dtype=torch.bfloat16,
        weight_dtype=torch.bfloat16,
        state_len=3,
        x_stride=0,
        device=torch.device(in_tree),
    )
    with pytest.raises(OpNotAvailableError, match="0 elements apart, closer than its 256"):
        CausalConv1dFwdOp().key_for("causal_conv1d", call)


_RESIDENCY = (
    pytest.param(8192, 3, ([100, 900],), marks=_SMOKE, id="dilated"),
    pytest.param(8192, 1, ([2500, 1000, 500, 96], [200]), marks=_FULL, id="every-token-count"),
)


@pytest.mark.in_tree_kernels
@pytest.mark.parametrize("dim, dilation, runs", _RESIDENCY)
def test_causal_conv1d_prefill_keeps_a_thread_to_its_register_share(dim, dilation, runs) -> None:
    """A build asks ptxas (``__launch_bounds__``) for the one-warp blocks an SM its config's
    register share and token rings allow, and a dilated build for none. One program serves
    every token count, and every call's output and state stay right."""
    props = torch.cuda.get_device_properties(run_device())
    regs, smem = props.regs_per_multiprocessor, props.shared_memory_per_multiprocessor
    op = None
    for seq_lens in runs:
        call = prefill_call(
            {"T": "float16", "Tw": "float16"},
            D=dim,
            W=4,
            L=3 * dilation,
            seq_lens=seq_lens,
            dilation=dilation,
            some=["has_initial_state"],
            bias=None,
        )
        workload = CausalConv1dFwdCall(call)
        op = op or CausalConv1dFwdOp(**call.arguments())
        check(
            workload,
            op,
            *workload.gen_inputs(),
            runs=with_written_inputs(op),
        )
    (kernel,) = op._entries_built("causal_conv1d").values()
    sources = [program.get_kernel_source() for program in kernel._generation.programs.values()]
    bounds = [b for s in sources for b in re.findall(r"__launch_bounds__\(([\d, ]+)\)", s)]
    cfg = kernel.config
    ring = cfg["stages"] * cfg["seg"] * 32 * cfg["vec"] * 2
    held = 1 if dilation > 1 else min(regs // (32 * 128), smem // ring)
    assert bounds == [f"32, {held}"]


@pytest.mark.smoke
@pytest.mark.in_tree_kernels
def test_causal_conv1d_update_refuses_a_state_past_shared_memory() -> None:
    """A draft verification stages its block's state rows in shared memory, which a long
    enough state outgrows: dispatch refuses the call before a build and names the budget."""
    (in_tree,) = Kernel.devices
    call = CausalConv1dUpdateCall(
        arch=90,
        sm_count=132,
        smem_budget=BLOCK_SHARED_BYTES_OPT_IN[90],
        dim=256,
        width=4,
        dtype=torch.bfloat16,
        weight_dtype=torch.bfloat16,
        state_len=480,
        pooled=True,
        varlen=True,
        rollback=True,
        device=torch.device(in_tree),
    )
    with pytest.raises(
        OpNotAvailableError, match=f"bytes of state, past the {BLOCK_SHARED_BYTES_OPT_IN[90]}"
    ):
        CausalConv1dUpdateFwdOp().key_for("causal_conv1d_update", call)


@pytest.mark.smoke
@pytest.mark.in_tree_kernels
def test_causal_conv1d_update_stages_rows_of_one_cache_line() -> None:
    """A decode step whose state rows each fill one 128-byte L2 line (64 bf16 columns) stages
    them through shared memory."""
    (in_tree,) = Kernel.devices
    spec = CausalConv1dUpdateCall(
        arch=90,
        sm_count=132,
        smem_budget=BLOCK_SHARED_BYTES_OPT_IN[90],
        dim=256,
        width=4,
        dtype=torch.bfloat16,
        weight_dtype=torch.bfloat16,
        state_len=64,
        pooled=True,
        device=torch.device(in_tree),
    )
    assert CausalConv1dUpdateFwdOp().key_for("causal_conv1d_update", spec) == (
        "causal_conv1d_update"
    )


_LONG_STATE = (
    # One column past a 128-byte row: width 2, two channels a thread, no bias, no activation.
    pytest.param(
        2, 6, 2, 1, 65, "float16", "float16", [], None, marks=_SMOKE, id="fp16-width-2-plain"
    ),
    # A state exactly its span; eight channels a thread take two 16-byte bias loads.
    pytest.param(
        3,
        8,
        4,
        152,
        456,
        "bfloat16",
        "float32",
        ["bias"],
        "silu",
        marks=_SMOKE,
        id="span-fp32-filters",
    ),
)


@pytest.mark.in_tree_kernels
@pytest.mark.parametrize(
    "batch, dim, width, dilation, state_len, dtype, weight_dtype, some, activation", _LONG_STATE
)
def test_causal_conv1d_update_holds_a_long_state_in_registers(
    batch, dim, width, dilation, state_len, dtype, weight_dtype, some, activation
) -> None:
    """A decode step whose state rows are longer than one 128-byte L2 line runs the kernel
    that holds each thread's state tokens in registers, and advances its first
    (W - 1) * dilation columns."""
    (in_tree,) = Kernel.devices
    spec = CausalConv1dUpdateCall(
        arch=90,
        sm_count=132,
        smem_budget=BLOCK_SHARED_BYTES_OPT_IN[90],
        dim=dim,
        width=width,
        dtype=getattr(torch, dtype),
        weight_dtype=getattr(torch, weight_dtype),
        state_len=state_len,
        dilation=dilation,
        has_bias="bias" in some,
        silu=activation is not None,
        device=torch.device(in_tree),
    )
    op = CausalConv1dUpdateFwdOp(activation=activation, dilation=dilation)
    assert op.key_for("causal_conv1d_update", spec) == "causal_conv1d_update_register"
    call = manifest_call(
        "CausalConv1dUpdateFwdOp",
        {"T": dtype, "Tw": weight_dtype},
        B=batch,
        D=dim,
        W=width,
        L=state_len,
        dilation=dilation,
        activation=activation,
        some=some,
        **({} if "bias" in some else {"bias": None}),
    )
    workload = CausalConv1dUpdateFwdCall(call)
    op = CausalConv1dUpdateFwdOp(**call.arguments())
    check(workload, op, *workload.gen_inputs(), runs=with_written_inputs(op))

"""The H200 kernels behind deltanet calls: selection, tuning and internals."""

import pytest
import torch

from tests.tuning_stubs import sweep_tests
from tests.workload_test_base import check
from tileops._kernels.kernel_base import Kernel
from tileops.backend import OpNotAvailableError
from tileops.contracts.linear_attention import DeltaNetChunkCall
from tileops.linear_attention import (
    DeltaNetChunkBwdOp,
    DeltaNetChunkFwdOp,
    DeltaNetRecurrentFwdOp,
)
from tileops.validation.workloads.linear_attention.deltanet import (
    DeltaNetChunkwiseWorkload,
    DeltaNetDecodeWorkload,
)
from tileops_nvidia_h200.constants import BLOCK_SHARED_BYTES_OPT_IN
from tileops_nvidia_h200.linear_attention.deltanet import chunk_fwd as deltanet_chunk_fwd
from tileops_nvidia_h200.linear_attention.deltanet.recurrent import (
    DeltaNetDecodeFP32Kernel,
    DeltaNetDecodeKernel,
    DeltaNetDecodeWarpKernel,
)


@pytest.mark.smoke
@pytest.mark.in_tree_kernels
def test_tune_true_reaches_the_sweep(monkeypatch) -> None:
    """A tune request on the op runs the shared delta-rule sweep for the recurrence it serves."""
    swept = []

    def sweep(kernel, **builders):
        swept.append(kernel)
        return dict(kernel.default_config)

    monkeypatch.setattr(deltanet_chunk_fwd, "tune_delta_rule_fwd", sweep)
    torch.manual_seed(42)
    # dim_k = 2 x chunk: the recurrence, not the state walk.
    workload = DeltaNetChunkwiseWorkload(1, 1, 128, 64, 64, 32, torch.bfloat16)
    op = DeltaNetChunkFwdOp(chunk_size=32)
    op.request_tune()
    check(workload, op, *workload.gen_inputs())

    assert swept == list(op.iter_kernels())


def _sm90_chunk_call(chunk_size: int, dim_k: int, dim_v: int, dtype: torch.dtype):
    """A chunk call on an SM90 device's facts."""
    (in_tree,) = Kernel.devices
    return DeltaNetChunkCall(
        arch=90,
        sm_count=132,
        smem_budget=BLOCK_SHARED_BYTES_OPT_IN[90],
        batch=1,
        heads=4,
        seq_len=256,
        chunk_size=chunk_size,
        dim_k=dim_k,
        dim_v=dim_v,
        dtype=dtype,
        device=torch.device(in_tree),
    )


@pytest.mark.smoke
@pytest.mark.in_tree_kernels
@pytest.mark.parametrize(
    "chunk_size, dim_k, dim_v, dtype",
    [
        (64, 256, 256, torch.bfloat16),
        (128, 32, 256, torch.bfloat16),
        (64, 32, 256, torch.float32),
    ],
)
def test_deltanet_bwd_refused_beyond_sm90_shared_memory(
    chunk_size: int, dim_k: int, dim_v: int, dtype: torch.dtype
) -> None:
    """Dispatch on SM90's device facts refuses these calls: where the gradient program of each
    chunk forms the partial du it still holds the chunk's attention tile, and what it holds
    there exceeds a block's shared memory."""
    call = _sm90_chunk_call(chunk_size, dim_k, dim_v, dtype)
    with pytest.raises(OpNotAvailableError, match="needs at least"):
        DeltaNetChunkBwdOp().key_for("deltanet_chunk_bwd", call)


@pytest.mark.smoke
@pytest.mark.in_tree_kernels
@pytest.mark.parametrize(
    "op_cls, name, chunk_size, dim_k, dim_v",
    [
        (DeltaNetChunkFwdOp, "deltanet_chunk_fwd", 40, 64, 64),
        (DeltaNetChunkFwdOp, "deltanet_chunk_fwd", 64, 24, 64),
        (DeltaNetChunkBwdOp, "deltanet_chunk_bwd", 64, 64, 24),
    ],
)
def test_deltanet_chunk_refuses_extents_no_matmul_tiles(
    op_cls, name, chunk_size, dim_k, dim_v
) -> None:
    """No launch builds a chunk_size or dim_k off the 16-row matmul tile, nor a backward that
    reduces a 16-bit dim_v off the 16-wide matmul step, so dispatch refuses them."""
    call = _sm90_chunk_call(chunk_size, dim_k, dim_v, torch.bfloat16)
    with pytest.raises(OpNotAvailableError, match="multiple of 16"):
        op_cls().key_for(name, call)


def _served_decode(workload: DeltaNetDecodeWorkload) -> DeltaNetRecurrentFwdOp:
    """The decode op after one call on *workload*'s inputs."""
    op = DeltaNetRecurrentFwdOp()
    op(*workload.gen_inputs())
    return op


# Decode calls whose kernel runs its own tuning loop: the kernel the op serves the call with,
# and the op after serving it once.
_DECODE_SWEEPS = [
    pytest.param(
        DeltaNetDecodeKernel,
        lambda: _served_decode(DeltaNetDecodeWorkload(1, 2, 64, 64, torch.bfloat16)),
        id="deltanet-decode",
    ),
    # The low-precision warp decode serves SM90; a second batch row keeps the column decode out.
    pytest.param(
        DeltaNetDecodeWarpKernel,
        lambda: _served_decode(DeltaNetDecodeWorkload(2, 2, 128, 128, torch.bfloat16)),
        marks=pytest.mark.sm90,
        id="deltanet-decode-warp",
    ),
    pytest.param(
        DeltaNetDecodeFP32Kernel,
        lambda: _served_decode(DeltaNetDecodeWorkload(1, 2, 64, 64, torch.float32)),
        id="deltanet-decode-fp32",
    ),
]


(
    test_a_linear_attention_sweep_keeps_the_lowest_busy_reading,
    test_a_linear_attention_sweep_fails_when_no_reading_can_be_taken,
) = sweep_tests(_DECODE_SWEEPS)

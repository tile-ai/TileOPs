"""The H200 kernels behind argreduce calls: selection, tuning and internals."""

import pytest
import torch

from tileops._ops.reduction import ArgmaxFwdOp, ArgminFwdOp
from tileops.contracts.reduction import ArgreduceCall
from tileops.validation.workloads.device import run_device

_OPS = {"argmax": ArgmaxFwdOp, "argmin": ArgminFwdOp}


@pytest.mark.smoke
@pytest.mark.in_tree_kernels
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_strided_stage_16bit_one_output_a_thread(dtype: torch.dtype) -> None:
    """One output a thread leaves no pair to scan, so a 16-bit call stages its tile; three axis
    positions leave the one staging step partial."""
    x = torch.randn(3, 8, 256, dtype=dtype, device=run_device())
    for op_kind, op_cls in _OPS.items():
        call = ArgreduceCall(
            shape=tuple(x.shape), axes=(0,), dtype=x.dtype, op_kind=op_kind, device=x.device
        )
        kernel = op_cls(dim=0).kernel_for("reduce", lambda call=call: call)
        kernel.init_config({"block_m": 256, "threads": 256})
        assert torch.equal(kernel(x), getattr(torch, op_kind)(x, 0))


@pytest.mark.smoke
@pytest.mark.in_tree_kernels
@pytest.mark.parametrize(
    "dtype, shape, config",
    [
        # Pairs scanned: a 16-byte vector's worth of outputs a thread, 128 threads.
        (torch.float16, (4, 128, 4096), {"block_m": 1024, "threads": 128}),
        (torch.bfloat16, (2, 4, 6), {"block_m": 1024, "threads": 128}),
        # No pairs (float32, or an odd stride), a 24-byte walk: 256 threads on every device.
        (torch.float32, (6, 128, 4096), {"block_m": 512, "threads": 256}),
        (torch.float16, (12, 129, 4095), {"block_m": 512, "threads": 256}),
    ],
)
def test_argreduce_strided_config(dtype: torch.dtype, shape: tuple, config: dict) -> None:
    call = ArgreduceCall(shape=shape, axes=(0,), dtype=dtype, device=run_device())
    assert ArgmaxFwdOp(dim=0).kernel_for("reduce", lambda: call).config == config


@pytest.mark.smoke
@pytest.mark.in_tree_kernels
@pytest.mark.parametrize(
    "arch, m, n, key",
    [
        (90, 7, 32000, "argreduce_cluster"),
        (90, 8, 32000, "argreduce"),  # an eighth cluster shares SMs
        (90, 4, 102400, "argreduce_cluster"),  # preferred over the split
        (90, 1, 2048 * 4096, "argreduce_split"),  # spans past the register budget
        (90, 4, 16384, "argreduce"),  # one block holds the row as whole vectors
        (90, 4, 4095, "argreduce"),  # a warp takes the row
        (80, 4, 102400, "argreduce_split"),  # no clusters
    ],
)
def test_argreduce_cluster_dispatch(arch: int, m: int, n: int, key: str) -> None:
    call = ArgreduceCall(
        shape=(m, n),
        axes=(1,),
        dtype=torch.bfloat16,
        arch=arch,
        sm_count=132,
        smem_budget=0,
        spread_clusters=7 if arch == 90 else 0,
        device=torch.device("cuda", 0),  # lint: device-literal allow: facts are stated
    )
    assert ArgmaxFwdOp(dim=-1).key_for("reduce", call) == key


@pytest.mark.sm90
@pytest.mark.smoke
@pytest.mark.in_tree_kernels
def test_argreduce_cluster_reads_the_device_spread() -> None:
    """The device's own spread_clusters is positive, so a few long rows take the cluster."""
    call = ArgreduceCall(shape=(4, 32000), axes=(1,), dtype=torch.bfloat16, device=run_device())
    assert call.spread_clusters > 0
    assert ArgmaxFwdOp(dim=-1).key_for("reduce", call) == "argreduce_cluster"

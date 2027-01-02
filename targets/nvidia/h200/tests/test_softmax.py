"""The H200 kernels behind softmax calls: selection, tuning and internals."""

import re

import pytest
import torch
import torch.nn.functional as F
from tilelang.jit.kernel import JITKernel

from tests.ops.softmax_helpers import scaled_rows, special_value_rows
from tests.run_device import requires_run_device
from tests.workload_test_base import check
from tileops._kernels.kernel_base import CompiledProgram
from tileops._ops.reduction.softmax import LogSoftmaxFwdOp, SoftmaxFwdOp
from tileops._utils import device_facts
from tileops.contracts.reduction import SoftmaxCall
from tileops.validation.workloads.device import run_device
from tileops.validation.workloads.numerics import compare_outputs
from tileops.validation.workloads.reduction import (
    LogSoftmaxCase,
    SoftmaxCase,
    softmax_verification,
)
from tileops_nvidia_h200.reduction.softmax_on_chip import SoftmaxClusterSplitKernel
from tileops_nvidia_h200.tiling import ALIGNMENT


@pytest.mark.smoke
@pytest.mark.sm90
@pytest.mark.in_tree_kernels
@pytest.mark.parametrize(
    "shape, dtype, special",
    [
        # 1002 vectors a CTA: the last vector of a thread's share is past the row in some
        # threads.
        pytest.param((4, 128256), torch.bfloat16, False, id="partial-vectors"),
        # Four-element vectors: 512 a CTA, four a thread.
        pytest.param((4, 32768), torch.float32, False, id="float32"),
        # Every thread holds whole vectors; special values fill rows, see the docstring.
        pytest.param((4, 102400), torch.float16, True, id="special-values"),
    ],
)
def test_few_long_rows_across_a_cluster(shape: tuple, dtype, special: bool) -> None:
    """A handful of long rows, each split across a 16-CTA cluster in registers, matches torch.

    In the special-value case the first two CTAs of row 0 hold only ``-inf`` and must
    contribute nothing, not the NaN of ``exp(-inf - -inf)``.
    """
    x = special_value_rows(shape, dtype) if special else scaled_rows(shape, dtype)
    op = SoftmaxFwdOp(dim=-1)
    compare_outputs(op(x), F.softmax(x, dim=-1), softmax_verification(dtype, logarithmic=False))
    served = {type(kernel).__name__ for kernel in op._entries_built("softmax").values()}
    assert served == {"SoftmaxClusterSplitKernel"}, served


@pytest.mark.sm90
@pytest.mark.in_tree_kernels
@pytest.mark.parametrize(
    "shape, dtype, cluster",
    [
        # Two 32 KB shares a row, on a grid of over 100 waves of resident CTAs.
        pytest.param((20480, 32768), torch.bfloat16, 2, id="two-shares", marks=pytest.mark.smoke),
        # Eight 16 KB shares a row.
        pytest.param((10240, 65536), torch.float16, 8, id="eight-shares", marks=pytest.mark.smoke),
        # Six 16 KB shares, a cluster whose width is not a power of two.
        pytest.param((13312, 49152), torch.float16, 6, id="six-shares", marks=pytest.mark.full),
        # 2**31 elements: the loads take an int64 offset.
        pytest.param(
            (32768, 65536), torch.bfloat16, 8, id="two-to-the-31", marks=pytest.mark.nightly
        ),
    ],
)
def test_long_rows_held_whole_across_a_cluster(shape: tuple, dtype, cluster: int) -> None:
    """Many 16-bit rows match torch, held whole in registers across a cluster.

    Beyond ``special_value_rows``: row 4 lies below -900, so only its own maximum keeps its
    terms from flushing to zero; row 5 lies near the type's largest finite value, where a
    bfloat16 maximum times log2(e) overflows fp32; row 6 is one zero among ``-inf``, a
    single-term sum the exponent bias must raise.
    """
    x = special_value_rows(shape, dtype)
    x[4] -= 1000
    x[5] += 0.9 * torch.finfo(dtype).max
    x[6] = float("-inf")
    x[6, 7] = 0
    normalize = SoftmaxFwdOp(dim=-1)
    compare_outputs(normalize(x), F.softmax(x, dim=-1), softmax_verification(dtype))
    (kernel,) = normalize.iter_kernels()
    assert isinstance(kernel, SoftmaxClusterSplitKernel), type(kernel).__name__
    assert kernel.cluster == cluster, kernel.cluster


@pytest.mark.sm90
@pytest.mark.in_tree_kernels
@pytest.mark.parametrize(
    "shape, dtype, special",
    [
        pytest.param(
            (4, 128256), torch.bfloat16, False, id="partial-vectors", marks=pytest.mark.smoke
        ),
        pytest.param(
            (4, 102400), torch.float16, True, id="special-values", marks=pytest.mark.smoke
        ),
        pytest.param((4, 32768), torch.float32, False, id="float32", marks=pytest.mark.smoke),
        pytest.param((256, 65536), torch.bfloat16, False, id="vocab-64k", marks=pytest.mark.full),
    ],
)
def test_log_softmax_across_a_cluster(shape: tuple, dtype, special: bool) -> None:
    """Long log_softmax rows split across an SM90 cluster match torch."""
    x = special_value_rows(shape, dtype) if special else scaled_rows(shape, dtype)
    if special:
        # Keep the -inf-only warps at the start of the row. The dominant fp16
        # maximum in its finite tail has log probability zero.
        x[0, -1] = 63872
    if dtype == torch.float32:
        # The small tail contributes about 1.2e-6 to log(sum(exp(x - max))).
        x[0] = 0
        x[0, 0] = 24
    op = LogSoftmaxFwdOp(dim=-1)
    y = op(x)
    expected = F.log_softmax(x, dim=-1)
    compare_outputs(y, expected, softmax_verification(dtype, logarithmic=True))
    if dtype == torch.float32:
        torch.testing.assert_close(y[0, 0], expected[0, 0], rtol=0, atol=2e-7)
    served = {type(kernel).__name__ for kernel in op._entries_built("softmax").values()}
    assert served == {"SoftmaxClusterSplitKernel"}, served


@pytest.mark.sm90
@pytest.mark.smoke
@pytest.mark.parametrize(
    "op_kind, shape, dtype, out_dtype",
    [
        # A row of four and a half shares.
        pytest.param("softmax", (20480, 36864), torch.bfloat16, torch.bfloat16, id="part-share"),
        # Sixteen shares, past the portable cluster.
        pytest.param("softmax", (10240, 131072), torch.float16, torch.float16, id="sixteen-shares"),
    ],
)
def test_cluster_split_refuses_rows_it_does_not_hold(op_kind, shape, dtype, out_dtype) -> None:
    """SoftmaxClusterSplitKernel refuses calls outside both of its plans."""
    call = SoftmaxCall(
        device=run_device(),
        shape=shape,
        axis=1,
        op_kind=op_kind,
        dtype=dtype,
        out_dtype=out_dtype,
    )
    assert SoftmaxClusterSplitKernel.refusal(call) is not None


# The L2 policy of Softmax's input-row loads (``keeps_input_rows``): evict-last where a kernel
# reads each input row once into one CTA's registers and writes an output row for it, on an
# input past L2; the default load on an input within L2. The inputs past L2 take 128 MB, past
# the L2 of any supported device.


def _launched_sources(monkeypatch) -> list:
    """The CUDA source of every program launched or built from here on."""
    sources = []
    call, build = JITKernel.__call__, CompiledProgram.__init__

    def launched(self, *args, **kwargs):
        sources.append(self.get_kernel_source())
        return call(self, *args, **kwargs)

    def built(self, jit):
        sources.append(jit.get_kernel_source())
        build(self, jit)

    monkeypatch.setattr(JITKernel, "__call__", launched)
    monkeypatch.setattr(CompiledProgram, "__init__", built)
    return sources


def _run_and_capture(monkeypatch, shape, dtype, kernel) -> list:
    """The CUDA sources of the programs Softmax runs on *shape*, which must be *kernel*'s;
    the output is checked against the reference."""
    sources = _launched_sources(monkeypatch)
    workload = SoftmaxCase(shape, dtype)
    op = SoftmaxFwdOp(dim=-1)
    check(workload, op, *workload.gen_inputs())
    assert [type(k).__name__ for k in op.iter_kernels()] == [kernel]
    assert sources
    return sources


@pytest.mark.smoke
@pytest.mark.in_tree_kernels
@pytest.mark.parametrize(
    "shape, dtype, kernel",
    [
        pytest.param((131072, 512), torch.float16, "SoftmaxWarpRowsKernel", id="warp-rows"),
        pytest.param((32768, 2048), torch.bfloat16, "SoftmaxKernel", id="held-row"),
    ],
)
def test_softmax_rows_past_l2_load_evict_last(monkeypatch, shape, dtype, kernel) -> None:
    """Every 16-byte input-row load, on an input past L2, is evict-last in L2."""
    for source in _run_and_capture(monkeypatch, shape, dtype, kernel):
        reads = [line for line in source.splitlines() if re.search(r"\bx\[|\(x \+ ", line)]
        assert reads
        assert all("tileops::load16_evict_last(" in line for line in reads)


@pytest.mark.smoke
@pytest.mark.in_tree_kernels
@pytest.mark.parametrize(
    "shape, dtype, kernel",
    [
        pytest.param((1024, 512), torch.float16, "SoftmaxWarpRowsKernel", id="warp-rows"),
        pytest.param((1024, 2048), torch.bfloat16, "SoftmaxKernel", id="held-row"),
    ],
)
def test_softmax_rows_within_l2_keep_the_default_load(monkeypatch, shape, dtype, kernel) -> None:
    """On an input within L2, the input rows load without an L2 eviction hint."""
    assert not any(
        "evict_last" in source for source in _run_and_capture(monkeypatch, shape, dtype, kernel)
    )


@pytest.mark.smoke
@requires_run_device
@pytest.mark.in_tree_kernels
def test_log_softmax_widest_one_tile_row() -> None:
    """The widest fp32 row shared memory holds, at rows enough to fill the grid, where a one
    tile log_softmax would stage it beside the scratch of its reductions."""
    n = device_facts().smem_budget // 4 // ALIGNMENT * ALIGNMENT
    x = torch.randn(2 * device_facts().sm_count, n, dtype=torch.float32, device=run_device())
    check(LogSoftmaxCase(x.shape, x.dtype), LogSoftmaxFwdOp(dim=-1), x)

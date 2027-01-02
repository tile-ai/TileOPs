import pytest
import torch

from tests.ops.masked_scatter_helpers import MASKED_SCATTER_CASES
from tests.workload_test_base import check
from tileops.indexing import MaskedScatterFwdOp
from tileops.validation.workloads.device import run_device
from tileops.validation.workloads.indexing import MaskedScatterWorkload
from tileops.validation.workloads.workload_base import manifest_call


@pytest.mark.parametrize("A, M, R, dtype", MASKED_SCATTER_CASES)
def test_masked_scatter(A, M, R, dtype) -> None:
    call = manifest_call("MaskedScatterFwdOp", {"T": dtype}, A=A, M=M, R=R)
    op = MaskedScatterFwdOp(**call.arguments())
    workload = MaskedScatterWorkload(call)
    check(workload, op, *workload.gen_inputs())


@pytest.mark.smoke
def test_masked_scatter_counts_nonzero_mask_bytes() -> None:
    """A bool stored as a byte other than 1 counts once, as torch reads a row mask."""
    # Two float32 rows a block: the blocks past the first read 16-byte chunks of mask bytes.
    pattern = torch.tensor([2, 1, 0, 3], dtype=torch.uint8, device=run_device())
    bytes_ = pattern.repeat(10)
    call = manifest_call(
        "MaskedScatterFwdOp", {"T": "float32"}, A=[40, 4096], M=[40, 1], R=[30, 4096]
    )
    workload = MaskedScatterWorkload(call)
    input, _, source = workload.gen_inputs()
    check(workload, MaskedScatterFwdOp(), input, bytes_.view(torch.bool).view(40, 1), source)

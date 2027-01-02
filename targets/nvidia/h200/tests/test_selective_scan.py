"""The H200 kernels behind selective_scan calls: selection, tuning and internals."""

import pytest

from tileops.contracts.mamba import SelectiveScanCall
from tileops.mamba import SelectiveScanFwdOp
from tileops.validation.workloads.device import run_device


@pytest.mark.smoke
@pytest.mark.in_tree_kernels
@pytest.mark.parametrize("seqlen, key", [(48, "selective_scan_step"), (49, "selective_scan_chunk")])
def test_selective_scan_dispatch_range(seqlen, key) -> None:
    """The step kernel serves sequences up to its length; the chunk kernel serves the rest."""
    call = SelectiveScanCall(dim=64, seqlen=seqlen, dstate=16, groups=1, device=run_device())
    assert SelectiveScanFwdOp().key_for("selective_scan", call) == key

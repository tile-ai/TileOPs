"""The H200 kernels behind fp8_lightning_index_query calls: selection, tuning and internals."""

import pytest

from tileops.attention import FP8LightningIndexQueryFwdOp
from tileops.backend import OpNotAvailableError
from tileops.contracts.attention import FP8LightningIndexQueryCall
from tileops.validation.workloads.device import run_device


@pytest.mark.smoke
@pytest.mark.in_tree_kernels
def test_fp8_lightning_index_query_refuses_rows_past_512() -> None:
    """A head row past 512 columns is past what a lane quad's registers hold."""
    call = FP8LightningIndexQueryCall(heads=1, head_dim=1024, rotary_half=32, device=run_device())
    with pytest.raises(OpNotAvailableError, match="32 to 512"):
        FP8LightningIndexQueryFwdOp().key_for("fp8_lightning_index_query", call)

"""The H200 kernels behind mla_paged calls: selection, tuning and internals."""

import pytest
import torch

from tests.ops.mla_paged_helpers import mla_paged_workload
from tests.workload_test_base import check
from tileops.attention import MLAPagedFwdOp
from tileops.backend import BUILTIN

BF16, FP16, FP8 = torch.bfloat16, torch.float16, torch.float8_e4m3fn


@pytest.mark.in_tree_kernels
@pytest.mark.sm90
@pytest.mark.parametrize(
    "lens,page_size,schedule,split",
    [
        # 34 requests of two 64-row blocks fill the SMs: one run a request.
        pytest.param(
            [130] * 34,
            64,
            "MLAPagedSeesawKernel",
            False,
            marks=pytest.mark.smoke,
            id="seesaw-whole",
        ),
        pytest.param([50, 13], 7, "MLAPagedFwdKernel", False, marks=pytest.mark.smoke, id="gather"),
        # Three requests leave the SMs mostly idle: their tiles are cut into runs. The same
        # workload runs as test_mla_paged_attends_each_request[bf16-ragged].
        pytest.param(
            [300, 64, 1],
            64,
            "MLAPagedSeesawKernel",
            True,
            marks=pytest.mark.full,
            id="seesaw-split",
        ),
    ],
)
def test_mla_paged_takes_its_schedule_on_sm90(lens, page_size, schedule, split):
    """A 512 + 64 latent on pages of 64 rows takes the seesaw, other pages the gathering
    kernel; the seesaw cuts runs only while blocks are short of the SMs."""
    workload = mla_paged_workload(128, 1, lens, page_size, BF16)
    inputs = workload.gen_inputs()
    op = MLAPagedFwdOp(512, is_causal=True, target=BUILTIN)
    check(workload, op, *inputs)
    (kernel,) = op._entries_built("mla_paged").values()
    assert type(kernel).__name__ == schedule
    if schedule == "MLAPagedSeesawKernel":
        assert (kernel.num_splits(len(lens), inputs[2].shape[1]) > 1) == split

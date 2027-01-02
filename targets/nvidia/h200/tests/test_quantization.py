"""The H200 kernels behind quantization calls: selection, tuning and internals."""

import pytest
import torch

from tests.ops.quantization_helpers import int4_special_groups
from tests.workload_test_base import check
from tileops.quantization import (
    INT4QuantPerGroupFwdOp,
)
from tileops.validation.workloads.quantization.quantize import (
    INT4QuantPerGroupWorkload,
)


@pytest.mark.smoke
@pytest.mark.sm90
@pytest.mark.in_tree_kernels
def test_int4_group64_packed_words_preserve_rounding_and_nibble_order() -> None:
    from tileops.backend import BUILTIN

    workload = INT4QuantPerGroupWorkload(512, 4096, torch.float16, 64)
    (w,) = workload.gen_inputs()
    op = INT4QuantPerGroupFwdOp(64, target=BUILTIN)
    check(workload, op, int4_special_groups(w))
    (kernel,) = op.iter_kernels()
    assert kernel.pack_intrinsic

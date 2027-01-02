"""The H200 kernels behind mla_dense_decode calls: selection, tuning and internals."""

import pytest
import torch

from tests.workload_test_base import check
from tileops.attention import MLADenseDecodeFwdOp
from tileops.backend import BUILTIN
from tileops.validation.workloads.attention.mla import MLADecodeWorkload


@pytest.mark.in_tree_kernels
@pytest.mark.sm90
@pytest.mark.parametrize(
    "batch, heads, seq_len_kv, dtype, splits",
    [
        # Two requests of two head blocks leave the SMs mostly idle: runs of two tiles.
        pytest.param(2, 128, 1000, torch.float16, 8, marks=pytest.mark.smoke, id="split"),
        # One head block a request, which no other block shares tiles with: no L2 prefetch.
        pytest.param(2, 64, 1000, torch.bfloat16, 8, marks=pytest.mark.smoke, id="one-head-block"),
        # Nine tiles in four runs of three: the last run starts past the cache end.
        pytest.param(2, 128, 520, torch.float16, 4, marks=pytest.mark.full, id="empty-run"),
        # 68 blocks fill a wave: one run a request.
        pytest.param(34, 128, 130, torch.bfloat16, 1, marks=pytest.mark.full, id="whole"),
    ],
)
def test_mla_decode_takes_the_seesaw_on_sm90(batch, heads, seq_len_kv, dtype, splits) -> None:
    """A 512 + 64 latent takes the seesaw, which cuts runs only while blocks are short of
    the SMs."""
    workload = MLADecodeWorkload(batch, heads, 1, seq_len_kv, 512, 64, dtype)
    op = MLADenseDecodeFwdOp(target=BUILTIN)
    check(workload, op, *workload.gen_inputs())
    (kernel,) = op._entries_built("mla_decode_kernel").values()
    assert type(kernel).__name__ == "MLADecodeSeesawKernel"
    assert kernel.num_splits(batch, seq_len_kv) == splits


@pytest.mark.in_tree_kernels
@pytest.mark.sm90
@pytest.mark.smoke
def test_mla_decode_weighs_splits_by_float32_log_sum_exps() -> None:
    """The split combine weighs each split by its log-sum-exp; one rounded to bf16 misweighs
    splits whose outputs differ."""
    batch, heads, seq_len_kv, dim = 2, 128, 4096, 256
    workload = MLADecodeWorkload(batch, heads, 1, seq_len_kv, dim, 64, torch.bfloat16)
    q, q_pe, kv, k_pe = workload.gen_inputs()
    # The upper value columns are +1 in the first half of the cache and -1 in the second,
    # so the two splits' partial outputs differ there; zeroed query columns keep the scores.
    q[..., dim // 2 :] = 0
    kv[:, : seq_len_kv // 2, :, dim // 2 :] = 1.0
    kv[:, seq_len_kv // 2 :, :, dim // 2 :] = -1.0
    op = MLADenseDecodeFwdOp(target=BUILTIN)
    check(workload, op, q, q_pe, kv, k_pe)
    (kernel,) = op._entries_built("mla_decode_kernel").values()
    assert type(kernel).__name__ == "MLADecodeWSKernel"
    assert kernel.config["num_split"] > 1

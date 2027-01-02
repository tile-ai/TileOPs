"""The H200 kernels behind dsa_decode calls: selection, tuning and internals."""

import pytest

from tests.workload_test_base import check, op_preferring
from tileops._utils import device_facts
from tileops.attention import DSADenseFwdOp
from tileops.backend import OpNotAvailableError
from tileops.validation.workloads.attention.dsa import DSADecodeWorkload
from tileops_nvidia_h200.attention.dsa.decode import DSADecodeBasicKernel, DSADecodeKernel
from tileops_nvidia_h200.attention.dsa.decode_ws import DSADecodeWSKernel


@pytest.mark.sm89
@pytest.mark.smoke
@pytest.mark.in_tree_kernels
def test_dsa_decode_refuses_what_99_kb_cannot_hold() -> None:
    """SM89 has no WGMMA and gives a block 99 KB of opt-in shared memory, too little for a
    head dim 2048 query tile, so the op refuses it before anything is built."""
    workload = DSADecodeWorkload(1, 16, 1, 2048, 2048, 64, 128, 1, 1, 2048)
    op = DSADenseFwdOp(64, 1, 2048)
    with pytest.raises(ValueError, match="bytes of shared memory per block"):
        op(*workload.gen_inputs())
    for interface in DSADenseFwdOp.interfaces:
        assert not op._entries_built(interface)


@pytest.mark.in_tree_kernels
@pytest.mark.parametrize(
    "kernel", [DSADecodeWSKernel, DSADecodeKernel, DSADecodeBasicKernel], ids=lambda k: k.__name__
)
@pytest.mark.parametrize(
    "row",
    [
        pytest.param("no-valid-index", marks=pytest.mark.smoke),
        pytest.param("very-negative-score", marks=pytest.mark.full),
    ],
)
def test_dsa_decode_row_normalization(kernel, row) -> None:
    """Every kernel zeroes a row with no valid key and normalizes a very negative score."""
    if device_facts().arch not in kernel.supported_archs:
        pytest.skip(f"{kernel.__name__} does not run on this device")

    class Pinned(kernel):
        general = False
        preferred_over = frozenset(DSADenseFwdOp.kernel_types)

    seq_len, seq_len_kv, q_start = 8, 512, 512
    # The one valid score of each row is 576 * 4096 * -4096, about -9.7e9.
    sm_scale = 1e-10 if row == "very-negative-score" else None
    op = op_preferring(
        DSADenseFwdOp, "dsa_decode_pinned", Pinned, 64, 1, q_start, sm_scale=sm_scale
    )
    workload = DSADecodeWorkload(
        1, 64, seq_len, seq_len_kv, 512, 64, 128, 1, 1, q_start, sm_scale=sm_scale
    )
    q, kv, indices = workload.gen_inputs()
    if row == "no-valid-index":
        indices[:, ::2] = seq_len_kv
    else:
        q.fill_(4096)
        kv[:, 0] = -4096
        indices.fill_(seq_len_kv)
        indices[..., 0] = 0
    check(workload, op, q, kv, indices)
    assert isinstance(next(op.iter_kernels()), Pinned)
    if row == "no-valid-index":
        assert op(q, kv, indices)[:, ::2].eq(0).all()


@pytest.mark.sm90
@pytest.mark.smoke
@pytest.mark.in_tree_kernels
def test_dsa_decode_refuses_index_only_selection_off_dim_512() -> None:
    """Only the SM90 kernel for value dim 512 serves is_causal false; the others need the
    causal mask, so the op refuses a dim-256 call before anything is built."""
    workload = DSADecodeWorkload(1, 64, 1, 256, 256, 64, 128, 1, 1, 0, is_causal=False)
    op = DSADenseFwdOp(64, 1, 0, is_causal=False)
    with pytest.raises(OpNotAvailableError, match="requires dim 512.*requires the causal mask"):
        op(*workload.gen_inputs())
    for interface in DSADenseFwdOp.interfaces:
        assert not op._entries_built(interface)

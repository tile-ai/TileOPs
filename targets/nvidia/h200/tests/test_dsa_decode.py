"""The H200 kernels behind dsa_decode calls: selection, tuning and internals."""

from unittest import mock

import pytest
import torch

from tests.workload_test_base import check, op_preferring
from tileops._utils import device_facts
from tileops.attention import DSADenseFwdOp
from tileops.backend import OpNotAvailableError
from tileops.validation.workloads.attention.dsa import DSADecodeWorkload
from tileops.validation.workloads.device import run_device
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
@pytest.mark.parametrize(
    ("dim", "topk", "reason"),
    [
        pytest.param(256, 128, "requires dim 512", id="dim-256"),
        pytest.param(512, 1 << 30, "requires fewer than 1073741824 indices", id="2^30-indices"),
    ],
)
def test_dsa_decode_refuses_index_only_selection(dim, topk, reason) -> None:
    """Only the SM90 kernel for value dim 512 and fewer than 2^30 indices serves is_causal
    false; the others need the causal mask, so the op refuses any other call before anything is
    built."""
    op = DSADenseFwdOp(64, 1, 0, is_causal=False)
    q = torch.zeros(1, 1, 64, dim + 64, dtype=torch.bfloat16, device=run_device())
    indices = torch.zeros(1, 1, 1, 1, dtype=torch.int32, device=run_device())
    with pytest.raises(OpNotAvailableError, match=f"{reason}.*requires the causal mask"):
        op(q, q[:, :, :1], indices.expand(1, 1, 1, topk))
    for interface in DSADenseFwdOp.interfaces:
        assert not op._entries_built(interface)


@pytest.mark.in_tree_kernels
@pytest.mark.sm90
@pytest.mark.parametrize(
    ("heads", "heads_kv", "dim_tail", "topk", "is_causal", "spreads", "programs"),
    [
        pytest.param(128, 2, 64, 190, True, 1, 3, marks=pytest.mark.smoke, id="causal-groups-tail"),
        pytest.param(64, 1, 0, 384, False, 5, 7, marks=pytest.mark.full, id="six-blocks"),
    ],
)
def test_dsa_decode_builds_a_program_per_configuration(
    monkeypatch: pytest.MonkeyPatch, heads, heads_kv, dim_tail, topk, is_causal, spreads, programs
) -> None:
    """At a batch of 1, calls of any row and key count build one program per way their rows
    spread over the SMs; a larger batch also builds one per row and key count. Each call's result
    is its own. Six blocks a row go to six CTAs a row, then three, a pair and one, then a CTA an
    SM; a key tail keeps a CTA a row. The row counts cover one row, both sides of every change of
    spread, one past the SM count, and two batches of several rows."""
    sms = device_facts().sm_count
    items = heads // 64

    def spread(rows: int) -> tuple:
        split = DSADecodeWSKernel.split_for(rows * items, topk, dim_tail, sms)
        return split, split == 1 and DSADecodeWSKernel.persists(rows * items, dim_tail, sms)

    edges = [m for m in range(1, 2 * sms) if spread(m) != spread(m + 1)]
    assert len(edges) == spreads - 1
    calls = [(1, m) for edge in edges for m in (edge + 1, edge)]
    compile_program = mock.Mock(side_effect=DSADecodeWSKernel._compile)
    monkeypatch.setattr(DSADecodeWSKernel, "_compile", lambda *args: compile_program(*args))
    op = DSADenseFwdOp(dim_tail, 1, topk // 2, is_causal=is_causal)
    generator = torch.Generator().manual_seed(0)
    for batch, rows in [*calls, (1, 1), (1, 2 * sms), (3, 5), (2, sms - 1)]:
        kv = 400 + rows
        workload = DSADecodeWorkload(
            batch,
            heads,
            rows,
            kv,
            512,
            dim_tail,
            topk,
            1,
            heads_kv,
            topk // 2,
            is_causal=is_causal,
            dtype=torch.bfloat16,
        )
        q, keys, _ = workload.gen_inputs()
        keys_first = torch.rand(batch, rows, heads_kv, kv, generator=generator).argsort(-1)
        indices = keys_first[..., :topk]
        live = torch.randint(0, topk + 1, (batch, rows, heads_kv, 1), generator=generator)
        indices[torch.arange(topk) >= live] = kv if is_causal else -1
        check(workload, op, q, keys, indices.to(q.device, torch.int32))
    assert compile_program.call_count == programs

import re

import pytest
import torch

from tests.cuda_graph_contract import CapturedGraph
from tests.workload_test_base import FixtureBase, check
from tileops.attention import FP8LightningIndexerFwdOp
from workloads.attention.fp8_lightning_indexer import FP8LightningIndexerWorkload
from workloads.device import run_device


@pytest.mark.smoke
@pytest.mark.sm90
def test_indexer_preserves_small_normal_weights() -> None:
    workload = FP8LightningIndexerWorkload(1, 8, 64, 128, 128, 1)
    check(workload, FP8LightningIndexerFwdOp(), *workload.gen_weight_boundary_inputs())


@pytest.mark.smoke
@pytest.mark.sm90
def test_indexer_keeps_large_finite_head_sums() -> None:
    """A head sum of 2^127 before a key scale of 2^-10 stays finite: 2^117."""
    workload = FP8LightningIndexerWorkload(1, 8, 64, 128, 128, 1)
    q, k, weights, starts, ends, scales = workload.gen_weight_boundary_inputs()
    q.fill_(1)
    k.fill_(1)
    weights.zero_()
    weights[:, 0] = 2.0**120
    scales.fill_(2.0**-10)
    check(workload, FP8LightningIndexerFwdOp(), q, k, weights, starts, ends, scales)


@pytest.mark.smoke
@pytest.mark.sm90
def test_indexer_partial_wave_empty_windows_without_clean_logits() -> None:
    """In the partial-wave launch, blocks whose rows all have empty or inverted windows score
    nothing, and windows reaching the last, partial key tile score it; with
    ``clean_logits=False`` the logits inside every window match the clean call."""
    workload = FP8LightningIndexerWorkload(1, 2050, 64, 128, 32772, 1, True)
    index_q, index_k, weights, ks, ke = workload.gen_inputs()
    ks, ke = ks.clone(), ke.clone()
    # Queries below 468 are the split wave's blocks on any SM90 part.
    ke[:64] = ks[:64]  # whole blocks score nothing
    ks[64:128], ke[64:128] = ke[64:128] + 7, ks[64:128]  # inverted
    ks[128:256], ke[128:256] = 0, 32772  # every key, the partial last tile included
    ks[256:384], ke[256:384] = 32772 - 100, 32772  # only the last two tiles
    inputs = (index_q, index_k, weights, ks, ke)
    clean_op = FP8LightningIndexerFwdOp(clean_logits=True)
    check(workload, clean_op, *inputs)
    clean = clean_op(*inputs)
    raw = FP8LightningIndexerFwdOp(clean_logits=False)(*inputs)
    live = torch.isfinite(clean)
    assert live.any()
    assert torch.equal(raw[live], clean[live])


class FP8LightningIndexerFixture(FixtureBase):
    PARAMS = [
        (
            "batch, seq_len, heads, index_dim, seq_len_kv, kv_group, clean_logits, tune",
            [
                pytest.param(1, 4096, 32, 64, 8192, 1, True, False, marks=pytest.mark.smoke),
                # The SM90 warp-specialized kernel's other instance: four queries of 64 heads
                # of dim 128 a block, where 32 heads of dim 64 take eight. Smoke checks it
                # through the window tests below.
                pytest.param(1, 2048, 64, 128, 4096, 1, True, False, marks=pytest.mark.full),
                # Two batches, a partial last query block and key tile; the 65 blocks of eight
                # queries fall short of any SM90 part's multiprocessors, so each block's keys
                # split over several CTAs.
                pytest.param(2, 514, 32, 64, 2052, 1, True, False, marks=pytest.mark.full),
                # 513 blocks of four queries, the last one partial, leave a partial last wave on
                # every SM90 part; 1025 key tiles, the last one partial, split that wave's blocks
                # into 16 pieces.
                pytest.param(1, 2050, 64, 128, 65540, 1, True, False, marks=pytest.mark.full),
                pytest.param(1, 4096, 32, 64, 8192, 1, True, True, marks=pytest.mark.full),
                # On 99 KB of shared memory these take two queries a block and one; at dim 512
                # only one fits, so tuning has to offer it.
                pytest.param(1, 1024, 128, 256, 2048, 1, True, False, marks=pytest.mark.full),
                pytest.param(1, 1024, 128, 256, 2048, 2, True, False, marks=pytest.mark.full),
                pytest.param(1, 1024, 128, 512, 2048, 1, True, True, marks=pytest.mark.nightly),
            ],
        ),
    ]


@FP8LightningIndexerFixture
def test_indexer(
    batch: int,
    seq_len: int,
    heads: int,
    index_dim: int,
    seq_len_kv: int,
    kv_group: int,
    clean_logits: bool,
    tune: bool,
) -> None:
    workload = FP8LightningIndexerWorkload(
        batch, seq_len, heads, index_dim, seq_len_kv, kv_group, clean_logits
    )
    op = FP8LightningIndexerFwdOp(clean_logits=clean_logits)
    if tune:
        op.request_tune()
    check(workload, op, *workload.gen_inputs())


@pytest.mark.smoke
def test_indexer_rejects_bf16_inputs_with_external_scale() -> None:
    op = FP8LightningIndexerFwdOp()
    batch, seq_len, heads, index_dim, seq_len_kv, kv_group = 1, 8, 4, 16, 16, 1
    index_q = torch.randn(
        batch, seq_len, heads, index_dim, device=run_device(), dtype=torch.bfloat16
    )
    index_k = torch.randn(
        batch, seq_len_kv, kv_group, index_dim, device=run_device(), dtype=torch.bfloat16
    )
    weights = torch.randn(seq_len, heads, device=run_device(), dtype=torch.float32)
    starts = torch.zeros(seq_len, device=run_device(), dtype=torch.int32)
    ends = torch.full((seq_len,), seq_len_kv, device=run_device(), dtype=torch.int32)
    index_k_scale = torch.ones(
        batch, seq_len_kv, kv_group, device=run_device(), dtype=torch.float32
    )

    with pytest.raises(ValueError, match="float8_e4m3fn"):
        op(index_q, index_k, weights, starts, ends, index_k_scale)


@pytest.mark.smoke
def test_indexer_without_clean_logits_matches_inside_windows() -> None:
    """Without ``clean_logits`` the kernel skips the -inf fill and the per-key window mask; the
    logits inside every window are still the clean call's, which match the reference."""
    workload = FP8LightningIndexerWorkload(1, 2048, 64, 128, 4096, 1, True)
    inputs = workload.gen_inputs()
    clean_op = FP8LightningIndexerFwdOp(clean_logits=True)
    check(workload, clean_op, *inputs)
    clean = clean_op(*inputs)
    raw = FP8LightningIndexerFwdOp(clean_logits=False)(*inputs)
    live = torch.isfinite(clean)
    assert live.any()
    assert torch.equal(raw[live], clean[live])


@pytest.mark.smoke
def test_indexer_empty_and_inverted_windows() -> None:
    """Rows whose window is empty, inverted or starts at the end of the keys hold -inf
    everywhere, and a block mixing them with live rows still scores the live ones."""
    workload = FP8LightningIndexerWorkload(1, 2048, 64, 128, 4096, 1, True)
    index_q, index_k, weights, ks, ke = workload.gen_inputs()
    ks, ke = ks.clone(), ke.clone()
    ke[1::4] = ks[1::4]  # empty
    ks[2::4], ke[2::4] = ke[2::4] + 7, ks[2::4]  # inverted
    ks[3::8] = 4096  # starts at the end of the keys
    check(workload, FP8LightningIndexerFwdOp(), index_q, index_k, weights, ks, ke)


@pytest.mark.sm90
@pytest.mark.parametrize(
    "queries, keys, heads, index_dim, groups",
    [
        pytest.param(8, 128, 64, 128, 1, marks=pytest.mark.smoke, id="warp-specialized"),
        # Eight queries of 32 heads a block: one FFMA chain a head sum, where 64 heads take two.
        pytest.param(64, 512, 32, 64, 1, marks=pytest.mark.full, id="eight-queries"),
        pytest.param(8, 128, 64, 128, 2, marks=pytest.mark.full, id="two-groups"),
        pytest.param(532, 32768, 64, 128, 1, marks=pytest.mark.full, id="partial-wave"),
    ],
)
def test_indexer_signed_external_key_scales(queries, keys, heads, index_dim, groups) -> None:
    """Random keys whose scales take random signs: each key row's scores take its own sign, in
    both row halves of a thread's accumulators."""
    workload = FP8LightningIndexerWorkload(1, queries, heads, index_dim, keys, groups)
    q, k, weights, starts, ends, scales = workload.gen_weight_boundary_inputs()
    q = torch.randn(q.shape, device=q.device).to(q.dtype)
    k = torch.randn(k.shape, device=k.device).to(k.dtype)
    weights = torch.randn(weights.shape, device=weights.device)
    scales = torch.randn(scales.shape, device=scales.device) / 448.0
    check(workload, FP8LightningIndexerFwdOp(), q, k, weights, starts, ends, scales)


@pytest.mark.smoke
@pytest.mark.in_tree_kernels
@pytest.mark.sm90
def test_indexer_loads_windows_and_weights_unguarded() -> None:
    """The warp-specialized program builds without TileLang's bounds check, whose clamped
    window and weight indices need none: no window bound or head weight is loaded into a
    variable of its own under a bounds test, the form the check lowers such a load to. One
    query, whose block's keys split over many CTAs."""
    workload = FP8LightningIndexerWorkload(1, 1, 64, 128, 16384, 1)
    op = FP8LightningIndexerFwdOp()
    check(workload, op, *workload.gen_weight_boundary_inputs())
    (kernel,) = op._entries_built("fp8_lightning_indexer").values()
    source = kernel.program(kernel._compile).get_kernel_source()
    assert "CuSeqLenKS[" in source and "Weights[" in source
    assert not re.search(r"=\s*(CuSeqLenKS|CuSeqLenKE|Weights)\[", source)


@pytest.mark.in_tree_kernels
@pytest.mark.sm90
@pytest.mark.parametrize(
    "groups",
    [
        pytest.param(1, marks=pytest.mark.smoke, id="single-group"),
        pytest.param(2, marks=pytest.mark.full, id="two-groups"),
    ],
)
def test_indexer_assumes_nonnegative_external_scales(groups) -> None:
    from tileops.backend import BUILTIN

    workload = FP8LightningIndexerWorkload(1, 8, 64, 128, 128, groups)
    q, k, weights, starts, ends, scales = workload.gen_weight_boundary_inputs()
    q.fill_(1)
    k.fill_(1)
    weights.fill_(1)
    scales.fill_(0.5)
    scales[:, 1::2] = 0
    op = FP8LightningIndexerFwdOp(assume_nonnegative_scale=True, target=BUILTIN)
    check(workload, op, q, k, weights, starts, ends, scales)


@pytest.mark.sm90
@pytest.mark.cuda_graph(op="FP8LightningIndexerFwdOp")
@pytest.mark.parametrize(
    "seq_len_kv",
    [
        pytest.param(4096 // 4, marks=pytest.mark.smoke, id="deepseek-v4-flash-indexer"),
        pytest.param(4128 // 4, marks=pytest.mark.full, id="deepseek-v4-flash-indexer-4128"),
    ],
)
def test_indexer_graph_replay(seq_len_kv: int) -> None:
    """DeepSeek-V4-Flash's decode-step indexer logits of one query over the ratio-4 entries of
    max_seq_len 4096 and 4128, without the -inf fill and with nonnegative key scales, replayed
    at a window end halfway and at the last entry; only the window's logits are compared. The
    replays hold the window start, 0 in every decode step."""
    workload = FP8LightningIndexerWorkload(1, 1, 64, 128, seq_len_kv, 1, False)
    op = FP8LightningIndexerFwdOp(clean_logits=False, assume_nonnegative_scale=True)
    device = run_device()

    def draw(end: int) -> tuple[torch.Tensor, ...]:
        q = torch.randn(1, 1, 64, 128, device=device).to(torch.float8_e4m3fn)
        k = torch.randn(1, seq_len_kv, 1, 128, device=device).to(torch.float8_e4m3fn)
        weights = torch.randn(1, 64, device=device)
        starts = torch.zeros(1, dtype=torch.int32, device=device)
        ends = torch.full((1,), end, dtype=torch.int32, device=device)
        scales = torch.rand(1, seq_len_kv, 1, device=device) / 448.0
        return q, k, weights, starts, ends, scales

    inputs = draw(1)
    graph = CapturedGraph((op, inputs))
    for end in (seq_len_kv // 2, seq_len_kv):
        fresh = draw(end)
        graph.renew(fresh)
        graph.replay(held=[inputs[3]])
        graph.outputs[0][:, :, end:] = float("-inf")
        check(workload, op, *fresh, runs=lambda *args, **kwargs: graph.outputs[0])

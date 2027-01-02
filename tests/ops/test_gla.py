"""Tests for the GLA ops: chunkwise forward and backward, inference, decode."""

import itertools

import pytest
import torch
from fla.ops.gla import chunk_gla, fused_recurrent_gla

from tests.workload_test_base import FixtureBase, check
from tileops.backend import TensorSpec
from tileops.backend import _registry as registry
from tileops.linear_attention import GLAChunkBwdOp, GLAChunkFwdOp, GLAFwdOp, GLARecurrentFwdOp
from tileops.validation.workloads.device import run_device, run_device_is_cuda
from tileops.validation.workloads.linear_attention.gla import (
    GLAChunkwiseCall,
    GLADecodeWorkload,
    GLAFwdWorkload,
    chunkwise_verification,
    decode_verification,
    gla_autograd_bwd_torch,
    gla_decode_torch,
    gla_fwd_chunked_torch,
    gla_fwd_recurrent_torch,
    gla_recurrent_bwd_torch,
    inference_verification,
)
from tileops.validation.workloads.numerics import compare_outputs
from tileops.validation.workloads.workload_base import manifest_call


def _chunkwise_call(op_cls, dtype, B, T, H, K, V, BC, scale, **params) -> GLAChunkwiseCall:
    """A chunkwise workload at these sizes."""
    call = manifest_call(
        op_cls.__name__,
        {"T": str(dtype).removeprefix("torch.")},
        B=B,
        S=T,
        H=H,
        DK=K,
        DV=V,
        chunk_size=BC,
        scale=scale,
        **params,
    )
    return GLAChunkwiseCall(call)


class GLAChunkFwdFixture(FixtureBase):
    PARAMS = [
        (
            "batch, seq_len, heads, dim_k, dim_v, chunk_size, dtype, tune",
            [
                pytest.param(2, 64, 2, 64, 64, 64, torch.float32, False, marks=pytest.mark.smoke),
                pytest.param(2, 64, 2, 64, 64, 64, torch.float16, False, marks=pytest.mark.smoke),
                pytest.param(2, 64, 2, 64, 64, 64, torch.bfloat16, False, marks=pytest.mark.smoke),
                # Several chunks per dtype: float32 here, float16 next, bfloat16 in
                # test_gla_fwd_carries_the_initial_state.
                pytest.param(1, 128, 4, 64, 64, 64, torch.float32, False, marks=pytest.mark.full),
                pytest.param(
                    2,
                    256,
                    4,
                    64,
                    64,
                    64,
                    torch.float16,
                    False,
                    marks=pytest.mark.full,
                    id="2-256-4-64-64-64-dtype6-False",
                ),
                # A 16-token chunk runs the chunk-parallel launches on one warp.
                pytest.param(
                    1,
                    128,
                    2,
                    64,
                    64,
                    16,
                    torch.bfloat16,
                    False,
                    marks=pytest.mark.full,
                    id="1-128-2-64-64-16-dtype7-False",
                ),
                # 80 heads fit one wave only as whole 64-row states.
                pytest.param(
                    1,
                    64,
                    80,
                    64,
                    64,
                    64,
                    torch.bfloat16,
                    False,
                    marks=pytest.mark.full,
                    id="1-64-80-64-64-64-dtype8-False",
                ),
                # 128 key channels form the attention factors in two 64-channel tiles.
                pytest.param(
                    1,
                    128,
                    2,
                    128,
                    128,
                    32,
                    torch.float16,
                    False,
                    marks=pytest.mark.full,
                    id="1-128-2-128-128-32-dtype9-False",
                ),
                # Tuned mode: a candidate that fails to build fails the case.
                pytest.param(
                    1,
                    128,
                    4,
                    64,
                    64,
                    64,
                    torch.float16,
                    True,
                    marks=[
                        pytest.mark.full,
                        pytest.mark.filterwarnings("error:Autotune:RuntimeWarning"),
                    ],
                    id="1-128-4-64-64-64-dtype10-True",
                ),
            ],
        ),
    ]


@GLAChunkFwdFixture
def test_gla_fwd(
    batch: int,
    seq_len: int,
    heads: int,
    dim_k: int,
    dim_v: int,
    chunk_size: int,
    dtype: torch.dtype,
    tune: bool,
) -> None:
    torch.manual_seed(42)
    B, T, H, K, V, BC = batch, seq_len, heads, dim_k, dim_v, chunk_size
    scale = K**-0.5

    q = torch.randn(B, T, H, K, device=run_device(), dtype=dtype) * 0.1
    k = torch.randn(B, T, H, K, device=run_device(), dtype=dtype) * 0.1
    v = torch.randn(B, T, H, V, device=run_device(), dtype=dtype) * 0.1
    g = -torch.rand(B, T, H, K, device=run_device(), dtype=dtype)

    # FLA's Triton kernels need CUDA.
    fla = run_device_is_cuda()
    if fla:
        ref_o, _ = gla_fwd_chunked_torch(q, k, v, g, BC, scale=scale)
        fla_o, _ = chunk_gla(q.float(), k.float(), v.float(), g.float(), scale=scale)
        compare_outputs(fla_o.to(dtype), ref_o.to(dtype), chunkwise_verification(dtype))

    fwd_op = GLAChunkFwdOp(
        chunk_size=BC,
        scale=scale,
    )
    if tune:
        fwd_op.request_tune()
    workload = _chunkwise_call(GLAChunkFwdOp, dtype, B, T, H, K, V, BC, scale)
    check(workload, fwd_op, q, k, v, g, None)

    if fla:
        op_o, _, _ = fwd_op(q, k, v, g)
        compare_outputs(op_o, fla_o.to(op_o.dtype), chunkwise_verification(dtype))


@pytest.mark.smoke
@pytest.mark.in_tree_kernels
def test_gla_fwd_carries_the_initial_state() -> None:
    """The state walk starts from the given state, and the final state is the one it leaves."""
    torch.manual_seed(42)
    B, T, H, K, V, BC = 2, 128, 2, 64, 64, 64
    q, k = (
        torch.randn(B, T, H, K, device=run_device(), dtype=torch.bfloat16) * 0.1 for _ in range(2)
    )
    v = torch.randn(B, T, H, V, device=run_device(), dtype=torch.bfloat16) * 0.1
    g = -torch.rand(B, T, H, K, device=run_device(), dtype=torch.bfloat16)
    state = torch.randn(B, H, K, V, device=run_device(), dtype=torch.float32) * 0.1
    workload = _chunkwise_call(GLAChunkFwdOp, torch.bfloat16, B, T, H, K, V, BC, K**-0.5)
    check(workload, GLAChunkFwdOp(chunk_size=BC, scale=K**-0.5), q, k, v, g, state)


@pytest.mark.smoke
@pytest.mark.in_tree_kernels
def test_gla_fwd_stays_exact_when_a_chunk_decays_past_the_split_factors() -> None:
    """A gate of ten per token decays a chunk past what exp(g) and exp(-g) can carry as factors.

    Such a chunk forms its attention exactly, pair by pair; the factored product would
    overflow one factor and flush the other.
    """
    torch.manual_seed(2237)
    B, T, H, K, V, BC = 1, 128, 2, 64, 64, 64
    q, k = (
        torch.randn(B, T, H, K, device=run_device(), dtype=torch.float16) * 0.1 for _ in range(2)
    )
    v = torch.randn(B, T, H, V, device=run_device(), dtype=torch.float16) * 0.1
    g = -torch.rand(B, T, H, K, device=run_device(), dtype=torch.float16) * 10.0
    o, final_state, _ = GLAChunkFwdOp(chunk_size=BC, scale=K**-0.5)(q, k, v, g)
    ref_o, ref_state = gla_fwd_recurrent_torch(q, k, v, g, K**-0.5)
    compare_outputs(
        (o, final_state), (ref_o.to(o.dtype), ref_state), chunkwise_verification(torch.float16)
    )


def _fla_autograd_bwd(
    do: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    scale: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute GLA backward gradients via FLA's chunk_gla + autograd.

    FLA uses the same BTHD layout and g shape [B, T, H, K] as TileOPs.

    Returns:
        (dq, dk, dv, dg) all in float32.
    """
    q_ = q.float().detach().requires_grad_(True)
    k_ = k.float().detach().requires_grad_(True)
    v_ = v.float().detach().requires_grad_(True)
    g_ = g.float().detach().requires_grad_(True)

    o, _ = chunk_gla(q_, k_, v_, g_, scale=scale)
    loss = (o * do.float()).sum()
    dq, dk, dv, dg = torch.autograd.grad(loss, [q_, k_, v_, g_])
    return dq, dk, dv, dg


class GLAChunkBwdFixture(FixtureBase):
    PARAMS = [
        (
            "batch, seq_len, heads, dim_k, dim_v, chunk_size, dtype, tune",
            [
                pytest.param(2, 64, 2, 64, 64, 64, torch.float32, False, marks=pytest.mark.smoke),
                pytest.param(2, 64, 2, 64, 64, 64, torch.float16, False, marks=pytest.mark.smoke),
                pytest.param(2, 64, 2, 64, 64, 64, torch.bfloat16, False, marks=pytest.mark.smoke),
                # The dh walk over several chunks at 64 / 64 runs per dtype in
                # test_gla_chunk_fwd_feeds_bwd and the split-factor regression.
                pytest.param(
                    1,
                    256,
                    4,
                    64,
                    192,
                    32,
                    torch.float32,
                    False,
                    marks=pytest.mark.full,
                    id="1-256-4-64-192-32-dtype6-False",
                ),
                pytest.param(
                    1,
                    256,
                    4,
                    128,
                    128,
                    32,
                    torch.bfloat16,
                    False,
                    marks=pytest.mark.full,
                    id="1-256-4-128-128-32-dtype8-False",
                ),
                # Mixed head dimensions.
                pytest.param(
                    1,
                    256,
                    4,
                    128,
                    64,
                    32,
                    torch.float32,
                    False,
                    marks=pytest.mark.full,
                    id="1-256-4-128-64-32-dtype9-False",
                ),
                pytest.param(
                    1,
                    256,
                    4,
                    64,
                    128,
                    64,
                    torch.bfloat16,
                    False,
                    marks=pytest.mark.full,
                    id="1-256-4-64-128-64-dtype11-False",
                ),
                # Tuned mode.
                pytest.param(
                    1,
                    256,
                    4,
                    128,
                    128,
                    32,
                    torch.float16,
                    True,
                    marks=pytest.mark.full,
                    id="1-256-4-128-128-32-dtype12-True",
                ),
                # At chunk 128, head dims 64 / 64, the backward fits only SM90's shared memory.
                pytest.param(
                    1,
                    256,
                    2,
                    64,
                    64,
                    128,
                    torch.bfloat16,
                    False,
                    marks=(pytest.mark.full, pytest.mark.sm90),
                    id="1-256-2-64-64-128-dtype13-False",
                ),
            ],
        ),
    ]


@GLAChunkBwdFixture
def test_gla_bwd(
    batch: int,
    seq_len: int,
    heads: int,
    dim_k: int,
    dim_v: int,
    chunk_size: int,
    dtype: torch.dtype,
    tune: bool,
) -> None:
    torch.manual_seed(42)
    B, T, H, K, V, BC = batch, seq_len, heads, dim_k, dim_v, chunk_size

    q = torch.randn(B, T, H, K, device=run_device(), dtype=dtype) * 0.1
    k = torch.randn(B, T, H, K, device=run_device(), dtype=dtype) * 0.1
    v = torch.randn(B, T, H, V, device=run_device(), dtype=dtype) * 0.1
    g = -torch.rand(B, T, H, K, device=run_device(), dtype=dtype)
    do = torch.randn(B, T, H, V, device=run_device(), dtype=dtype) * 0.1

    scale = K**-0.5

    # FLA's Triton kernels need CUDA.
    fla = run_device_is_cuda()
    if fla:
        ref_grads = gla_autograd_bwd_torch(do, q, k, v, g, BC, scale=scale)
        fla_grads = _fla_autograd_bwd(do, q, k, v, g, scale=scale)
        compare_outputs(fla_grads, ref_grads, chunkwise_verification(dtype, backward=True))

    _, h = gla_fwd_chunked_torch(q, k, v, g, BC, scale=scale, with_chunk_states=True)

    dht = torch.zeros(B, H, K, V, device=run_device(), dtype=torch.float32)
    bwd_op = GLAChunkBwdOp(chunk_size=BC, scale=scale)
    if tune:
        bwd_op.request_tune()
    workload = _chunkwise_call(GLAChunkBwdOp, dtype, B, T, H, K, V, BC, scale)
    check(workload, bwd_op, do, dht, q, k, v, g, h)

    if fla:
        op_grads = bwd_op(do, dht, q, k, v, g, h)[:4]
        compare_outputs(op_grads, fla_grads, chunkwise_verification(dtype, backward=True))


@pytest.mark.smoke
@pytest.mark.in_tree_kernels
def test_gla_bwd_stays_exact_when_a_chunk_decays_past_the_split_factors() -> None:
    """A gate of ten per token decays a chunk past what exp(g) and exp(-g) can carry as factors.

    Such a chunk forms A, dq and dk pair by pair; the factored products would overflow one
    factor and flush the other.
    """
    torch.manual_seed(2237)
    B, T, H, K, V, BC = 1, 128, 2, 64, 64, 64
    device = run_device()
    q, k = (torch.randn(B, T, H, K, device=device, dtype=torch.float16) * 0.1 for _ in range(2))
    v, do = (torch.randn(B, T, H, V, device=device, dtype=torch.float16) * 0.1 for _ in range(2))
    g = -torch.rand(B, T, H, K, device=device, dtype=torch.float16) * 10.0
    initial_state = torch.randn(B, H, K, V, device=device) * 0.1
    dht = torch.randn(B, H, K, V, device=device) * 0.1
    h, ref_grads = gla_recurrent_bwd_torch(
        do, q, k, v, g, BC, K**-0.5, initial_state=initial_state, dht=dht
    )
    grads = GLAChunkBwdOp(chunk_size=BC, scale=K**-0.5)(do, dht, q, k, v, g, h)
    compare_outputs(grads[:4], ref_grads, chunkwise_verification(torch.float16, backward=True))


@pytest.mark.smoke
@pytest.mark.in_tree_kernels
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_gla_chunk_fwd_feeds_bwd(dtype: torch.dtype) -> None:
    """The forward's h and an initial state feed the backward, whose gradients, the initial
    state's included, match autograd through the fp32 reference under the default scale."""
    torch.manual_seed(7)
    B, T, H, K, V, BC = 2, 192, 2, 64, 64, 64
    device = run_device()
    q, k = (torch.randn(B, T, H, K, device=device, dtype=dtype) * 0.1 for _ in range(2))
    v, do = (torch.randn(B, T, H, V, device=device, dtype=dtype) * 0.1 for _ in range(2))
    g = -torch.rand(B, T, H, K, device=device, dtype=dtype)
    initial_state = torch.randn(B, H, K, V, device=device) * 0.1
    dfinal_state = torch.randn(B, H, K, V, device=device) * 0.1

    _o, _final_state, h = GLAChunkFwdOp(chunk_size=BC)(q, k, v, g, initial_state)
    # The reference reads the initial state from h.
    assert torch.equal(h[:, 0], initial_state)
    workload = _chunkwise_call(
        GLAChunkBwdOp, dtype, B, T, H, K, V, BC, None, has_initial_state=True
    )
    bwd_op = GLAChunkBwdOp(chunk_size=BC, has_initial_state=True)
    check(workload, bwd_op, do, dfinal_state, q, k, v, g, h)


@pytest.mark.sm89
@pytest.mark.smoke
def test_gla_bwd_in_99_kb_of_shared_memory() -> None:
    """SM89 gives a block 99 KB of opt-in shared memory, so the float32 backward at chunk 64,
    head dims 64 / 64 forms dv's state term after v's last use."""
    torch.manual_seed(11)
    B, T, H, K, V, BC = 1, 320, 2, 64, 64, 64
    device = run_device()
    q, k = (torch.randn(B, T, H, K, device=device) * 0.1 for _ in range(2))
    v, do = (torch.randn(B, T, H, V, device=device) * 0.1 for _ in range(2))
    g = -torch.rand(B, T, H, K, device=device)
    dht = torch.randn(B, H, K, V, device=device) * 0.1
    _, h = gla_fwd_chunked_torch(q, k, v, g, BC, scale=K**-0.5, with_chunk_states=True)
    workload = _chunkwise_call(GLAChunkBwdOp, torch.float32, B, T, H, K, V, BC, K**-0.5)
    check(workload, GLAChunkBwdOp(chunk_size=BC, scale=K**-0.5), do, dht, q, k, v, g, h)


# The public GLA inference contract and its in-tree dense-prefill path.


def _stub_gla_builder(calls: list | None = None):
    """A target builder whose kernel returns empty outputs of the right shapes, recording each
    build's specs and params in *calls*."""

    def build_kernel(*specs, **params):
        if calls is not None:
            calls.append((specs, params))

        def kernel(q, k, v, g, initial_state, cu_seqlens, cu_seqlens_cpu):
            state_batch = q.shape[0] if cu_seqlens is None else cu_seqlens.shape[0] - 1
            return torch.empty_like(v), torch.empty(
                state_batch, q.shape[2], q.shape[3], v.shape[3], dtype=torch.float32
            )

        return kernel

    return build_kernel


@pytest.mark.smoke
@pytest.mark.usefixtures("isolated_registry")
def test_gla_fwd_reaches_external_target_with_optional_inputs() -> None:
    calls = []
    registry.register_kernel_builder("GLAFwdOp", "gla_test", _stub_gla_builder(calls))
    q = torch.randn(1, 7, 2, 8, dtype=torch.float16)
    k = torch.randn_like(q)
    v = torch.randn(1, 7, 2, 6, dtype=torch.float16)
    g = -torch.rand_like(q)
    state = torch.zeros(2, 2, 8, 6, dtype=torch.float32)
    cu = torch.tensor([0, 3, 7], dtype=torch.int64)
    op = GLAFwdOp(scale=0.125, target="gla_test")

    o, final_state = op(q, k, v, g, state, cu, cu.clone())
    assert o.shape == v.shape
    assert final_state.shape == state.shape

    decode_q = torch.randn(1, 1, 2, 8, dtype=torch.float16)
    decode_v = torch.randn(1, 1, 2, 6, dtype=torch.float16)
    decode_state = torch.zeros(1, 2, 8, 6, dtype=torch.float32)
    decode_o, decode_final = op(decode_q, decode_q, decode_v, decode_q, decode_state)
    assert decode_o.shape == decode_v.shape
    assert decode_final.shape == decode_state.shape
    assert calls == [
        (
            tuple(TensorSpec.of(tensor) for tensor in (q, k, v, g, state, cu, cu)),
            {"scale": 0.125, "validate_inputs": False},
        ),
        (
            tuple(
                None if tensor is None else TensorSpec.of(tensor)
                for tensor in (decode_q, decode_q, decode_v, decode_q, decode_state, None, None)
            ),
            {"scale": 0.125, "validate_inputs": False},
        ),
    ]


@pytest.mark.smoke
@pytest.mark.usefixtures("isolated_registry")
@pytest.mark.parametrize("seeded", [False, True])
def test_gla_fwd_roofline_counts_packed_states(seeded: bool) -> None:
    registry.register_kernel_builder("GLAFwdOp", "gla_test", _stub_gla_builder())
    op = GLAFwdOp(target="gla_test")
    q, k, g = (torch.empty(1, 7, 2, 8, dtype=torch.float16) for _ in range(3))
    v = torch.empty(1, 7, 2, 6, dtype=torch.float16)
    packed_state = torch.empty(2, 2, 8, 6, dtype=torch.float32) if seeded else None
    cu = torch.tensor([0, 3, 7], dtype=torch.int64)

    # Reuse the Op for dense input too: packed sequence metadata must not leak.
    for state, lengths, expected_bytes in (
        (packed_state, cu, 2568 if seeded else 1800),
        (packed_state[:1] if seeded else None, None, 1776 if seeded else 1392),
    ):
        op(q, k, v, g, state, lengths)
        assert op.eval_roofline() == (7 * 2 * (5 * 8 * 6 + 8 + 6), expected_bytes)


@pytest.mark.in_tree_kernels
@pytest.mark.parametrize(
    "dtype,dim,scale,states",
    [
        pytest.param(torch.bfloat16, 64, None, [True], marks=pytest.mark.smoke),
        pytest.param(torch.float16, 128, None, [True, False], marks=pytest.mark.smoke),
        pytest.param(torch.bfloat16, 64, 0.3, [True, False], marks=pytest.mark.full),
        pytest.param(torch.float16, 128, 0.3, [True, False], marks=pytest.mark.full),
    ],
)
def test_gla_packed_varlen_matches_fla(
    dtype: torch.dtype, dim: int, scale: float | None, states: list[bool]
) -> None:
    """Sequence lengths from one token up, with the state and the host offsets passed or absent.

    Two heads is the fewest at which a per-sequence state walk oversubscribes the device at
    width 128 and not at width 64, so the float16 case runs the partitioned walk and the
    bfloat16 case the per-sequence one. The longest row spans several partitions, so the
    state a chunk is read with is one the scan composed.
    """
    torch.manual_seed(2237)
    lengths = [1, 7, 63, 64, 100, 600]
    total, heads = sum(lengths), 2
    q, k = (
        torch.randn(1, total, heads, dim, device=run_device(), dtype=dtype) * 0.1 for _ in range(2)
    )
    v = torch.randn(1, total, heads, dim, device=run_device(), dtype=dtype) * 0.1
    g = -torch.rand(1, total, heads, dim, device=run_device(), dtype=dtype)
    cu_seqlens = torch.tensor(
        [0, *itertools.accumulate(lengths)], dtype=torch.int64, device=run_device()
    )
    seeded = (
        torch.randn(len(lengths), heads, dim, dim, device=run_device(), dtype=torch.float32) * 0.1
    )
    op = GLAFwdOp(scale)
    for passed in states:
        state, host = (seeded, cu_seqlens.cpu()) if passed else (None, None)
        o, final_state = op(q, k, v, g, state, cu_seqlens, host)
        ref_o, ref_state = chunk_gla(
            q,
            k,
            v,
            g,
            scale=dim**-0.5 if scale is None else scale,
            initial_state=state,
            output_final_state=True,
            cu_seqlens=cu_seqlens,
        )
        compare_outputs((o, final_state), (ref_o, ref_state), inference_verification(dtype))


@pytest.mark.smoke
@pytest.mark.in_tree_kernels
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16], ids=["fp16", "bf16"])
def test_gla_prefill_stays_finite_when_the_gate_outruns_a_split_exponent(
    dtype: torch.dtype,
) -> None:
    """A chunk's causal product is two factors whose exponents cancel.

    The signature bounds the gate nowhere, so a gate of ten per token drives one factor past
    the largest bfloat16 and the other below the smallest, and their product would be a NaN
    the cancelled exponent never has.
    """
    torch.manual_seed(2237)
    lengths = [100, 156]
    total, heads, dim = sum(lengths), 2, 64
    q, k = (
        torch.randn(1, total, heads, dim, device=run_device(), dtype=dtype) * 0.1 for _ in range(2)
    )
    v = torch.randn(1, total, heads, dim, device=run_device(), dtype=dtype) * 0.1
    g = -torch.rand(1, total, heads, dim, device=run_device(), dtype=dtype) * 10.0
    cu_seqlens = torch.tensor(
        [0, *itertools.accumulate(lengths)], dtype=torch.int64, device=run_device()
    )
    o, final_state = GLAFwdOp()(q, k, v, g, None, cu_seqlens, None)
    ref_o, ref_state = chunk_gla(
        q, k, v, g, scale=dim**-0.5, output_final_state=True, cu_seqlens=cu_seqlens
    )
    assert torch.isfinite(o).all()
    compare_outputs((o, final_state), (ref_o, ref_state), inference_verification(dtype))


@pytest.mark.smoke
@pytest.mark.in_tree_kernels
def test_gla_prefill_rows_shorter_than_a_whole_chunk_match_fla() -> None:
    """An equal-length call whose rows are not a multiple of 64 runs the packed kernel."""
    torch.manual_seed(2237)
    workload = GLAFwdWorkload(2, 100, 4, 64, 64, torch.bfloat16, has_initial_state=True)
    op = GLAFwdOp()
    check(workload, op, *workload.gen_inputs())


class GLADecodeFixture(FixtureBase):
    PARAMS = [
        (
            "batch, heads, dim_k, dim_v, dtype, tune",
            [
                pytest.param(1, 4, 64, 64, torch.float32, False, marks=pytest.mark.smoke),
                pytest.param(1, 4, 64, 64, torch.float16, False, marks=pytest.mark.smoke),
                pytest.param(1, 4, 64, 64, torch.bfloat16, False, marks=pytest.mark.smoke),
                pytest.param(
                    2,
                    4,
                    128,
                    128,
                    torch.float32,
                    False,
                    marks=pytest.mark.full,
                    id="2-4-128-128-dtype4-False",
                ),
                # A key dim the default key tile covers in one tile: one state copy a step.
                pytest.param(
                    1,
                    4,
                    16,
                    64,
                    torch.float32,
                    False,
                    marks=pytest.mark.full,
                    id="1-4-16-64-dtype7-False",
                ),
                pytest.param(
                    1,
                    4,
                    16,
                    64,
                    torch.float16,
                    False,
                    marks=pytest.mark.full,
                    id="1-4-16-64-dtype8-False",
                ),
            ],
        ),
    ]


class GLADecodeSliceFixture(FixtureBase):
    PARAMS = [
        (
            "batch, heads, dim_k, dim_v, dtype",
            [
                # Too many states for one wave: a block owns a whole state.
                pytest.param(2, 72, 64, 64, torch.bfloat16, marks=pytest.mark.smoke),
                # Widths that do not split into power-of-two vector groups.
                pytest.param(1, 4, 17, 7, torch.float16, marks=pytest.mark.smoke),
                # The tiled fp32 implementation cannot split a key width of 17.
                pytest.param(1, 4, 17, 7, torch.float32, marks=pytest.mark.smoke),
            ],
        ),
    ]


# One case per decode kernel; test_gla_decode checks each dtype and extent.
_DECODE_PER_KERNEL = pytest.mark.parametrize(
    "batch, heads, dim_k, dim_v, dtype",
    [
        pytest.param(
            1, 4, 64, 64, torch.float32, marks=pytest.mark.smoke, id="1-4-64-64-dtype0-False"
        ),
        pytest.param(
            1, 4, 64, 64, torch.bfloat16, marks=pytest.mark.smoke, id="1-4-64-64-dtype2-False"
        ),
    ],
)


@GLADecodeFixture
def test_gla_decode(
    batch: int, heads: int, dim_k: int, dim_v: int, dtype: torch.dtype, tune: bool
) -> None:
    torch.manual_seed(42)
    workload = GLADecodeWorkload(batch, heads, dim_k, dim_v, dtype)
    op = GLARecurrentFwdOp()
    if tune:
        op.request_tune()
    check(workload, op, *workload.gen_inputs())


@GLADecodeSliceFixture
def test_gla_decode_value_slice(
    batch: int, heads: int, dim_k: int, dim_v: int, dtype: torch.dtype
) -> None:
    torch.manual_seed(42)
    workload = GLADecodeWorkload(batch, heads, dim_k, dim_v, dtype)
    check(workload, GLARecurrentFwdOp(), *workload.gen_inputs())


@_DECODE_PER_KERNEL
def test_gla_decode_multi_step(
    batch: int, heads: int, dim_k: int, dim_v: int, dtype: torch.dtype
) -> None:
    """Sequential decode steps propagate the state."""
    torch.manual_seed(42)
    num_steps = 8
    B, H, DK, DV = batch, heads, dim_k, dim_v

    op = GLARecurrentFwdOp()

    state_op = torch.zeros(B, H, DK, DV, device=run_device(), dtype=dtype)
    state_ref = torch.zeros(B, H, DK, DV, device=run_device(), dtype=dtype)

    for _ in range(num_steps):
        q = torch.randn(B, H, DK, device=run_device(), dtype=dtype) * 0.1
        k = torch.randn(B, H, DK, device=run_device(), dtype=dtype) * 0.1
        v = torch.randn(B, H, DV, device=run_device(), dtype=dtype) * 0.1
        gk = -torch.rand(B, H, DK, device=run_device(), dtype=dtype)

        o_ref, state_ref = gla_decode_torch(q, k, v, gk, state_ref)
        o_ref = o_ref.to(dtype)
        state_ref = state_ref.to(dtype)

        with torch.no_grad():
            o_op, state_op = op(q, k, v, gk, state_op)

        compare_outputs(o_op, o_ref, decode_verification(dtype))
        compare_outputs(state_op, state_ref, decode_verification(dtype))


@pytest.mark.cuda_only("cuda-reference")
@_DECODE_PER_KERNEL
def test_gla_decode_vs_fla(
    batch: int, heads: int, dim_k: int, dim_v: int, dtype: torch.dtype
) -> None:
    """Compare TileOPs GLA decode against FLA fused_recurrent_gla with T=1."""
    torch.manual_seed(42)
    B, H, DK, DV = batch, heads, dim_k, dim_v
    scale = DK**-0.5

    q = torch.randn(B, H, DK, device=run_device(), dtype=dtype) * 0.1
    k = torch.randn(B, H, DK, device=run_device(), dtype=dtype) * 0.1
    v = torch.randn(B, H, DV, device=run_device(), dtype=dtype) * 0.1
    gk = -torch.rand(B, H, DK, device=run_device(), dtype=dtype)
    state = torch.randn(B, H, DK, DV, device=run_device(), dtype=dtype) * 0.1

    # FLA takes BTHD with T=1.
    q_fla = q.unsqueeze(1)
    k_fla = k.unsqueeze(1)
    v_fla = v.unsqueeze(1)
    gk_fla = gk.unsqueeze(1)

    o_fla, s_fla = fused_recurrent_gla(
        q_fla,
        k_fla,
        v_fla,
        gk=gk_fla,
        scale=scale,
        initial_state=state.contiguous(),
        output_final_state=True,
    )
    o_fla = o_fla.squeeze(1).to(dtype)

    op = GLARecurrentFwdOp(scale=scale)
    with torch.no_grad():
        o_tile, s_tile = op(q, k, v, gk, state)

    compare_outputs((o_tile, s_tile), (o_fla, s_fla.to(dtype)), decode_verification(dtype))


def _transpose_view(tensor: torch.Tensor) -> torch.Tensor:
    view = tensor.transpose(0, 1).contiguous().transpose(0, 1)
    assert not view.is_contiguous()
    return view


@pytest.mark.smoke
@pytest.mark.parametrize(("dtype", "seeded"), [(torch.float16, True), (torch.bfloat16, False)])
def test_gla_chunk_accepts_strided_inputs(dtype: torch.dtype, seeded: bool) -> None:
    torch.manual_seed(42)
    shape = (2, 128, 2, 64)
    state_shape = (2, 2, 64, 64)
    device = run_device()
    q, k, v, do = (torch.randn(shape, device=device, dtype=dtype) * 0.1 for _ in range(4))
    g = -torch.rand(shape, device=device, dtype=dtype)
    initial = torch.randn(state_shape, device=device) * 0.1 if seeded else None
    dfinal = torch.randn(state_shape, device=device) * 0.1

    fwd = GLAChunkFwdOp()
    bwd = GLAChunkBwdOp(has_initial_state=seeded)
    packed = fwd(q, k, v, g, initial)
    views = tuple(_transpose_view(tensor) for tensor in (q, k, v, g))
    initial_view = _transpose_view(initial) if initial is not None else None
    torch.testing.assert_close(fwd(*views, initial_view), packed, atol=0, rtol=0)

    backward = (do, dfinal, q, k, v, g, packed[2])
    views = tuple(_transpose_view(tensor) for tensor in backward)
    torch.testing.assert_close(bwd(*views), bwd(*backward), atol=0, rtol=0)


@pytest.mark.smoke
@pytest.mark.parametrize("dtype", [torch.float16, torch.float32])
def test_gla_decode_accepts_strided_inputs(dtype: torch.dtype) -> None:
    torch.manual_seed(42)
    inputs = GLADecodeWorkload(2, 2, 64, 64, dtype).gen_inputs()
    views = tuple(_transpose_view(tensor) for tensor in inputs)
    op = GLARecurrentFwdOp()
    torch.testing.assert_close(op(*views), op(*inputs), atol=0, rtol=0)

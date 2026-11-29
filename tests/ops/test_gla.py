"""Tests for the GLA ops: chunkwise forward and backward, inference, decode."""

import itertools

import pytest
import torch
from fla.ops.gla import chunk_gla, fused_recurrent_gla

from tests.tuning_stubs import lowest_in_the_middle, stub_sweep, unavailable
from tests.workload_test_base import FixtureBase, check
from tileops._kernels.linear_attention.gla import (
    GLAChunkBwdKernel,
    GLAChunkFwdKernel,
    GLADecodeFP32Kernel,
    GLADecodeKernel,
)
from tileops._kernels.linear_attention.gla import recurrent as gla_recurrent
from tileops._kernels.linear_attention.gla.call_spec import GLACall
from tileops._kernels.linear_attention.gla.dense_decode import GLADenseDecodeFwdKernel
from tileops._kernels.linear_attention.gla.dense_prefill_partitioned import (
    GLADensePrefillPartitionedKernel,
)
from tileops._kernels.linear_attention.gla.dense_prefill_subchunk import (
    GLADensePrefillSubchunkKernel,
)
from tileops._utils import cupti
from tileops.backend import BUILTIN, TensorSpec
from tileops.backend import _registry as registry
from tileops.linear_attention import GLAChunkBwdOp, GLAChunkFwdOp, GLAFwdOp, GLARecurrentFwdOp
from workloads.device import run_device, run_device_is_cuda
from workloads.linear_attention.gla import (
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
from workloads.numerics import compare_outputs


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

    ref_o, ref_h = gla_fwd_chunked_torch(q, k, v, g, BC, scale=scale, with_chunk_states=True)

    # FLA's Triton kernels need CUDA.
    fla = run_device_is_cuda()
    if fla:
        fla_o, _ = chunk_gla(q.float(), k.float(), v.float(), g.float(), scale=scale)
        compare_outputs(fla_o.to(dtype), ref_o.to(dtype), chunkwise_verification(dtype))

    fwd_op = GLAChunkFwdOp(
        chunk_size=BC,
        scale=scale,
    )
    if tune:
        fwd_op.request_tune()
    op_o, op_final_state, op_h = fwd_op(q, k, v, g)

    compare_outputs(
        (op_o, op_final_state, op_h),
        (ref_o.to(op_o.dtype), ref_h[:, -1].float(), ref_h.float()),
        chunkwise_verification(dtype),
    )

    if fla:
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
    ref_o, ref_state = gla_fwd_chunked_torch(q, k, v, g, BC, scale=K**-0.5, initial_state=state)
    o, final_state, _ = GLAChunkFwdOp(chunk_size=BC, scale=K**-0.5)(q, k, v, g, state)
    compare_outputs(
        (o, final_state), (ref_o.to(o.dtype), ref_state), chunkwise_verification(torch.bfloat16)
    )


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

    ref_dq, ref_dk, ref_dv, ref_dg = gla_autograd_bwd_torch(do, q, k, v, g, BC, scale=scale)
    ref_grads = {"dq": ref_dq, "dk": ref_dk, "dv": ref_dv, "dg": ref_dg}

    # FLA's Triton kernels need CUDA.
    fla = run_device_is_cuda()
    if fla:
        fla_dq, fla_dk, fla_dv, fla_dg = _fla_autograd_bwd(do, q, k, v, g, scale=scale)
        fla_grads = {"dq": fla_dq, "dk": fla_dk, "dv": fla_dv, "dg": fla_dg}

        compare_outputs(
            tuple(fla_grads.values()),
            tuple(ref_grads.values()),
            chunkwise_verification(dtype, backward=True),
        )

    _, h = gla_fwd_chunked_torch(q, k, v, g, BC, scale=scale, with_chunk_states=True)

    dht = torch.zeros(B, H, K, V, device=run_device(), dtype=torch.float32)
    bwd_op = GLAChunkBwdOp(chunk_size=BC, scale=scale)
    if tune:
        bwd_op.request_tune()
    op_dq, op_dk, op_dv, op_dg, no_dinitial_state = bwd_op(do, dht, q, k, v, g, h)
    assert no_dinitial_state is None
    op_grads = {"dq": op_dq, "dk": op_dk, "dv": op_dv, "dg": op_dg}

    compare_outputs(
        tuple(op_grads.values()),
        tuple(ref_grads.values()),
        chunkwise_verification(dtype, backward=True),
    )

    if fla:
        compare_outputs(
            tuple(op_grads.values()),
            tuple(fla_grads.values()),
            chunkwise_verification(dtype, backward=True),
        )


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
    grads = GLAChunkBwdOp(chunk_size=BC, has_initial_state=True)(do, dfinal_state, q, k, v, g, h)
    ref_grads = gla_autograd_bwd_torch(
        do, q, k, v, g, BC, initial_state=initial_state, dht=dfinal_state, initial_grad=True
    )
    compare_outputs(grads, ref_grads, chunkwise_verification(dtype, backward=True))


def _transpose_view(tensor: torch.Tensor) -> torch.Tensor:
    view = tensor.transpose(0, 1).contiguous().transpose(0, 1)
    assert not view.is_contiguous()
    return view


@pytest.mark.in_tree_kernels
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

    fwd = GLAChunkFwdOp(target=BUILTIN)
    bwd = GLAChunkBwdOp(has_initial_state=seeded, target=BUILTIN)
    packed = fwd(q, k, v, g, initial)
    views = tuple(_transpose_view(tensor) for tensor in (q, k, v, g))
    initial_view = _transpose_view(initial) if initial is not None else None
    torch.testing.assert_close(fwd(*views, initial_view), packed, atol=0, rtol=0)

    backward = (do, dfinal, q, k, v, g, packed[2])
    views = tuple(_transpose_view(tensor) for tensor in backward)
    torch.testing.assert_close(bwd(*views), bwd(*backward), atol=0, rtol=0)


@pytest.mark.in_tree_kernels
@pytest.mark.smoke
def test_gla_refuses_extents_its_gemms_do_not_tile() -> None:
    """dim_v=72 splits into 18-column state tiles, which no 8-column MMA tile covers."""
    B, T, H, K, V = 1, 64, 2, 64, 72
    q, k, g = (torch.randn(B, T, H, K, device=run_device(), dtype=torch.float16) for _ in range(3))
    v, do = (torch.randn(B, T, H, V, device=run_device(), dtype=torch.float16) for _ in range(2))
    with pytest.raises(ValueError, match="dim_v=72"):
        GLAChunkFwdOp(chunk_size=64)(q, k, v, g)
    h = torch.zeros(B, 2, H, K, V, device=run_device())
    dht = torch.zeros(B, H, K, V, device=run_device())
    with pytest.raises(ValueError, match="dim_v=72"):
        GLAChunkBwdOp(chunk_size=64)(do, dht, q, k, v, g, h)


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
    grads = GLAChunkBwdOp(chunk_size=BC, scale=K**-0.5)(do, dht, q, k, v, g, h)
    ref_grads = gla_autograd_bwd_torch(do, q, k, v, g, BC, scale=K**-0.5, dht=dht)
    compare_outputs(grads[:4], ref_grads, chunkwise_verification(torch.float32, backward=True))


@pytest.mark.sm89
@pytest.mark.smoke
@pytest.mark.in_tree_kernels
@pytest.mark.parametrize(
    "chunk_size,dim_v,dtype",
    [
        (64, 128, torch.float32),
        (32, 96, torch.float32),
        (32, 192, torch.float16),
    ],
)
def test_gla_bwd_refuses_what_99_kb_cannot_hold(
    chunk_size: int, dim_v: int, dtype: torch.dtype
) -> None:
    """Reject both ordinary and compact layouts exceeding 99 KiB before building a kernel."""
    B, T, H, K, V = 1, 128, 2, 128, dim_v
    device = run_device()
    q, k = (torch.randn(B, T, H, K, device=device, dtype=dtype) for _ in range(2))
    g = -torch.rand(B, T, H, K, device=device, dtype=dtype)
    v, do = (torch.randn(B, T, H, V, device=device, dtype=dtype) for _ in range(2))
    h = torch.zeros(B, T // chunk_size + 1, H, K, V, device=device)
    dht = torch.zeros(B, H, K, V, device=device)
    op = GLAChunkBwdOp(chunk_size=chunk_size)
    with pytest.raises(ValueError, match="bytes of shared memory per block"):
        op(do, dht, q, k, v, g, h)
    for interface in GLAChunkBwdOp.interfaces:
        assert not op._entries_built(interface)


def _skip_unless_kernel_serves(kernel_cls: type, workload: GLAFwdWorkload) -> None:
    """Skip when *kernel_cls* declares that it does not serve *workload*'s call on the run device."""
    call = GLACall(
        batch=workload.batch,
        seq_len=workload.seq_len,
        heads=workload.heads,
        dim_k=workload.dim_k,
        dim_v=workload.dim_v,
        dtype=workload.dtype,
        device=torch.device(run_device()),
    )
    reason = kernel_cls.unavailable(call) or kernel_cls.refusal(call)
    if reason is not None:
        pytest.skip(f"{kernel_cls.__name__}: {reason}")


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
    "dtype, seq_len, dim",
    [
        pytest.param(torch.float16, 128, 64, marks=pytest.mark.smoke, id="fp16-128-64"),
        pytest.param(torch.bfloat16, 128, 64, marks=pytest.mark.smoke, id="bf16-128-64"),
        pytest.param(torch.bfloat16, 128, 128, marks=pytest.mark.full, id="bf16-128-128"),
        pytest.param(torch.bfloat16, 1024, 64, marks=pytest.mark.full, id="bf16-1024-64"),
    ],
)
def test_gla_dense_prefill_matches_fla(dtype: torch.dtype, seq_len: int, dim: int) -> None:
    torch.manual_seed(2160)
    workload = GLAFwdWorkload(2, seq_len, 4, dim, dim, dtype, has_initial_state=True)
    _skip_unless_kernel_serves(GLADensePrefillSubchunkKernel, workload)
    inputs = workload.gen_inputs()
    op = GLAFwdOp()
    check(workload, op, *inputs)
    check(workload, op, *inputs[:4])
    inputs[3].mul_(3.0)
    check(workload, op, *inputs)


@pytest.mark.in_tree_kernels
@pytest.mark.parametrize(
    "dtype,dim,scale",
    [
        pytest.param(torch.bfloat16, 64, None, marks=pytest.mark.smoke),
        pytest.param(torch.float16, 128, None, marks=pytest.mark.smoke),
        pytest.param(torch.bfloat16, 64, 0.3, marks=pytest.mark.full),
        pytest.param(torch.float16, 128, 0.3, marks=pytest.mark.full),
    ],
)
def test_gla_packed_varlen_matches_fla(dtype: torch.dtype, dim: int, scale: float | None) -> None:
    """Sequence lengths from one token up, with the state and the host offsets each absent.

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
    for state, host in ((seeded, cu_seqlens.cpu()), (None, None)):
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


@pytest.mark.sm89
@pytest.mark.smoke
@pytest.mark.in_tree_kernels
def test_gla_packed_varlen_refuses_offsets_99_kb_cannot_hold() -> None:
    """SM89 gives a block 99 KB of opt-in shared memory, and the prefill programs hold every
    sequence's offset, so 16384 sequences at head dim 128 are refused before anything is built."""
    sequences, heads, dim = 16384, 2, 128
    device = run_device()
    q, k, v = (
        torch.randn(1, 2 * sequences, heads, dim, device=device, dtype=torch.float16)
        for _ in range(3)
    )
    g = -torch.rand(1, 2 * sequences, heads, dim, device=device, dtype=torch.float16)
    cu_seqlens = torch.arange(0, 2 * sequences + 1, 2, dtype=torch.int64, device=device)
    op = GLAFwdOp()
    with pytest.raises(ValueError, match="shared memory per block for 16384 sequences"):
        op(q, k, v, g, None, cu_seqlens)
    for interface in GLAFwdOp.interfaces:
        assert not op._entries_built(interface)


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


@pytest.mark.smoke
@pytest.mark.in_tree_kernels
@pytest.mark.parametrize(
    "dtype,has_initial_state,gate_scale",
    [(torch.bfloat16, True, 1.0), (torch.float16, False, 3.0)],
)
def test_gla_long_prefill_uses_partitioned_kernel(
    dtype: torch.dtype, has_initial_state: bool, gate_scale: float
) -> None:
    torch.manual_seed(2160)
    workload = GLAFwdWorkload(2, 16384, 4, 64, 64, dtype, has_initial_state)
    _skip_unless_kernel_serves(GLADensePrefillPartitionedKernel, workload)
    inputs = workload.gen_inputs()
    inputs[3].mul_(gate_scale)
    op = GLAFwdOp()
    check(workload, op, *inputs)
    assert [type(kernel) for kernel in op.iter_kernels()] == [GLADensePrefillPartitionedKernel]


@pytest.mark.smoke
@pytest.mark.in_tree_kernels
# tune_launch warns "Autotune config ... failed" per candidate and "Autotune of ... ran no
# candidate" when none builds, then keeps the default; either warning fails the test.
@pytest.mark.filterwarnings("error:Autotune:RuntimeWarning")
def test_partitioned_gla_offers_no_search_space_it_cannot_build() -> None:
    """Tuned mode serves a long prefill with the partitioned kernel's own schedule: it offers no
    launch keys of the chunked kernel it would inherit."""
    torch.manual_seed(2160)
    workload = GLAFwdWorkload(2, 16384, 4, 64, 64, torch.bfloat16, has_initial_state=True)
    _skip_unless_kernel_serves(GLADensePrefillPartitionedKernel, workload)
    op = GLAFwdOp()
    op.request_tune()
    check(workload, op, *workload.gen_inputs())
    assert [type(kernel) for kernel in op.iter_kernels()] == [GLADensePrefillPartitionedKernel]


@pytest.mark.in_tree_kernels
@pytest.mark.parametrize(
    "dtype,dim,has_initial_state,scale",
    [
        pytest.param(torch.float16, 128, True, None, marks=pytest.mark.smoke),
        pytest.param(torch.bfloat16, 64, False, None, marks=pytest.mark.smoke),
        pytest.param(torch.bfloat16, 64, True, 0.3, marks=pytest.mark.full),
    ],
)
def test_gla_dense_decode_matches_fla(
    dtype: torch.dtype, dim: int, has_initial_state: bool, scale: float | None
) -> None:
    torch.manual_seed(2174)
    workload = GLAFwdWorkload(2, 1, 4, dim, dim, dtype, has_initial_state, scale)
    _skip_unless_kernel_serves(GLADenseDecodeFwdKernel, workload)
    inputs = workload.gen_inputs()
    op = GLAFwdOp(scale)
    # The workload checks FP32 state at 3e-7 and permits one output rounding unit.
    check(workload, op, *inputs)


@pytest.mark.smoke
@pytest.mark.in_tree_kernels
def test_gla_dense_decode_steps_match_one_recurrence() -> None:
    """Feeding each step's final_state back matches one recurrence over all the steps."""
    torch.manual_seed(2174)
    steps = 8
    workload = GLAFwdWorkload(2, steps, 4, 64, 64, torch.bfloat16, has_initial_state=True)
    _skip_unless_kernel_serves(
        GLADenseDecodeFwdKernel, GLAFwdWorkload(2, 1, 4, 64, 64, torch.bfloat16)
    )
    q, k, v, g, state = workload.gen_inputs()
    ref_o, ref_state = workload.ref_program(q, k, v, g, state)
    op = GLAFwdOp()
    outputs = []
    for t in range(steps):
        o, state = op(*(x[:, t : t + 1] for x in (q, k, v, g)), state)
        outputs.append(o)
    compare_outputs(
        (torch.cat(outputs, dim=1), state), (ref_o, ref_state), workload.verification(q)
    )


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


@pytest.mark.in_tree_kernels
@pytest.mark.smoke
@pytest.mark.parametrize("dtype", [torch.float16, torch.float32])
def test_gla_decode_accepts_strided_inputs(dtype: torch.dtype) -> None:
    torch.manual_seed(42)
    inputs = GLADecodeWorkload(2, 2, 64, 64, dtype).gen_inputs()
    views = tuple(_transpose_view(tensor) for tensor in inputs)
    op = GLARecurrentFwdOp(target=BUILTIN)
    torch.testing.assert_close(op(*views), op(*inputs), atol=0, rtol=0)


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


@pytest.mark.smoke
@pytest.mark.in_tree_kernels
def test_a_decode_sweep_where_no_candidate_compiles_publishes_nothing(monkeypatch) -> None:
    """A tuning sweep that times no candidate leaves the untuned decode serving."""
    torch.manual_seed(42)
    workload = GLADecodeWorkload(1, 2, 64, 64, torch.float32)
    op = GLARecurrentFwdOp()
    op(*workload.gen_inputs())
    (kernel,) = op.iter_kernels()
    assert type(kernel) is GLADecodeFP32Kernel
    untuned = op.kernel_config

    def raising(*args, **kwargs):
        raise RuntimeError("the build failed")

    monkeypatch.setattr(gla_recurrent, "_gla_decode_fp32_tl", raising)
    with pytest.warns(RuntimeWarning, match="no successful autotune candidate"):
        op.request_tune()

    assert op.kernel_config == untuned
    check(workload, op, *workload.gen_inputs())


def _served_decode(dtype: torch.dtype) -> GLARecurrentFwdOp:
    """The decode op after one call at a small shape."""
    op = GLARecurrentFwdOp()
    op(*GLADecodeWorkload(1, 2, 64, 64, dtype).gen_inputs())
    return op


def _chunk_inputs() -> tuple:
    """``(q, k, v, g, do)`` of one fp16 row of two 64-token chunks over two heads."""
    B, T, H, K, V = 1, 128, 2, 64, 64
    device = run_device()
    q, k = (torch.randn(B, T, H, K, device=device, dtype=torch.float16) * 0.1 for _ in range(2))
    v, do = (torch.randn(B, T, H, V, device=device, dtype=torch.float16) * 0.1 for _ in range(2))
    g = -torch.rand(B, T, H, K, device=device, dtype=torch.float16)
    return q, k, v, g, do


def _served_chunk_fwd() -> GLAChunkFwdOp:
    """The chunked forward op after one call."""
    q, k, v, g, _ = _chunk_inputs()
    op = GLAChunkFwdOp(chunk_size=64, scale=0.125)
    op(q, k, v, g)
    return op


def _served_chunk_bwd() -> GLAChunkBwdOp:
    """The chunked backward op after one call, on the reference forward's chunk states."""
    q, k, v, g, do = _chunk_inputs()
    _, h = gla_fwd_chunked_torch(q, k, v, g, 64, scale=0.125, with_chunk_states=True)
    dht = torch.zeros(1, 2, 64, 64, device=q.device, dtype=torch.float32)
    op = GLAChunkBwdOp(chunk_size=64, scale=0.125)
    op(do, dht, q, k, v, g, h)
    return op


# Calls whose kernel runs its own tuning loop: the kernel the op serves the call with, and the
# op after serving it once.
_TUNING_LOOPS = [
    pytest.param(GLADecodeKernel, lambda: _served_decode(torch.bfloat16), id="gla-decode"),
    pytest.param(GLADecodeFP32Kernel, lambda: _served_decode(torch.float32), id="gla-decode-fp32"),
    pytest.param(GLAChunkFwdKernel, _served_chunk_fwd, id="gla-chunk-fwd"),
    pytest.param(GLAChunkBwdKernel, _served_chunk_bwd, id="gla-chunk-bwd"),
]


def _served_kernel(kernel_type: type, serve) -> tuple:
    """The op *serve* returns, and the kernel it served its call with."""
    op = serve()
    (kernel,) = op.iter_kernels()
    assert type(kernel) is kernel_type
    return op, kernel


@pytest.mark.smoke
@pytest.mark.in_tree_kernels
@pytest.mark.parametrize(("kernel_type", "serve"), _TUNING_LOOPS)
def test_a_linear_attention_sweep_keeps_the_lowest_busy_reading(
    monkeypatch, kernel_type, serve
) -> None:
    """Every candidate is read by the tuner's reading, and the lowest reading is published."""
    op, kernel = _served_kernel(kernel_type, serve)
    swept, readings = [], []
    candidates = kernel.tuning_candidates

    def recorded(*args, **kwargs):
        swept.extend(candidates(*args, **kwargs))
        return list(swept)

    monkeypatch.setattr(kernel, "tuning_candidates", recorded)
    published = stub_sweep(monkeypatch, kernel, lowest_in_the_middle(readings, swept))

    op.request_tune()

    assert len(swept) > 1
    assert len(readings) == len(swept)
    assert published == [swept[readings.index(min(readings))]]


@pytest.mark.smoke
@pytest.mark.in_tree_kernels
@pytest.mark.parametrize(("kernel_type", "serve"), _TUNING_LOOPS)
def test_a_linear_attention_sweep_fails_when_no_reading_can_be_taken(
    monkeypatch, kernel_type, serve
) -> None:
    """A loop skips a candidate that fails, but not a reading the collector failed to take."""
    op, kernel = _served_kernel(kernel_type, serve)
    published = stub_sweep(monkeypatch, kernel, unavailable)

    with pytest.raises(cupti.CUPTIError, match="unavailable"):
        op.request_tune()
    assert not published

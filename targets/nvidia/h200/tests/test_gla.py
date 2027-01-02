"""The H200 kernels behind gla calls: selection, tuning and internals."""

import pytest
import torch

from tests.tuning_stubs import sweep_tests
from tests.workload_test_base import check
from tileops.contracts.linear_attention import GLACall
from tileops.linear_attention import GLAChunkBwdOp, GLAChunkFwdOp, GLAFwdOp, GLARecurrentFwdOp
from tileops.validation.workloads.device import run_device
from tileops.validation.workloads.linear_attention.gla import (
    GLADecodeWorkload,
    GLAFwdWorkload,
    gla_fwd_chunked_torch,
)
from tileops.validation.workloads.numerics import compare_outputs
from tileops_nvidia_h200.linear_attention.gla import recurrent as gla_recurrent
from tileops_nvidia_h200.linear_attention.gla.chunk_bwd import GLAChunkBwdKernel
from tileops_nvidia_h200.linear_attention.gla.chunk_fwd import GLAChunkFwdKernel
from tileops_nvidia_h200.linear_attention.gla.dense_decode import GLADenseDecodeFwdKernel
from tileops_nvidia_h200.linear_attention.gla.dense_prefill_partitioned import (
    GLADensePrefillPartitionedKernel,
)
from tileops_nvidia_h200.linear_attention.gla.dense_prefill_subchunk import (
    GLADensePrefillSubchunkKernel,
)
from tileops_nvidia_h200.linear_attention.gla.recurrent import GLADecodeFP32Kernel, GLADecodeKernel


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


@pytest.mark.in_tree_kernels
@pytest.mark.parametrize(
    "dtype, seq_len, dim, states",
    [
        pytest.param(torch.float16, 128, 64, [True], marks=pytest.mark.smoke, id="fp16-128-64"),
        pytest.param(torch.bfloat16, 128, 64, [False], marks=pytest.mark.smoke, id="bf16-128-64"),
        pytest.param(
            torch.bfloat16, 128, 128, [True, False], marks=pytest.mark.full, id="bf16-128-128"
        ),
        pytest.param(
            torch.float16, 1024, 64, [True, False], marks=pytest.mark.full, id="fp16-1024-64"
        ),
    ],
)
def test_gla_dense_prefill_matches_fla(
    dtype: torch.dtype, seq_len: int, dim: int, states: list[bool]
) -> None:
    """*states* lists whether each call passes a state; each value builds its own program."""
    torch.manual_seed(2160)
    workload = GLAFwdWorkload(2, seq_len, 4, dim, dim, dtype, has_initial_state=True)
    _skip_unless_kernel_serves(GLADensePrefillSubchunkKernel, workload)
    inputs = workload.gen_inputs()
    op = GLAFwdOp()
    for scale in (1.0, 3.0):
        inputs[3].mul_(scale)
        for seeded in states:
            check(workload, op, *inputs[: 5 if seeded else 4])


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


(
    test_a_linear_attention_sweep_keeps_the_lowest_busy_reading,
    test_a_linear_attention_sweep_fails_when_no_reading_can_be_taken,
) = sweep_tests(_TUNING_LOOPS)

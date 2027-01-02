import pytest
import torch

from tests.workload_test_base import FixtureBase, check
from tileops._ops.mamba.mamba2_fwd import Mamba2FwdOp
from tileops._ops.mamba.ssd_recurrent import SSDRecurrentFwdOp
from tileops.validation.workloads.device import run_device
from tileops.validation.workloads.mamba import (
    SSDDecodeWorkload,
    mamba2_fwd_ref,
    mamba2_verification,
)
from tileops.validation.workloads.numerics import compare_outputs
from tileops.validation.workloads.workload_base import with_written_inputs


class SSDDecodeFixture(FixtureBase):
    PARAMS = [
        (
            "batch, n_heads, d_head, d_state, n_groups, dtype, tune",
            [
                pytest.param(
                    1,
                    4,
                    64,
                    16,
                    1,
                    torch.float16,
                    False,
                    marks=pytest.mark.smoke,
                ),
                pytest.param(
                    1,
                    4,
                    64,
                    16,
                    1,
                    torch.bfloat16,
                    False,
                    marks=pytest.mark.smoke,
                ),
                pytest.param(
                    2,
                    8,
                    128,
                    64,
                    4,
                    torch.bfloat16,
                    False,
                    marks=pytest.mark.full,
                    id="2-8-128-64-4-dtype3-False",
                ),
                # A lane takes two 16-byte pieces of each row, and the last CTA of a head
                # holds a partial row tile.
                pytest.param(
                    2,
                    4,
                    36,
                    256,
                    2,
                    torch.float16,
                    False,
                    marks=pytest.mark.full,
                    id="2-4-36-256-2-dtype4-False",
                ),
                # An odd d_state: a lane takes single elements, and the second sweep of each
                # row holds one element, on lane 0.
                pytest.param(
                    2,
                    4,
                    64,
                    33,
                    1,
                    torch.bfloat16,
                    False,
                    marks=pytest.mark.full,
                    id="2-4-64-33-1-dtype5-False",
                ),
                # d_state 1: one lane a row, so its y needs no shuffle.
                pytest.param(
                    1,
                    4,
                    64,
                    1,
                    1,
                    torch.float16,
                    False,
                    marks=pytest.mark.full,
                    id="1-4-64-1-1-dtype6-False",
                ),
                # Tuned: the op runs the config the tuner picks from the kernel's candidates.
                pytest.param(
                    1,
                    4,
                    64,
                    16,
                    1,
                    torch.float16,
                    True,
                    marks=pytest.mark.full,
                    id="1-4-64-16-1-dtype7-True",
                ),
            ],
        ),
    ]


@SSDDecodeFixture
def test_ssd_decode(batch, n_heads, d_head, d_state, n_groups, dtype, tune):
    workload = SSDDecodeWorkload(batch, n_heads, d_head, d_state, n_groups, dtype)
    op = SSDRecurrentFwdOp()
    if tune:
        op.request_tune()
    check(workload, op, *workload.gen_inputs(), runs=with_written_inputs(op))


def _mamba2_inputs(
    batch,
    seqlen,
    n_heads,
    d_head,
    d_state,
    n_groups,
    dtype,
    has_dt_bias=True,
    has_initial_states=False,
):
    """Random Mamba2FwdOp inputs with a non-positive decay ``A``."""
    dev = run_device()
    x = torch.randn(batch, seqlen, n_heads, d_head, dtype=dtype, device=dev) * 0.1
    dt = torch.randn(batch, seqlen, n_heads, dtype=torch.float32, device=dev) * 0.5
    A = -torch.rand(n_heads, dtype=torch.float32, device=dev)
    B = torch.randn(batch, seqlen, n_groups, d_state, dtype=dtype, device=dev) * 0.1
    C = torch.randn(batch, seqlen, n_groups, d_state, dtype=dtype, device=dev) * 0.1
    dt_bias = torch.randn(n_heads, dtype=torch.float32, device=dev) * 0.1 if has_dt_bias else None
    initial_states = (
        torch.randn(batch, n_heads, d_head, d_state, dtype=torch.float32, device=dev) * 0.1
        if has_initial_states
        else None
    )
    return x, dt, A, B, C, dt_bias, initial_states


def _check_mamba2(op, inputs):
    """*op* on *inputs* matches the float32 reference; returns the op's outputs."""
    got = op(*inputs)
    expected = mamba2_fwd_ref(*inputs[:6], op.chunk_size, op.dt_softplus, inputs[6], op.dt_limit)
    compare_outputs(got, expected, mamba2_verification(inputs[0].dtype))
    return got


@pytest.mark.parametrize(
    "batch,seqlen,n_heads,d_head,d_state,n_groups,chunk_size,dtype",
    [
        pytest.param(1, 256, 4, 64, 32, 1, 256, torch.float16, marks=pytest.mark.smoke),
        pytest.param(1, 256, 4, 64, 32, 1, 256, torch.bfloat16, marks=pytest.mark.smoke),
        pytest.param(2, 512, 8, 64, 64, 2, 256, torch.float16, marks=pytest.mark.full),
        # The chunk-state kernel's own config at chunk 256, d_head 64, d_state 128.
        pytest.param(
            1,
            512,
            4,
            64,
            128,
            1,
            256,
            torch.bfloat16,
            marks=pytest.mark.full,
            id="1-512-4-64-128-1-256-dtype5",
        ),
    ],
)
def test_mamba2_fwd_e2e(batch, seqlen, n_heads, d_head, d_state, n_groups, chunk_size, dtype):
    """Mamba2FwdOp output must match the pure-PyTorch reference within tolerance."""
    torch.manual_seed(42)
    inputs = _mamba2_inputs(batch, seqlen, n_heads, d_head, d_state, n_groups, dtype)
    _check_mamba2(Mamba2FwdOp(chunk_size=chunk_size, dt_softplus=True), inputs)


@pytest.mark.parametrize(
    "batch, num_chunks, chunk_len, n_heads, has_dt_bias, dt_softplus, dtype, dt_limit",
    [
        pytest.param(1, 2, 64, 4, False, False, torch.float16, None, marks=pytest.mark.smoke),
        pytest.param(1, 2, 64, 4, True, False, torch.bfloat16, None, marks=pytest.mark.smoke),
        pytest.param(1, 2, 64, 4, False, True, torch.float16, None, marks=pytest.mark.smoke),
        # Five heads against the cumsum's 4-head tile reach its masked tail.
        pytest.param(1, 2, 64, 5, False, False, torch.float16, None, marks=pytest.mark.smoke),
        pytest.param(1, 2, 64, 5, False, False, torch.bfloat16, None, marks=pytest.mark.smoke),
        # A limit that clamps the softplus-ed dt from both sides.
        pytest.param(1, 2, 64, 4, True, True, torch.float16, (0.6, 0.9), marks=pytest.mark.smoke),
        # Bias then softplus, over two 8-head tiles of a 128-step chunk.
        pytest.param(2, 4, 128, 16, True, True, torch.float16, None, marks=pytest.mark.full),
    ],
)
def test_mamba2_fwd_dt_transform(
    batch, num_chunks, chunk_len, n_heads, has_dt_bias, dt_softplus, dtype, dt_limit
):
    """The dt bias, softplus and limit, each present or not, through the dA cumulative sum."""
    inputs = _mamba2_inputs(
        batch, num_chunks * chunk_len, n_heads, 64, 32, 1, dtype, has_dt_bias=has_dt_bias
    )
    limit = {} if dt_limit is None else {"dt_limit": dt_limit}
    _check_mamba2(Mamba2FwdOp(chunk_size=chunk_len, dt_softplus=dt_softplus, **limit), inputs)


@pytest.mark.smoke
def test_mamba2_fwd_decays_by_a_step_far_below_one() -> None:
    """softplus(-20) is exp(-20), which a float32 1 + exp(-20) rounds away."""
    x, dt, A, *rest = _mamba2_inputs(
        1, 128, 4, 64, 32, 1, torch.bfloat16, has_dt_bias=False, has_initial_states=True
    )
    inputs = (x, torch.full_like(dt, -20.0), torch.full_like(A, -1e7), *rest)
    _check_mamba2(Mamba2FwdOp(chunk_size=64, dt_softplus=True), inputs)


@pytest.mark.parametrize(
    "batch, num_chunks, chunk_len, n_heads, d_head, d_state, n_groups, dtype",
    [
        pytest.param(1, 2, 64, 4, 64, 32, 1, torch.float16, marks=pytest.mark.smoke),
        pytest.param(1, 2, 128, 4, 128, 32, 1, torch.bfloat16, marks=pytest.mark.smoke),
        pytest.param(2, 4, 64, 8, 64, 64, 2, torch.float16, marks=pytest.mark.full),
        # A d_state that is not a whole number of the chunk state's 16-column GEMM steps.
        pytest.param(1, 2, 64, 4, 64, 24, 1, torch.float16, marks=pytest.mark.full),
    ],
)
def test_mamba2_fwd_chunk_shapes(
    batch, num_chunks, chunk_len, n_heads, d_head, d_state, n_groups, dtype
):
    """Chunk lengths, head and state widths and group counts of the chunk state and scan."""
    inputs = _mamba2_inputs(
        batch, num_chunks * chunk_len, n_heads, d_head, d_state, n_groups, dtype
    )
    _check_mamba2(Mamba2FwdOp(chunk_size=chunk_len), inputs)


@pytest.mark.parametrize(
    "batch, num_chunks, chunk_len, n_groups, d_state, dtype, tune",
    [
        pytest.param(
            1,
            2,
            64,
            1,
            64,
            torch.float16,
            False,
            marks=[pytest.mark.smoke, pytest.mark.packaging(family="mamba")],
        ),
        pytest.param(1, 2, 64, 1, 64, torch.bfloat16, False, marks=pytest.mark.smoke),
        # Tuned: each of the five kernels runs the config the tuner picks.
        pytest.param(1, 2, 64, 1, 64, torch.float16, True, marks=pytest.mark.full),
        pytest.param(1, 2, 64, 2, 64, torch.float16, False, marks=pytest.mark.full),
        pytest.param(1, 2, 64, 1, 96, torch.float16, False, marks=pytest.mark.full),
        pytest.param(1, 2, 128, 1, 64, torch.bfloat16, False, marks=pytest.mark.full),
    ],
)
def test_mamba2_fwd_coupling(batch, num_chunks, chunk_len, n_groups, d_state, dtype, tune):
    """The C @ B coupling over group counts, state widths and chunk lengths. A second call
    with other inputs leaves the first call's outputs as they were."""
    op = Mamba2FwdOp(chunk_size=chunk_len)
    if tune:
        op.request_tune()
    inputs = _mamba2_inputs(
        batch, num_chunks * chunk_len, 2 * n_groups, 64, d_state, n_groups, dtype
    )
    out = _check_mamba2(op, inputs)
    first = tuple(t.clone() for t in out)
    x, dt, A, B, C, dt_bias, initial_states = inputs
    _check_mamba2(op, (x, dt, A, B, -C, dt_bias, initial_states))
    for got, want in zip(out, first, strict=True):
        assert torch.equal(got, want)


@pytest.mark.smoke
def test_mamba2_fwd_noncontiguous_b_and_c():
    """Mamba2FwdOp must handle non-contiguous B and C."""
    x, dt, A, B, C, dt_bias, _ = _mamba2_inputs(1, 256, 2, 64, 64, 1, torch.float16)
    B = B[:, ::2]
    C = C[:, ::2]
    x, dt = x[:, :128].contiguous(), dt[:, :128].contiguous()
    assert not C.is_contiguous()
    assert not B.is_contiguous()
    _check_mamba2(Mamba2FwdOp(chunk_size=64), (x, dt, A, B, C, dt_bias, None))


@pytest.mark.parametrize(
    "num_chunks, n_heads, d_head, d_state, has_initial_states",
    [
        # A short scan over an 8192-wide flattened state splits each thread's state in two.
        pytest.param(4, 8, 64, 128, False, marks=pytest.mark.smoke, id="short-wide"),
        # A wide state over 16 chunks: four elements a thread, eight chunks loaded ahead.
        pytest.param(16, 4, 64, 128, True, marks=pytest.mark.smoke, id="prefetched"),
        # An 864-wide state ends in a partial 64-element tile.
        pytest.param(4, 4, 48, 18, True, marks=pytest.mark.smoke, id="partial-tile"),
    ],
)
def test_mamba2_fwd_state_scans(num_chunks, n_heads, d_head, d_state, has_initial_states):
    """The inter-chunk scan over the flattened ``d_head * d_state`` state."""
    inputs = _mamba2_inputs(
        1,
        num_chunks * 64,
        n_heads,
        d_head,
        d_state,
        1,
        torch.float16,
        has_initial_states=has_initial_states,
    )
    _check_mamba2(Mamba2FwdOp(chunk_size=64), inputs)


def _unit_chunk_scan(num_chunks, d_state, dtype, A, reset_period=0, has_initial_states=True):
    """Inputs under which each chunk adds exactly 1 to every state element, and the exact
    states entering each chunk and leaving the last one.

    The first token of a chunk carries ``x = B = dt = 1``; ``C`` reads state column 0 at the
    chunk's second token, so ``y`` there is the entering state plus that token's own 1. A
    reset chunk ends in a ``dt`` whose ``dt * A`` decay underflows, dropping both the state
    it enters with and its own token.
    """
    chunk_len, d_head, dev = 64, 64, run_device()
    seqlen = num_chunks * chunk_len
    x = torch.zeros(1, seqlen, 1, d_head, dtype=dtype, device=dev)
    B = torch.zeros(1, seqlen, 1, d_state, dtype=dtype, device=dev)
    C = torch.zeros_like(B)
    dt = torch.zeros(1, seqlen, 1, device=dev)
    x[:, ::chunk_len] = 1
    B[:, ::chunk_len] = 1
    C[:, 1::chunk_len, :, 0] = 1
    dt[:, ::chunk_len] = 1
    if reset_period:
        dt[:, chunk_len - 1 :: chunk_len * reset_period] = 1e30
    state = 1 if has_initial_states else 0
    entering = []
    for c in range(num_chunks):
        entering.append(state)
        state = 0 if reset_period and c % reset_period == 0 else state + 1
    initial_states = torch.ones(1, 1, d_head, d_state, device=dev) if has_initial_states else None
    inputs = (x, dt, torch.full((1,), A, device=dev), B, C, None, initial_states)
    entering = torch.tensor(entering, dtype=torch.float32, device=dev)
    return inputs, entering, state


@pytest.mark.smoke
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_mamba2_fwd_counts_past_a_16_bit_accumulator(dtype):
    """4096 unit chunk states without decay sum exactly in the float32 state, a count no
    16-bit accumulator holds; each entering state reaches ``y`` within its storage rounding."""
    inputs, entering, final = _unit_chunk_scan(4096, 32, dtype, 0.0)
    y, final_states = Mamba2FwdOp(chunk_size=64, dt_softplus=False)(*inputs)
    assert torch.equal(final_states, torch.full_like(final_states, final))
    expected = (entering + 1)[:, None].expand(-1, y.shape[-1])
    eps = torch.finfo(dtype).eps
    torch.testing.assert_close(y[0, 1::64, 0], expected, rtol=eps, atol=0)


@pytest.mark.parametrize(
    "num_chunks, d_state, has_initial_states, tune",
    [
        pytest.param(257, 32, False, False, marks=pytest.mark.smoke, id="reset-tail"),
        # A 4096-wide flattened state takes the prefetched scan.
        pytest.param(264, 64, True, False, marks=pytest.mark.full, id="wide-reset-tail"),
        pytest.param(257, 32, True, True, marks=pytest.mark.full, id="tuned-reset-tail"),
        # The last chunk resets, so any residue of the old state stays in the final state.
        pytest.param(503, 32, True, False, marks=pytest.mark.full, id="ends-on-reset"),
    ],
)
def test_mamba2_fwd_resets_the_state_exactly(num_chunks, d_state, has_initial_states, tune):
    """A decay that underflows every 251st chunk zeroes the state exactly, over more chunks
    than the state scan stages at once. bfloat16 holds the ``1e30`` step and every count."""
    inputs, entering, final = _unit_chunk_scan(
        num_chunks, d_state, torch.bfloat16, -(2.0**-30), 251, has_initial_states
    )
    op = Mamba2FwdOp(chunk_size=64, dt_softplus=False)
    if tune:
        op.request_tune()
    y, final_states = op(*inputs)
    assert torch.equal(final_states, torch.full_like(final_states, final))
    assert torch.equal(y[0, 1::64, 0], (entering + 1)[:, None].expand(-1, y.shape[-1]))


@pytest.mark.smoke
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_mamba2_fwd_keeps_the_decay_cumsum_in_float32(dtype):
    """A decay sum near -1000 that falls by 0.01 a token. A 16-bit sum rounds it to steps of
    0.5 or more, which scales the first token's term, about 1 in ``y``, by up to e^0.5."""
    chunk_len, d_state, dev = 64, 32, run_device()
    x = torch.full((1, chunk_len, 1, 64), 1 / d_state, dtype=dtype, device=dev)
    B = torch.ones(1, chunk_len, 1, d_state, dtype=dtype, device=dev)
    C = torch.ones_like(B)
    dt = torch.full((1, chunk_len, 1), 1e-5, device=dev)
    dt[:, 0] = 1
    A = torch.full((1,), -1000.0, device=dev)
    op = Mamba2FwdOp(chunk_size=chunk_len, dt_softplus=False)
    _check_mamba2(op, (x, dt, A, B, C, None, None))


@pytest.mark.smoke
def test_mamba2_fwd_retains_a_small_coefficient_on_a_large_value() -> None:
    """The chunk scan applies exp(dA[l] - dA[s]) = exp(-20) to x = 1e8 without losing it."""
    chunk_len, n_heads, d_head, d_state, dev = 64, 4, 64, 32, run_device()
    x = torch.zeros(1, chunk_len, n_heads, d_head, dtype=torch.bfloat16, device=dev)
    B = torch.zeros(1, chunk_len, 1, d_state, dtype=torch.bfloat16, device=dev)
    C = torch.zeros_like(B)
    x[:, 0] = 1e8
    # cb[l, s] is 1 at the last row's first column and 0 elsewhere.
    B[:, 0, :, 0] = 1
    C[:, -1, :, 0] = 1
    # dt is 1 at the first token, 20 halfway and 0 elsewhere, so with A = -1 the decay from
    # the first token to the last is -20.
    dt = torch.zeros(1, chunk_len, n_heads, device=dev)
    dt[:, 0] = 1
    dt[:, chunk_len // 2] = 20
    A = -torch.ones(n_heads, device=dev)
    op = Mamba2FwdOp(chunk_size=chunk_len, dt_softplus=False)
    y, _ = _check_mamba2(op, (x, dt, A, B, C, None, None))
    assert y[:, -1].abs().min() > 0.1

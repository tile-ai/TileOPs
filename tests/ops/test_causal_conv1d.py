import re

import pytest
import torch

from tests.cuda_graph_contract import check_replay
from tests.state_pool_guard import check_padded_slots_skipped
from tests.workload_test_base import check, misaligned
from tileops._kernels.constants import BLOCK_SHARED_BYTES_OPT_IN
from tileops._kernels.kernel_base import Kernel
from tileops.backend import OpNotAvailableError
from tileops.contracts.mamba import CausalConv1dCall, CausalConv1dUpdateCall
from tileops.mamba import CausalConv1dFwdOp, CausalConv1dUpdateFwdOp
from tileops.validation.workloads.device import run_device
from tileops.validation.workloads.mamba import (
    CausalConv1dFwdCall,
    CausalConv1dUpdateFwdCall,
    causal_conv1d_update_ref,
)
from tileops.validation.workloads.numerics import compare_outputs
from tileops.validation.workloads.workload_base import manifest_call, with_written_inputs

_SMOKE = pytest.mark.smoke
_FULL = pytest.mark.full
_BOTH = ["bias", "has_initial_state"]


def _prefill_call(dtypes: dict, *, seq_lens: list, some: list, **row):
    """A CausalConv1dFwdOp call over *seq_lens*; with ``has_initial_state`` among *some*, every
    other sequence has a state."""
    if "has_initial_state" in some:
        row["history"] = [1 - b % 2 for b in range(len(seq_lens))]
    return manifest_call(
        "CausalConv1dFwdOp", dtypes, Tt=sum(seq_lens), seq_lens=seq_lens, some=some, **row
    )


# A warp walks 16 tokens (12 at W = 3) of 256 channels. One case per path through it.
_PREFILL = (
    pytest.param(
        [1024, 1024], 5376, 4, "bfloat16", _BOTH, "silu", marks=_SMOKE, id="one-sequence-a-chunk"
    ),
    pytest.param(
        [100, 900], 8192, 4, "float16", _BOTH, "silu", marks=_SMOKE, id="start-mid-chunk-fp16"
    ),
    pytest.param(
        [64, 64, 128], 512, 4, "bfloat16", _BOTH, "silu", marks=_FULL, id="start-on-chunk"
    ),
    pytest.param(
        [62, 70], 256, 4, "bfloat16", _BOTH, "silu", marks=_FULL, id="head-past-chunk-end"
    ),
    pytest.param(
        [1, 2, 0, 3, 5, 17, 0, 64, 33, 1, 0],
        264,
        4,
        "bfloat16",
        _BOTH,
        "silu",
        marks=_FULL,
        id="short-and-empty",
    ),
    pytest.param(
        [300, 200],
        1024,
        4,
        "float16",
        ["has_initial_state"],
        None,
        marks=_FULL,
        id="no-bias-no-act",
    ),
    # An empty sequence without has_initial_state keeps its state.
    pytest.param(
        [0, 4, 0, 70], 256, 4, "bfloat16", ["bias"], "silu", marks=_FULL, id="empty-keeps-state"
    ),
    pytest.param(
        [0, 0, 7, 70, 0],
        136,
        3,
        "float16",
        ["has_initial_state"],
        "silu",
        marks=_FULL,
        id="width-3",
    ),
    pytest.param([5, 3, 2, 0, 90], 40, 2, "bfloat16", ["bias"], None, marks=_FULL, id="width-2"),
    pytest.param([37, 91, 1, 2], 100, 4, "float16", _BOTH, "silu", marks=_FULL, id="vec-4"),
    pytest.param([9, 70], 6, 4, "float16", _BOTH, "silu", marks=_FULL, id="vec-2-async-4-bytes"),
    pytest.param(
        [13, 60], 7, 4, "bfloat16", ["has_initial_state"], "silu", marks=_FULL, id="vec-1-no-async"
    ),
    pytest.param([1] * 300, 256, 4, "bfloat16", _BOTH, "silu", marks=_FULL, id="tokens-a-sequence"),
    pytest.param(
        [1 << 20, 17], 256, 4, "bfloat16", _BOTH, "silu", marks=_FULL, id="chunks-past-grid-y"
    ),
    # A short sequence starting before the chunk must not suppress the next one's head.
    pytest.param(
        [1, 62, 2, 0, 1, 67],
        136,
        4,
        "float16",
        _BOTH,
        "silu",
        marks=_FULL,
        id="short-sequence-past-chunk-end",
    ),
)


@pytest.mark.parametrize("seq_lens, dim, width, dtype, some, activation", _PREFILL)
def test_causal_conv1d(seq_lens, dim, width, dtype, some, activation) -> None:
    call = _prefill_call(
        {"T": dtype, "Tw": dtype},
        D=dim,
        W=width,
        L=width - 1,
        seq_lens=seq_lens,
        activation=activation,
        some=some,
        **({} if "bias" in some else {"bias": None}),
    )
    workload = CausalConv1dFwdCall(call)
    op = CausalConv1dFwdOp(**call.arguments())
    check(workload, op, *workload.gen_inputs(), runs=with_written_inputs(op))


_DECODE = (
    pytest.param(64, 5376, 4, "bfloat16", ["bias"], "silu", marks=_SMOKE, id="bf16-bias"),
    pytest.param(3, 8192, 4, "float16", [], "silu", marks=_SMOKE, id="fp16"),
    pytest.param(5, 100, 3, "bfloat16", ["bias"], None, marks=_FULL, id="width-3-vec-4"),
    pytest.param(4, 6, 4, "bfloat16", [], "silu", marks=_FULL, id="vec-2"),
    pytest.param(2, 7, 2, "float16", ["bias"], "silu", marks=_FULL, id="width-2-vec-1"),
)


@pytest.mark.parametrize("batch, dim, width, dtype, some, activation", _DECODE)
def test_causal_conv1d_update(batch, dim, width, dtype, some, activation) -> None:
    call = manifest_call(
        "CausalConv1dUpdateFwdOp",
        {"T": dtype, "Tw": dtype},
        B=batch,
        D=dim,
        W=width,
        L=width - 1,
        activation=activation,
        some=some,
    )
    workload = CausalConv1dUpdateFwdCall(call)
    op = CausalConv1dUpdateFwdOp(**call.arguments())
    check(workload, op, *workload.gen_inputs(), runs=with_written_inputs(op))


# A dilated filter spans (W - 1) * dilation tokens; a float32 filter widens the arithmetic.
_SERVED_PREFILL = (
    # Float32 filters over bf16 activations, as in the GLM-5.3-Flash KDA convolution.
    pytest.param(
        [1024] * 4,
        2048,
        4,
        1,
        3,
        None,
        "bfloat16",
        "float32",
        ["has_initial_state"],
        marks=_SMOKE,
        id="glm-fp32-filters",
    ),
    pytest.param(
        [100, 900],
        8192,
        3,
        2,
        4,
        None,
        "float16",
        "float16",
        ["has_initial_state"],
        marks=_SMOKE,
        id="dilated-width-3",
    ),
    # A short initialized sequence whose head crosses a chunk boundary; a state wider than the
    # span keeps its columns past it.
    pytest.param(
        [1, 77, 5, 0, 2, 161],
        136,
        4,
        3,
        12,
        8,
        "float16",
        "float32",
        ["bias", "has_initial_state", "cache_indices"],
        marks=_FULL,
        id="dilated-head-past-chunk-end",
    ),
    pytest.param(
        [0, 2, 7, 0, 1, 70],
        264,
        4,
        3,
        9,
        None,
        "bfloat16",
        "bfloat16",
        ["bias", "has_initial_state"],
        marks=_FULL,
        id="dilated-short-and-empty",
    ),
    pytest.param(
        [5, 3, 2, 0, 90],
        40,
        2,
        4,
        4,
        None,
        "bfloat16",
        "bfloat16",
        ["bias"],
        marks=_FULL,
        id="dilated-width-2",
    ),
)


@pytest.mark.parametrize(
    "seq_lens, dim, width, dilation, state_len, pool, dtype, weight_dtype, some", _SERVED_PREFILL
)
def test_causal_conv1d_dilation_and_float32_filters(
    seq_lens, dim, width, dilation, state_len, pool, dtype, weight_dtype, some
) -> None:
    call = _prefill_call(
        {"T": dtype, "Tw": weight_dtype},
        D=dim,
        W=width,
        L=state_len,
        seq_lens=seq_lens,
        dilation=dilation,
        some=some,
        **({} if "bias" in some else {"bias": None}),
        **({} if pool is None else {"P": pool}),
    )
    workload = CausalConv1dFwdCall(call)
    op = CausalConv1dFwdOp(**call.arguments())
    check(workload, op, *workload.gen_inputs(), runs=with_written_inputs(op))


_SERVED_DECODE = (
    # Float32 filters and bias over bfloat16 activations, on a state pool.
    pytest.param(
        64,
        24576,
        4,
        1,
        3,
        256,
        "bfloat16",
        "float32",
        ["bias", "conv_state_indices"],
        marks=_SMOKE,
        id="glm-fp32-filters-pool",
    ),
    pytest.param(
        3, 8192, 4, 3, 9, None, "float16", "float16", [], marks=_SMOKE, id="dilated-no-pool"
    ),
    # A state wider than the span is advanced in its first span columns, the rest untouched.
    pytest.param(
        64,
        10240,
        4,
        3,
        12,
        256,
        "bfloat16",
        "float32",
        ["conv_state_indices"],
        marks=_FULL,
        id="dilated-fp32-wide-state",
    ),
    pytest.param(
        2, 7, 2, 4, 4, None, "float16", "float32", [], marks=_FULL, id="width-2-dilation-4"
    ),
)


@pytest.mark.parametrize(
    "batch, dim, width, dilation, state_len, pool, dtype, weight_dtype, some", _SERVED_DECODE
)
def test_causal_conv1d_update_dilation_and_float32_filters(
    batch, dim, width, dilation, state_len, pool, dtype, weight_dtype, some
) -> None:
    call = manifest_call(
        "CausalConv1dUpdateFwdOp",
        {"T": dtype, "Tw": weight_dtype},
        B=batch,
        D=dim,
        W=width,
        L=state_len,
        dilation=dilation,
        some=some,
        **({} if pool is None else {"P": pool}),
    )
    workload = CausalConv1dUpdateFwdCall(call)
    op = CausalConv1dUpdateFwdOp(**call.arguments())
    check(workload, op, *workload.gen_inputs(), runs=with_written_inputs(op))


@pytest.mark.smoke
def test_causal_conv1d_update_unaligned_state() -> None:
    """A state whose storage starts off a 16-byte boundary is advanced in place all the same."""
    batch, dim, width = 4, 256, 4
    dev, dtype = run_device(), torch.bfloat16
    state = misaligned(torch.randn(batch, dim, width - 1, device=dev, dtype=dtype))
    x = torch.randn(batch, dim, device=dev, dtype=dtype)
    weight = torch.rand(dim, width, device=dev, dtype=dtype) - 0.5
    expected_state = state.clone()
    expected = causal_conv1d_update_ref(x, weight, expected_state)

    got = CausalConv1dUpdateFwdOp()(x, weight, state)

    workload = CausalConv1dUpdateFwdCall(
        manifest_call(
            "CausalConv1dUpdateFwdOp",
            {"T": "bfloat16", "Tw": "bfloat16"},
            B=batch,
            D=dim,
            W=width,
            L=width - 1,
        )
    )
    evidence = workload.verification(x, weight, state, None)
    compare_outputs((got, state), (expected, expected_state), evidence)


@pytest.mark.smoke
@pytest.mark.parametrize(
    "dtype, weight_dtype",
    [("float16", "float16"), ("bfloat16", "float32")],
)
def test_prefill_bias(dtype: str, weight_dtype: str) -> None:
    """A contiguous bias with an offset address preserves outputs and the final state."""
    call = _prefill_call(
        {"T": dtype, "Tw": weight_dtype},
        D=256,
        W=4,
        L=3,
        seq_lens=[7, 65],
        some=["bias", "has_initial_state"],
    )
    workload = CausalConv1dFwdCall(call)
    inputs = list(workload.gen_inputs())
    bias = inputs[4]
    storage = torch.full((bias.numel() + 2,), 123, device=bias.device, dtype=bias.dtype)
    inputs[4] = storage[1:-1]
    inputs[4].copy_(bias)
    assert inputs[4].is_contiguous() and inputs[4].data_ptr() % 16 != 0
    original = storage.clone()
    op = CausalConv1dFwdOp(**call.arguments())

    def run(*args, **keywords):
        result = with_written_inputs(op)(*args, **keywords)
        torch.testing.assert_close(storage, original, rtol=0, atol=0)
        return result

    check(workload, op, *inputs, runs=run)


def _x_layout(x: torch.Tensor, layout: str, row: int) -> tuple[torch.Tensor, torch.Tensor]:
    """*x* (``(Tt, D)``) laid out as *layout*, and the storage the view lies in: ``"columns"``,
    the leading columns of rows *row* elements wide; ``"every-other"``, every other column of
    rows *row* elements wide; ``"expanded"``, x's first row repeated over every token, zero
    elements apart."""
    tokens, dim = x.shape
    if layout in ("columns", "every-other"):
        storage = torch.randn(tokens, row, device=x.device).to(x.dtype)
        view = storage[:, :dim] if layout == "columns" else storage[:, ::2]
        view.copy_(x)
    else:
        storage = x[:1].clone()
        view = storage.expand(tokens, dim)
    return view, storage


@pytest.mark.parametrize(
    "seq_lens, dim, layout, row, some",
    [
        pytest.param(
            [1000, 3, 30],
            10240,
            "columns",
            16480,
            ["has_initial_state", "cache_indices"],
            marks=_SMOKE,
            id="qwen3.8-27b-projection",
        ),
        pytest.param([70, 1, 62], 256, "columns", 262, _BOTH, marks=_FULL, id="vec-2-stride"),
        pytest.param([70, 1, 62], 256, "every-other", 512, _BOTH, marks=_FULL, id="every-other"),
        pytest.param([70, 1, 62], 256, "expanded", 0, _BOTH, marks=_FULL, id="expanded"),
    ],
)
def test_prefill_reads_strided_tokens(seq_lens, dim, layout, row, some) -> None:
    """x as the leading columns of wider rows is read where it lies, and in any other layout
    from a packed copy: outputs and final states match the reference, and the storage x lies
    in stays as it was.

    The cells: Qwen3.8-27B's Gated DeltaNet, whose x is the first 10240 columns of the
    16480-wide input projection, convolved on a state pool; rows 262 elements apart, read in
    two-element vectors, the widest that divides the stride; every other column of 512-wide
    rows, whose tokens lie a row apart but whose channels do not; and an expanded x, whose
    tokens lie zero elements apart.
    """
    call = _prefill_call(
        {"T": "bfloat16", "Tw": "bfloat16"},
        D=dim,
        W=4,
        L=3,
        seq_lens=seq_lens,
        some=some,
        **({"P": 8} if "cache_indices" in some else {}),
        **({} if "bias" in some else {"bias": None}),
    )
    workload = CausalConv1dFwdCall(call)
    inputs = list(workload.gen_inputs())
    inputs[0], storage = _x_layout(inputs[0], layout, row)
    original = storage.clone()
    op = CausalConv1dFwdOp(**call.arguments())

    def run(*args, **keywords):
        result = with_written_inputs(op)(*args, **keywords)
        torch.testing.assert_close(storage, original, rtol=0, atol=0)
        return result

    check(workload, op, *inputs, runs=run)


_POOLED_PREFILL = (
    pytest.param(
        [1, 2, 0, 3, 5, 17, 0, 64, 33, 1, 0],
        264,
        "bfloat16",
        marks=_SMOKE,
        id="short-and-empty",
    ),
    pytest.param([100, 900], 8192, "float16", marks=_SMOKE, id="start-mid-chunk-fp16"),
)


@pytest.mark.parametrize("seq_lens, dim, dtype", _POOLED_PREFILL)
def test_causal_conv1d_reads_and_writes_its_slots_of_a_state_pool(seq_lens, dim, dtype) -> None:
    """Each sequence reads its history from its slot where it starts on a chunk, where it starts
    inside one and where it leaves its tail; an empty sequence keeps its slot's state."""
    call = _prefill_call(
        {"T": dtype, "Tw": dtype},
        D=dim,
        W=4,
        L=3,
        P=32,
        seq_lens=seq_lens,
        some=["bias", "has_initial_state", "cache_indices"],
    )
    workload = CausalConv1dFwdCall(call)
    op = CausalConv1dFwdOp(**call.arguments())
    check(workload, op, *workload.gen_inputs(), runs=with_written_inputs(op))


@pytest.mark.smoke
def test_causal_conv1d_update_advances_its_slots_of_a_state_pool() -> None:
    """Each sequence's state is the pool row its slot names, advanced in place; the other rows
    keep their states."""
    call = manifest_call(
        "CausalConv1dUpdateFwdOp",
        {"T": "bfloat16", "Tw": "bfloat16"},
        B=64,
        D=5376,
        W=4,
        L=3,
        P=256,
        some=["bias", "conv_state_indices"],
    )
    workload = CausalConv1dUpdateFwdCall(call)
    op = CausalConv1dUpdateFwdOp(**call.arguments())
    check(workload, op, *workload.gen_inputs(), runs=with_written_inputs(op))


_DILATED = {"D": 100, "W": 4, "L": 12, "P": 4, "dilation": 3, "activation": None}


@pytest.mark.sm90
@pytest.mark.parametrize(
    "op_type, workload_type, weight, row",
    [
        pytest.param(
            CausalConv1dFwdOp,
            CausalConv1dFwdCall,
            "float32",
            {
                **_DILATED,
                "Tt": 87,
                "seq_lens": [2, 85],
                "history": [1, 0],
                "some": ["bias", "has_initial_state", "cache_indices"],
            },
            marks=[_SMOKE, pytest.mark.cuda_graph(op="CausalConv1dFwdOp")],
            id="prefill",
        ),
        pytest.param(
            CausalConv1dUpdateFwdOp,
            CausalConv1dUpdateFwdCall,
            "float32",
            {**_DILATED, "B": 2, "some": ["bias", "conv_state_indices"]},
            marks=[_FULL, pytest.mark.cuda_graph(op="CausalConv1dUpdateFwdOp")],
            id="decode",
        ),
        pytest.param(
            CausalConv1dUpdateFwdOp,
            CausalConv1dUpdateFwdCall,
            "bfloat16",
            {"B": 1, "D": 10240, "W": 4, "L": 3},
            marks=[_FULL, pytest.mark.cuda_graph(op="CausalConv1dUpdateFwdOp")],
            id="qwen3.8-27b",
        ),
    ],
)
def test_causal_conv1d_graph_replay(op_type, workload_type, weight, row) -> None:
    """Replay reads changed tokens, filters and slots at their captured addresses."""
    call = manifest_call(op_type.__name__, {"T": "bfloat16", "Tw": weight}, **row)
    workload = workload_type(call)
    inputs = workload.gen_inputs()
    slots = inputs[6] if op_type is CausalConv1dFwdOp else inputs[4]
    if slots is not None:
        slots.copy_(slots.roll(1))
    if op_type is CausalConv1dFwdOp:
        bounds, initial = inputs[3], inputs[5]
        bounds.copy_(bounds[-1] - bounds.flip(0))
        initial.logical_not_()
    check_replay(workload, op_type(**call.arguments()), inputs)


_ROLLBACK = (
    pytest.param(
        [4, 1, 0, 3, 2],
        264,
        4,
        1,
        "bfloat16",
        "bfloat16",
        ["bias"],
        marks=_SMOKE,
        id="ragged-with-an-empty-sequence",
    ),
    pytest.param(
        [2, 4, 1],
        100,
        4,
        3,
        "float16",
        "float32",
        [],
        marks=_SMOKE,
        id="dilated-float32-weight",
    ),
    pytest.param(
        [2, 3, 1],
        301,
        3,
        2,
        "bfloat16",
        "float32",
        [],
        marks=_FULL,
        id="odd-channels-one-a-thread",
    ),
)


@pytest.mark.parametrize("seq_lens, dim, width, dilation, dtype, weight_dtype, some", _ROLLBACK)
def test_causal_conv1d_update_verifies_drafts_from_the_accepted_column(
    seq_lens, dim, width, dilation, dtype, weight_dtype, some
) -> None:
    """With num_accepted_tokens, each packed sequence reads its history from the column of its
    last accepted token, a random count in its range, and its first (W - 1) * dilation + q - 1
    columns take the history and its q tokens; an empty sequence keeps its state, the filter
    taps are dilation tokens apart in the activation dtype or float32, and an odd channel
    count puts one channel on a thread."""
    torch.manual_seed(42)
    span = (width - 1) * dilation
    call = manifest_call(
        "CausalConv1dUpdateFwdOp",
        {"T": dtype, "Tw": weight_dtype},
        D=dim,
        W=width,
        L=span + max(seq_lens) - 1,
        P=16,
        Tt=sum(seq_lens),
        seq_lens=seq_lens,
        max_query_len=max(seq_lens),
        dilation=dilation,
        some=["conv_state_indices", "num_accepted_tokens", "query_start_loc", *some],
        **({} if "bias" in some else {"bias": None}),
    )
    workload = CausalConv1dUpdateFwdCall(call)
    op = CausalConv1dUpdateFwdOp(**call.arguments())
    inputs = list(workload.gen_inputs())
    inputs[5] = torch.randint(1, max(seq_lens) + 1, inputs[5].shape, dtype=torch.int32).to(
        inputs[5].device
    )
    check(workload, op, *inputs, runs=with_written_inputs(op))


@pytest.mark.smoke
def test_causal_conv1d_update_resumes_one_token_from_the_accepted_column() -> None:
    """With num_accepted_tokens and one token a sequence in batch order, each sequence reads its
    history from the column of its last accepted token and writes the first (W - 1) columns;
    the columns past them keep their tokens."""
    torch.manual_seed(42)
    call = manifest_call(
        "CausalConv1dUpdateFwdOp",
        {"T": "bfloat16", "Tw": "bfloat16"},
        B=5,
        D=512,
        W=4,
        L=5,
        some=["num_accepted_tokens"],
        bias=None,
    )
    workload = CausalConv1dUpdateFwdCall(call)
    op = CausalConv1dUpdateFwdOp(**call.arguments())
    inputs = list(workload.gen_inputs())
    inputs[5] = torch.randint(1, 4, inputs[5].shape, dtype=torch.int32).to(inputs[5].device)
    check(workload, op, *inputs, runs=with_written_inputs(op))


_PADDED_PREFILL = {
    "D": 264,
    "L": 3,
    "Tt": 92,
    "seq_lens": [1, 2, 0, 3, 5, 17, 0, 64],
    "history": [1, 0] * 4,
}
_PADDED_ROLLBACK = {"D": 264, "L": 6, "Tt": 15, "seq_lens": [4, 1, 0, 3, 2, 4, 1]}


@pytest.mark.parametrize(
    ("op_type", "workload_type", "row", "some", "slots_at"),
    [
        pytest.param(
            CausalConv1dFwdOp,
            CausalConv1dFwdCall,
            _PADDED_PREFILL,
            ["bias", "has_initial_state", "cache_indices"],
            6,
            marks=pytest.mark.smoke,
        ),
        pytest.param(
            CausalConv1dUpdateFwdOp,
            CausalConv1dUpdateFwdCall,
            {"B": 8, "D": 264, "L": 3},
            ["conv_state_indices"],
            4,
            marks=_FULL,
        ),
        # A state row longer than one 128-byte L2 line runs the per-thread decode kernel.
        pytest.param(
            CausalConv1dUpdateFwdOp,
            CausalConv1dUpdateFwdCall,
            {"B": 8, "D": 264, "L": 480},
            ["bias", "conv_state_indices"],
            4,
            marks=_FULL,
        ),
        pytest.param(
            CausalConv1dUpdateFwdOp,
            CausalConv1dUpdateFwdCall,
            {**_PADDED_ROLLBACK, "max_query_len": 4},
            ["conv_state_indices", "num_accepted_tokens", "query_start_loc"],
            4,
            marks=_FULL,
        ),
    ],
    ids=["prefill", "update", "update-long-state", "rollback"],
)
def test_causal_conv1d_skips_the_states_of_negative_slots(
    op_type, workload_type, row, some, slots_at
) -> None:
    """Each convolution kernel writes no state for a slot of -1: the pool's neighbours
    and the slots of the padded sequences keep their states, every other slot ends as in the
    unpadded call."""
    torch.manual_seed(42)
    call = manifest_call(
        op_type.__name__, {"T": "bfloat16", "Tw": "bfloat16"}, W=4, P=16, some=some, **row
    )
    inputs = workload_type(call).gen_inputs()
    op = op_type(**{**call.arguments(), "validate_inputs": True})
    check_padded_slots_skipped(op, inputs, 2, slots_at, [0, 4])


@pytest.mark.smoke
@pytest.mark.in_tree_kernels
def test_causal_conv1d_prefill_refuses_a_ring_past_shared_memory() -> None:
    """A dilated filter lengthens the token ring a block stages in shared memory: dispatch
    refuses a ring past the budget before a build and names the budget."""
    (in_tree,) = Kernel.devices
    call = CausalConv1dCall(
        arch=89,
        sm_count=142,
        smem_budget=BLOCK_SHARED_BYTES_OPT_IN[89],
        dim=256,
        width=4,
        dtype=torch.bfloat16,
        weight_dtype=torch.bfloat16,
        state_len=210,
        dilation=70,
        x_stride=256,
        device=torch.device(in_tree),
    )
    with pytest.raises(
        OpNotAvailableError, match=f"bytes of tokens, past the {BLOCK_SHARED_BYTES_OPT_IN[89]}"
    ):
        CausalConv1dFwdOp(dilation=70).key_for("causal_conv1d", call)


@pytest.mark.smoke
@pytest.mark.in_tree_kernels
def test_causal_conv1d_prefill_refuses_tokens_closer_than_a_row() -> None:
    """A call spec whose x rows lie closer than its channels, the op's own calls never
    among them, is refused before a build: the program would read overlapping rows."""
    (in_tree,) = Kernel.devices
    call = CausalConv1dCall(
        dim=256,
        width=4,
        dtype=torch.bfloat16,
        weight_dtype=torch.bfloat16,
        state_len=3,
        x_stride=0,
        device=torch.device(in_tree),
    )
    with pytest.raises(OpNotAvailableError, match="0 elements apart, closer than its 256"):
        CausalConv1dFwdOp().key_for("causal_conv1d", call)


_RESIDENCY = (
    pytest.param(8192, 3, ([100, 900],), marks=_SMOKE, id="dilated"),
    pytest.param(8192, 1, ([2500, 1000, 500, 96], [200]), marks=_FULL, id="every-token-count"),
)


@pytest.mark.in_tree_kernels
@pytest.mark.parametrize("dim, dilation, runs", _RESIDENCY)
def test_causal_conv1d_prefill_keeps_a_thread_to_its_register_share(dim, dilation, runs) -> None:
    """A build asks ptxas (``__launch_bounds__``) for the one-warp blocks an SM its config's
    register share and token rings allow, and a dilated build for none. One program serves
    every token count, and every call's output and state stay right."""
    props = torch.cuda.get_device_properties(run_device())
    regs, smem = props.regs_per_multiprocessor, props.shared_memory_per_multiprocessor
    op = None
    for seq_lens in runs:
        call = _prefill_call(
            {"T": "float16", "Tw": "float16"},
            D=dim,
            W=4,
            L=3 * dilation,
            seq_lens=seq_lens,
            dilation=dilation,
            some=["has_initial_state"],
            bias=None,
        )
        workload = CausalConv1dFwdCall(call)
        op = op or CausalConv1dFwdOp(**call.arguments())
        check(
            workload,
            op,
            *workload.gen_inputs(),
            runs=with_written_inputs(op),
        )
    (kernel,) = op._entries_built("causal_conv1d").values()
    sources = [program.get_kernel_source() for program in kernel._generation.programs.values()]
    bounds = [b for s in sources for b in re.findall(r"__launch_bounds__\(([\d, ]+)\)", s)]
    cfg = kernel.config
    ring = cfg["stages"] * cfg["seg"] * 32 * cfg["vec"] * 2
    held = 1 if dilation > 1 else min(regs // (32 * 128), smem // ring)
    assert bounds == [f"32, {held}"]


@pytest.mark.smoke
@pytest.mark.in_tree_kernels
def test_causal_conv1d_update_refuses_a_state_past_shared_memory() -> None:
    """A draft verification stages its block's state rows in shared memory, which a long
    enough state outgrows: dispatch refuses the call before a build and names the budget."""
    (in_tree,) = Kernel.devices
    call = CausalConv1dUpdateCall(
        arch=90,
        sm_count=132,
        smem_budget=BLOCK_SHARED_BYTES_OPT_IN[90],
        dim=256,
        width=4,
        dtype=torch.bfloat16,
        weight_dtype=torch.bfloat16,
        state_len=480,
        pooled=True,
        varlen=True,
        rollback=True,
        device=torch.device(in_tree),
    )
    with pytest.raises(
        OpNotAvailableError, match=f"bytes of state, past the {BLOCK_SHARED_BYTES_OPT_IN[90]}"
    ):
        CausalConv1dUpdateFwdOp().key_for("causal_conv1d_update", call)


@pytest.mark.smoke
@pytest.mark.in_tree_kernels
def test_causal_conv1d_update_stages_rows_of_one_cache_line() -> None:
    """A decode step whose state rows each fill one 128-byte L2 line (64 bf16 columns) stages
    them through shared memory."""
    (in_tree,) = Kernel.devices
    spec = CausalConv1dUpdateCall(
        arch=90,
        sm_count=132,
        smem_budget=BLOCK_SHARED_BYTES_OPT_IN[90],
        dim=256,
        width=4,
        dtype=torch.bfloat16,
        weight_dtype=torch.bfloat16,
        state_len=64,
        pooled=True,
        device=torch.device(in_tree),
    )
    assert CausalConv1dUpdateFwdOp().key_for("causal_conv1d_update", spec) == (
        "causal_conv1d_update"
    )


_LONG_STATE = (
    # One column past a 128-byte row: width 2, two channels a thread, no bias, no activation.
    pytest.param(
        2, 6, 2, 1, 65, "float16", "float16", [], None, marks=_SMOKE, id="fp16-width-2-plain"
    ),
    # A state exactly its span; eight channels a thread take two 16-byte bias loads.
    pytest.param(
        3,
        8,
        4,
        152,
        456,
        "bfloat16",
        "float32",
        ["bias"],
        "silu",
        marks=_SMOKE,
        id="span-fp32-filters",
    ),
)


@pytest.mark.in_tree_kernels
@pytest.mark.parametrize(
    "batch, dim, width, dilation, state_len, dtype, weight_dtype, some, activation", _LONG_STATE
)
def test_causal_conv1d_update_holds_a_long_state_in_registers(
    batch, dim, width, dilation, state_len, dtype, weight_dtype, some, activation
) -> None:
    """A decode step whose state rows are longer than one 128-byte L2 line runs the kernel
    that holds each thread's state tokens in registers, and advances its first
    (W - 1) * dilation columns."""
    (in_tree,) = Kernel.devices
    spec = CausalConv1dUpdateCall(
        arch=90,
        sm_count=132,
        smem_budget=BLOCK_SHARED_BYTES_OPT_IN[90],
        dim=dim,
        width=width,
        dtype=getattr(torch, dtype),
        weight_dtype=getattr(torch, weight_dtype),
        state_len=state_len,
        dilation=dilation,
        has_bias="bias" in some,
        silu=activation is not None,
        device=torch.device(in_tree),
    )
    op = CausalConv1dUpdateFwdOp(activation=activation, dilation=dilation)
    assert op.key_for("causal_conv1d_update", spec) == "causal_conv1d_update_register"
    call = manifest_call(
        "CausalConv1dUpdateFwdOp",
        {"T": dtype, "Tw": weight_dtype},
        B=batch,
        D=dim,
        W=width,
        L=state_len,
        dilation=dilation,
        activation=activation,
        some=some,
        **({} if "bias" in some else {"bias": None}),
    )
    workload = CausalConv1dUpdateFwdCall(call)
    op = CausalConv1dUpdateFwdOp(**call.arguments())
    check(workload, op, *workload.gen_inputs(), runs=with_written_inputs(op))


@pytest.mark.smoke
@pytest.mark.parametrize(
    "drafts, layout, padding",
    [
        (False, "token-major", 64),
        (False, "token-major", 1),
        (True, "token-major", 64),
        (True, "token-major", 1),
        (False, "history-major", 64),
    ],
)
def test_causal_conv1d_update_pitched_history(drafts: bool, layout: str, padding: int) -> None:
    """Both pool layouts end at the last live column. Odd x pitches need scalar loads."""
    dev, dim, length = run_device(), 256, 5 if drafts else 3
    pitch = dim * length + 128
    x = torch.randn(8 if drafts else 4, dim + padding, device=dev, dtype=torch.bfloat16)[:, :dim]
    w = torch.randn(dim, 4, device=dev, dtype=x.dtype)
    # Guard slot -1 with one pitch before the six slots. The last slot has no trailing pad.
    buf = torch.randn(7 * pitch - 128, device=dev, dtype=x.dtype)
    strides = (pitch, 1, dim) if layout == "token-major" else (pitch, length, 1)
    state = buf.as_strided((6, dim, length), strides, storage_offset=pitch)
    expected = buf.clone()
    ref = state.contiguous()

    def ints(values):
        return torch.tensor(values, device=dev, dtype=torch.int32)

    slots = ints([5, 1, -1, 0])
    kw = {"conv_state_indices": slots}
    if drafts:
        kw.update(num_accepted_tokens=ints([2, 1, 2, 1]), query_start_loc=ints([0, 2, 4, 6, 8]))
    op = CausalConv1dUpdateFwdOp(max_query_len=2 if drafts else -1)
    y = op(x.contiguous(), w, ref, **kw)
    expected.as_strided(state.shape, state.stride(), storage_offset=pitch).copy_(ref)
    actual = op(x, w, state, **kw)
    live = (slots >= 0).repeat_interleave(2 if drafts else 1)
    assert torch.equal(actual[live], y[live])
    assert torch.equal(buf, expected)


@pytest.mark.smoke
@pytest.mark.parametrize("batch, drafts", [(1, False), (4, False), (4, True)])
def test_causal_conv1d_update_history_first_pool(batch: int, drafts: bool) -> None:
    """A pool stored history first has a slot stride smaller than a slot's extent."""
    tokens, length = (2, 5) if drafts else (1, 3)
    x = torch.randn(batch * tokens, 256, device=run_device(), dtype=torch.bfloat16)
    w = torch.randn(256, 4, device=x.device, dtype=x.dtype)
    state = torch.randn(length, batch, 256, device=x.device, dtype=x.dtype).permute(1, 2, 0)
    ref = state.contiguous()
    kw = {}
    if drafts:
        kw = {
            "conv_state_indices": torch.tensor([2, 0, 3, 1], device=x.device, dtype=torch.int32),
            "num_accepted_tokens": torch.tensor([2, 1, 2, 1], device=x.device, dtype=torch.int32),
            "query_start_loc": torch.arange(0, 9, 2, device=x.device, dtype=torch.int32),
        }
    op = CausalConv1dUpdateFwdOp(max_query_len=2 if drafts else -1)
    expected = op(x, w, ref, **kw)
    actual = op(x, w, state, **kw)
    assert torch.equal(actual, expected)
    assert torch.equal(state, ref)


@pytest.mark.smoke
@pytest.mark.parametrize(
    "strides, message",
    [
        # Slot 0's last column is slot 1's first.
        pytest.param((1024, 1, 512), "conv_state must not overlap itself", id="overlapping-slots"),
        pytest.param(
            (1536, 2, 512),
            "dense channels or history",
            marks=pytest.mark.in_tree_kernels,
            id="neither-axis-dense",
        ),
    ],
)
def test_causal_conv1d_update_refuses_unsafe_history(
    strides: tuple[int, int, int], message: str
) -> None:
    """Refuse unsupported views before writing any history or padding."""
    buf = torch.randn(6 * 1536, device=run_device(), dtype=torch.bfloat16)
    state = buf.as_strided((6, 256, 3), strides)
    before = buf.clone()
    x = torch.randn(6, 256, device=buf.device, dtype=buf.dtype)
    w = torch.randn(256, 4, device=buf.device, dtype=buf.dtype)
    with pytest.raises(ValueError, match=message):
        CausalConv1dUpdateFwdOp()(x, w, state)
    assert torch.equal(buf, before)


@pytest.mark.smoke
@pytest.mark.parametrize("drafts", [False, True])
def test_causal_conv1d_update_product_rounding(drafts: bool) -> None:
    device = run_device()

    def rand(*shape):
        return torch.randn(*shape, device=device, dtype=torch.bfloat16)

    d = 256
    state = rand(5, 4, d).transpose(1, 2)
    initial = state.clone()
    x, w = rand(2, d), rand(d, 4)
    slots = torch.tensor([4, 1], device=device, dtype=torch.int32)
    kw = {"conv_state_indices": slots}
    if drafts:
        kw.update(
            query_start_loc=torch.arange(3, device=device, dtype=torch.int32),
            num_accepted_tokens=torch.ones_like(slots),
        )
    op = CausalConv1dUpdateFwdOp(
        activation=None, round_products=True, max_query_len=1 if drafts else -1
    )
    actual = op(x, w, state, **kw)
    window = torch.cat((initial[slots, :, :3], x.unsqueeze(-1)), dim=-1)
    expected = (window * w).float().sum(-1).bfloat16()
    assert torch.equal(actual, expected)
    initial[slots, :, :3] = window[:, :, 1:]
    assert torch.equal(state, initial)

"""The H200 kernels behind kda calls: selection, tuning and internals."""

import functools

import pytest
import torch

from tests.ops.linear_attention_helpers import (
    GLM_FLAGS,
    check_kda,
    check_strided_equals_packed,
    one_wave_heads,
    projection_columns,
    raw_gate_workload,
    strong_decays,
)
from tests.state_pool_guard import (
    pooled_call,
)
from tests.workload_test_base import check
from tileops._kernels.kernel_base import Kernel
from tileops.backend import OpNotAvailableError
from tileops.contracts.linear_attention import KDACall
from tileops.linear_attention import KDAFwdOp
from tileops.validation.workloads.linear_attention.kda import KDAFwdCall, KDAFwdWorkload
from tileops.validation.workloads.workload_base import manifest_call
from tileops_nvidia_h200.constants import BLOCK_SHARED_BYTES_OPT_IN
from tileops_nvidia_h200.linear_attention import chunk_prefill, chunk_prepare_split, chunk_programs
from tileops_nvidia_h200.linear_attention.chunk_prefill import run_chunk_prefill
from tileops_nvidia_h200.linear_attention.chunk_prepare_split import split_prepare_program
from tileops_nvidia_h200.linear_attention.chunk_prepare_tensor_core import fast_prepare_serves
from tileops_nvidia_h200.linear_attention.kda import prefill_chunk as kda_prefill


@pytest.fixture
def chunk_prefill_runs(monkeypatch) -> list:
    """The calls the KDA chunked prefill makes to ``run_chunk_prefill``, one entry each."""
    runs = []

    def counted(*args, **kwargs):
        runs.append(1)
        return run_chunk_prefill(*args, **kwargs)

    monkeypatch.setattr(kda_prefill, "run_chunk_prefill", counted)
    return runs


@pytest.fixture
def fast_prepare_builds(monkeypatch) -> list:
    """The calls the split preparation makes to ``fast_prepare_program``, one entry each: the
    call's strides, its last operand. Starts from an empty program cache."""
    builds = []
    split_prepare_program.cache_clear()
    fast = chunk_prepare_split.fast_prepare_program

    def counted(*args, **kwargs):
        builds.append(args[-1])
        return fast(*args, **kwargs)

    monkeypatch.setattr(chunk_prepare_split, "fast_prepare_program", counted)
    return builds


@pytest.mark.smoke
@pytest.mark.sm90
@pytest.mark.in_tree_kernels
def test_kda_sm90_given_gate_lean_preparation_matches_reference(monkeypatch) -> None:
    """The referenced SM90 preparation in its lean form, which the plan picks only for tens of
    thousands of packed sequences, forced here on whole chunks and partial ones."""
    plan = chunk_prefill.launch_plan
    prepare = chunk_programs.chunk_prepare_program
    built = []

    def lean_plan(*args, **kwargs):
        found = plan(*args, **kwargs)
        return None if found is None else (True, found[1])

    def counted(*args, **kwargs):
        built.append((kwargs["lean"], kwargs.get("referenced")))
        return prepare(*args, **kwargs)

    monkeypatch.setattr(chunk_prefill, "launch_plan", lean_plan)
    monkeypatch.setattr(chunk_programs, "chunk_prepare_program", counted)
    torch.manual_seed(42)
    check_kda(1, 0, 4, 128, torch.bfloat16, sequence_lengths=(50, 120, 130))
    assert built == [(True, True)]


@pytest.mark.smoke
@pytest.mark.in_tree_kernels
def test_kda_prefill_refuses_what_no_kernel_serves() -> None:
    """A value axis wider than the key axis: the chunk-local half stages a value tile in
    buffers sized for a key tile."""
    call = KDACall(
        batch=1,
        seq_len=256,
        sequences=1,
        heads=4,
        value_heads=4,
        dim_k=64,
        dim_v=128,
        dtype=torch.bfloat16,
        scale=128**-0.5,
        sm_count=132,
        arch=90,
        calibration=None,
        smem_budget=0,
        device=torch.device(*Kernel.devices),
    )
    with pytest.raises(ValueError, match="K and V other than"):
        KDAFwdOp().key_for("kda", call)


@pytest.mark.sm90
@pytest.mark.in_tree_kernels
@pytest.mark.parametrize(
    ("raw", "dtype", "split"),
    [
        pytest.param(False, torch.bfloat16, False, marks=pytest.mark.smoke, id="given-gate-bf16"),
        pytest.param(False, torch.float16, True, marks=pytest.mark.smoke, id="given-gate-fp16"),
        pytest.param(True, torch.bfloat16, True, marks=pytest.mark.full, id="raw-gate"),
    ],
)
def test_kda_sm90_chunk_prefill_splits_the_preparation_of_raw_and_fp16_gates(
    raw: bool, dtype: torch.dtype, split: bool, monkeypatch
) -> None:
    """On SM90 a bf16 given gate's chunks are prepared in the one centred launch; a raw gate's
    and an fp16 given gate's in the split FP32 launches. All match the recurrence."""
    torch.manual_seed(42)
    built = []

    def counted(*args, **kwargs):
        built.append(1)
        return split_prepare_program(*args, **kwargs)

    monkeypatch.setattr(chunk_prepare_split, "split_prepare_program", counted)
    flags = {"use_qk_l2norm_in_kernel": True, "use_gate_in_kernel": raw}
    name = "bfloat16" if dtype == torch.bfloat16 else "float16"
    call = manifest_call(
        "KDAFwdOp",
        {"T": name},
        some=["A_log", "dt_bias"] if raw else [],
        B=1,
        S=256,
        H=4,
        HV=4,
        K=128,
        V=128,
        **flags,
    )
    workload = KDAFwdCall(call)
    check(workload, KDAFwdOp(**flags), *workload.gen_inputs())
    assert bool(built) == split


@pytest.mark.smoke
@pytest.mark.in_tree_kernels
# Each architecture's budget at the wider state: the chunk plan's bytes grow with the width.
@pytest.mark.parametrize(
    "arch,budget", [(arch, BLOCK_SHARED_BYTES_OPT_IN[arch]) for arch in (80, 89, 90)]
)
def test_kda_raw_gate_prefill_uses_chunk_path(arch: int, budget: int) -> None:
    (in_tree,) = Kernel.devices
    dim = 128
    call = KDACall(
        batch=16,
        seq_len=256,
        sequences=16,
        heads=16,
        value_heads=16,
        dim_k=dim,
        dim_v=dim,
        dtype=torch.bfloat16,
        scale=dim**-0.5,
        gate_in_kernel=True,
        sm_count=132,
        arch=arch,
        smem_budget=budget,
        device=torch.device(in_tree),
    )
    assert KDAFwdOp().key_for("kda", call) == "kda_chunk_prefill"


@pytest.mark.smoke
@pytest.mark.in_tree_kernels
def test_kda_raw_gate_prefill_refuses_more_sequences_than_its_state_walk_holds() -> None:
    """28,000 two-token sequences of a raw gate at width 128 on SM90: the chunk kernel's
    state walk does not fit and the one-CTA prefill takes no raw gate."""
    (in_tree,) = Kernel.devices
    call = KDACall(
        batch=1,
        seq_len=56000,
        sequences=28000,
        heads=1,
        value_heads=1,
        dim_k=128,
        dim_v=128,
        dtype=torch.bfloat16,
        scale=128**-0.5,
        gate_in_kernel=True,
        sm_count=132,
        arch=90,
        smem_budget=BLOCK_SHARED_BYTES_OPT_IN[90],
        device=torch.device(in_tree),
    )
    with pytest.raises(OpNotAvailableError):
        KDAFwdOp().key_for("kda", call)


_pooled = functools.partial(pooled_call, "KDAFwdOp", KDAFwdCall)


# Enough (sequence, value head) pairs for the one-kernel prefill on any SM89 device.
_FUSED_HEADS = 64


@pytest.mark.smoke
@pytest.mark.in_tree_kernels
@pytest.mark.parametrize(
    ("dtype", "batch", "seq_len", "sequences", "key"),
    [
        pytest.param(
            torch.float16, 132, 64, 132, "kda_fused_prefill", id="fp16-64-tokens-132-pairs"
        ),
        pytest.param(torch.float16, 132, 65, 132, "kda_chunk_prefill", id="fp16-65-tokens"),
        pytest.param(torch.float16, 133, 64, 133, "kda_chunk_prefill", id="fp16-133-pairs"),
        pytest.param(
            torch.float16, 1, 132 * 64, 132, "kda_fused_prefill", id="fp16-packed-64-on-average"
        ),
        pytest.param(
            torch.float16, 1, 132 * 64 + 1, 132, "kda_chunk_prefill", id="fp16-packed-past-64"
        ),
        pytest.param(torch.bfloat16, 132, 64, 132, "kda_chunk_prefill", id="bf16"),
    ],
)
def test_kda_sm90_given_gate_prefill_walks_one_cta_for_one_chunk_in_one_wave(
    dtype: torch.dtype, batch: int, seq_len: int, sequences: int, key: str
) -> None:
    """On SM90 an fp16 given-gate prefill takes the one-CTA prefill only while its sequences
    average at most one 64-token chunk and its (sequence, value head) pairs fit one wave of the
    device's SMs; bf16 given gates take the chunk-parallel prefill. One value head makes the
    pairs the sequences."""
    call = KDACall(
        batch=batch,
        seq_len=seq_len,
        sequences=sequences,
        heads=1,
        value_heads=1,
        dim_k=128,
        dim_v=128,
        dtype=dtype,
        scale=128**-0.5,
        varlen=batch != sequences,
        l2norm=True,
        sm_count=132,
        arch=90,
        calibration=None,
        smem_budget=BLOCK_SHARED_BYTES_OPT_IN[90],
        device=torch.device(*Kernel.devices),
    )
    assert KDAFwdOp(use_qk_l2norm_in_kernel=True).key_for("kda", call) == key


@pytest.mark.sm90
@pytest.mark.smoke
@pytest.mark.in_tree_kernels
def test_kda_sm90_fp16_one_cta_prefill_forms_a_strong_chunk_per_pair(chunk_prefill_runs) -> None:
    """Sequences of one chunk in one wave of value heads take the SM90 fp16 one-CTA prefill; a
    chunk whose decay overflows fp16 rows centred on it takes per-pair entries beside centred
    ones."""
    torch.manual_seed(42)
    workload = KDAFwdWorkload(4, 64, one_wave_heads(4), 128, torch.float16)
    q, k, v, g, beta, state = workload.gen_inputs()
    g = g.clone()
    g[1] = torch.empty_like(g[1]).uniform_(*strong_decays(g.dtype))
    check(workload, KDAFwdOp(use_qk_l2norm_in_kernel=True), q, k, v, g, beta, state)
    assert not chunk_prefill_runs


# Sequence lengths whose chunk counts differ (one is empty) and lengths of two chunks each.
_UNEVEN = [100, 0, 37, 64]


@pytest.mark.in_tree_kernels
@pytest.mark.parametrize(
    ("state_v_first", "dtype", "chunked"),
    [
        pytest.param(
            False,
            torch.bfloat16,
            False,
            marks=[pytest.mark.sm89, pytest.mark.smoke],
            id="uneven-chunks-sm89-key-major",
        ),
        pytest.param(
            False,
            torch.bfloat16,
            True,
            marks=[pytest.mark.sm90, pytest.mark.smoke],
            id="uneven-chunks-sm90-key-major",
        ),
        pytest.param(
            False,
            torch.float16,
            False,
            marks=[pytest.mark.sm90, pytest.mark.smoke],
            id="uneven-chunks-fp16-sm90-key-major",
        ),
        pytest.param(
            True,
            torch.bfloat16,
            False,
            marks=[pytest.mark.sm89, pytest.mark.full],
            id="uneven-chunks-sm89-value-major",
        ),
        pytest.param(
            True,
            torch.bfloat16,
            True,
            marks=[pytest.mark.sm90, pytest.mark.full],
            id="uneven-chunks-sm90-value-major",
        ),
        pytest.param(
            True,
            torch.float16,
            False,
            marks=[pytest.mark.sm90, pytest.mark.full],
            id="uneven-chunks-fp16-sm90-value-major",
        ),
    ],
)
def test_kda_prefill_updates_its_slots_of_a_state_pool(
    state_v_first: bool,
    dtype: torch.dtype,
    chunked: bool,
    chunk_prefill_runs,
) -> None:
    """Packed sequences start from and end in their slots, in either state layout; an empty
    sequence leaves its slot as it was. Enough (sequence, value head) pairs for the one-CTA
    walk of each sequence on SM89; on SM90 the chunk-parallel prefill serves bf16 given gates,
    and the one-CTA walk fp16 ones of at most one chunk a sequence on average in one wave,
    carrying the longest sequence's state across its two chunks."""
    torch.manual_seed(42)
    flags = {"state_v_first": state_v_first, "use_qk_l2norm_in_kernel": True}
    heads = one_wave_heads(len(_UNEVEN)) if dtype == torch.float16 else _FUSED_HEADS
    workload = _pooled(
        dtype,
        some=("cu_seqlens", "cu_seqlens_cpu"),
        B=1,
        S=sum(_UNEVEN),
        seq_lens=_UNEVEN,
        H=4,
        HV=heads,
        K=128,
        V=128,
        P=12,
        **flags,
    )
    check(workload, KDAFwdOp(**flags), *workload.gen_inputs())
    assert bool(chunk_prefill_runs) == chunked


@pytest.mark.smoke
@pytest.mark.in_tree_kernels
def test_kda_refuses_a_packed_token_over_an_empty_sequence() -> None:
    """One packed token over two sequences leaves one empty: the decode reads one token and one
    state a row, so the op refuses the call instead of pairing a slot with the wrong token."""
    torch.manual_seed(42)
    workload = _pooled(
        torch.bfloat16,
        some=("cu_seqlens",),
        B=1,
        S=1,
        seq_lens=[0, 1],
        H=2,
        HV=4,
        K=128,
        V=128,
        P=8,
        state_v_first=True,
    )
    inputs = workload.gen_inputs()
    with pytest.raises(OpNotAvailableError, match="one token a sequence"):
        KDAFwdOp(state_v_first=True)(*inputs[:10], state_indices=inputs[10])


@pytest.mark.sm90
@pytest.mark.in_tree_kernels
@pytest.mark.parametrize(
    ("row", "flags", "dtype", "layout"),
    [
        # GLM-5.3-Flash at batch 1: q, k and v the 24576 columns of the convolution output, g
        # and beta packed.
        pytest.param(
            {"S": 1000, "H": 64, "HV": 64, "P": 2},
            GLM_FLAGS,
            torch.bfloat16,
            "qkv",
            marks=pytest.mark.smoke,
            id="glm-5.3-flash",
        ),
        # Given fp16 gates on 256 chunk heads take the one-launch preparation.
        pytest.param(
            {"S": 1000, "H": 16, "HV": 16, "P": 2},
            {"use_qk_l2norm_in_kernel": True},
            torch.float16,
            "all",
            marks=pytest.mark.smoke,
            id="fp16-given-gate",
        ),
        # A bounded gate's fast preparation reads all five where they lie.
        pytest.param(
            {"S": 500, "H": 8, "HV": 16, "P": 2},
            GLM_FLAGS,
            torch.bfloat16,
            "all",
            marks=pytest.mark.full,
            id="bounded-grouped",
        ),
        # Unnormalized grouped rows take the one-launch preparation, which reads q and k where
        # they lie.
        pytest.param(
            {"S": 1000, "H": 8, "HV": 16, "P": 2},
            {"use_gate_in_kernel": True},
            torch.bfloat16,
            "all",
            marks=pytest.mark.full,
            id="grouped-unnormalized",
        ),
        # Unnormalized 64-wide rows keep the split launches: the Gram and WY passes read q
        # and k where they lie, the off-diagonal pass in 128-thread CTAs on 128 chunk heads
        # and, on 256, in its concurrent form.
        pytest.param(
            {"S": 500, "H": 8, "HV": 16, "K": 64, "V": 64, "P": 2},
            {"use_gate_in_kernel": True},
            torch.bfloat16,
            "all",
            marks=pytest.mark.full,
            id="unnormalized-split",
        ),
        pytest.param(
            {"S": 1000, "H": 8, "HV": 16, "K": 64, "V": 64, "P": 2},
            {"use_gate_in_kernel": True},
            torch.bfloat16,
            "all",
            marks=pytest.mark.full,
            id="unnormalized-split-concurrent",
        ),
        # Packed sequences on 42 chunk heads, few enough that normalized unbounded rows keep the
        # split launches; 6 heads leave a staged norm block across two tokens.
        pytest.param(
            {
                "S": 302,
                "seq_lens": [200, 100, 2],
                "some": ("cu_seqlens", "cu_seqlens_cpu"),
                "H": 6,
                "HV": 6,
                "P": 4,
            },
            {**GLM_FLAGS, "lower_bound": None},
            torch.bfloat16,
            "all",
            marks=pytest.mark.full,
            id="packed",
        ),
        # 2 heads over 1001 tokens: rows the staged norm does not tile. Their 32 chunk heads
        # keep the split launches, whose gate pass reads a given fp16 gate where it lies.
        pytest.param(
            {"S": 1001, "H": 2, "HV": 2, "P": 2},
            {"use_qk_l2norm_in_kernel": True},
            torch.float16,
            "all",
            marks=pytest.mark.full,
            id="unstaged-norm",
        ),
    ],
)
def test_kda_prefill_reads_projection_columns_in_place(
    row: dict, flags: dict, dtype: torch.dtype, layout: str, fast_prepare_builds
) -> None:
    """q, k and v as columns of one wide tensor, and with *layout* ``"all"`` g and beta of
    another: outputs and states match the reference and, bit for bit, the call on packed
    copies; neither wide tensor changes. The bounded gate's fast preparation reads q in place."""
    torch.manual_seed(42)
    row = dict(row)
    gate = ("A_log", "dt_bias") if flags.get("use_gate_in_kernel") else ()
    some = (*row.pop("some", ()), *gate)
    workload = _pooled(dtype, some=some, **{"B": 1, "K": 128, "V": 128, **row}, **flags)
    inputs = workload.gen_inputs()
    op = KDAFwdOp(**workload.call.arguments())
    q, k, v, g, beta, *rest = inputs
    q, k, v = projection_columns([q, k, v], 0)
    wide = [q._base]
    if layout == "all":
        beta, g = projection_columns([beta, g], 16)
        wide.append(beta._base)
    before = [t.clone() for t in wide]
    strided = (q, k, v, g, beta, *rest)
    check_strided_equals_packed(op, strided)

    def run(*args, **keywords):
        out = op(*args, **keywords)
        assert all(torch.equal(t, b) for t, b in zip(wide, before, strict=True))
        return out

    check(workload, op, *strided, runs=run)
    # Only the bounded gate builds the fast preparation, and then over the strided q.
    assert any(strides[0] is not None for strides in fast_prepare_builds) == (
        flags.get("lower_bound") is not None
    )


@pytest.mark.smoke
@pytest.mark.in_tree_kernels
def test_kda_fast_preparation_serves_only_bounded_normalized_bfloat16_128_wide_calls() -> None:
    """The fast preparation takes raw gates with a lower bound of at least -9 over normalized
    bfloat16 rows, 128-wide keys and values, at most 255 sequences and a moderate scale."""
    served = {
        "num_seqs": 255,
        "dim_k": 128,
        "dim_v": 128,
        "dtype": "bfloat16",
        "scale": 128**-0.5,
        "l2norm": True,
        "lower_bound": -9.0,
    }
    assert fast_prepare_serves(**served)
    for declined in (
        {"num_seqs": 256},
        {"dim_k": 64},
        {"dim_v": 64},
        {"dtype": "float16"},
        {"l2norm": False},
        {"scale": 2.0**32},
        {"lower_bound": None},
        {"lower_bound": -9.5},
    ):
        assert not fast_prepare_serves(**{**served, **declined}), declined


@pytest.mark.sm90
@pytest.mark.smoke
@pytest.mark.in_tree_kernels
def test_kda_fast_preparation_without_dt_bias_adds_none(fast_prepare_builds) -> None:
    """Without dt_bias the fast preparation's program adds no bias to the raw gate."""
    torch.manual_seed(7)
    workload, op = raw_gate_workload(1, 65, 128, -5.0, ["initial_state"])
    check(workload, op, *workload.gen_inputs())
    assert fast_prepare_builds


@pytest.mark.sm90
@pytest.mark.smoke
@pytest.mark.in_tree_kernels
def test_kda_fast_preparation_keeps_entries_across_strongly_decayed_blocks(
    fast_prepare_builds,
) -> None:
    """At the lowest bound served, entries of adjacent tokens in two blocks keep their value.

    With A_log = dt_bias = 0 the log decay is -9 sigmoid(g): -9 for every token except every
    16th from token 16, which does not decay. Its entry with the token before it is O(1),
    although the two blocks' references lie more than 2^126 apart."""
    torch.manual_seed(7)
    workload, op = raw_gate_workload(1, 256, 128, -9.0, ["initial_state", "dt_bias"])
    inputs = list(workload.gen_inputs())
    # sigmoid(20) is 1 and sigmoid(-100) is 0, each to within 3e-9.
    inputs[3].fill_(20.0)
    inputs[3][:, 16::16] = -100.0
    inputs[8].zero_()
    inputs[9].zero_()
    check(workload, op, *inputs)
    assert fast_prepare_builds

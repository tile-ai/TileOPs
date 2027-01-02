"""The H200 kernels behind gqa_varlen calls: selection, tuning and internals."""

import re

import pytest
import torch

from tests.workload_test_base import check
from tileops.attention import GQAVarlenFwdOp
from tileops.backend import OpNotAvailableError
from tileops.validation.workloads.attention.gqa.varlen import GQAVarlenFwdWorkload
from tileops.validation.workloads.device import run_device
from tileops_nvidia_h200.attention.varlen_common import VarlenKernel


def _padded(inputs: tuple) -> tuple:
    """A workload's inputs padded to the op's eleven forward arguments."""
    return tuple(inputs) + (None,) * (11 - len(inputs))


def _kernel(op: GQAVarlenFwdOp, inputs: tuple):
    """The ``gqa_varlen`` kernel *op* serves a workload's *inputs* with."""
    padded = _padded(inputs)
    return op.kernel_for("gqa_varlen", lambda: op._varlen_call(padded))


def _launched_rows(op: GQAVarlenFwdOp, inputs: tuple) -> int:
    """Query rows a tile of the program the warp-specialized kernel launched for *inputs*:
    64 a consumer warpgroup, read from the program's thread count."""
    kernel = _kernel(op, inputs)
    program = kernel.program(kernel._compile, *kernel._program_facts(inputs[0], inputs[1]))
    threads = re.search(r"__launch_bounds__\((\d+)", program.jit.get_kernel_source())
    return 64 * (int(threads.group(1)) // 128 - 1)


@pytest.mark.smoke
@pytest.mark.sm90
@pytest.mark.filterwarnings("error:Autotune:RuntimeWarning")
@pytest.mark.in_tree_kernels
def test_varlen_tuned_window_large_batch(uncached_tuning, monkeypatch) -> None:
    """Hopper window attention must retain valid packed inputs when tuning large batches, and
    launch the tuner's program."""
    compile_program = VarlenKernel._compile
    launch_compiles = []

    def record_compile(kernel, config):
        launch_compiles.append(config)
        return compile_program(kernel, config)

    monkeypatch.setattr(VarlenKernel, "_compile", record_compile)
    batch = 449
    workload = GQAVarlenFwdWorkload(
        batch, [2] * batch, [4] * batch, 2, 1, 64, True, 64, -1, torch.float16
    )
    op = GQAVarlenFwdOp(is_causal=True, window_size_left=64)
    op.request_tune()
    check(workload, op, *workload.gen_inputs())
    assert not launch_compiles, "launch should reuse the autotuner's compiled winner"


_RAGGED = ([129, 65, 6, 0, 300], [33, 131, 2, 0, 400])
_EMPTY_KV = ([65, 129, 128], [129, 65, 0])
_BATCH_64 = (([0, 1, 17, 130] * 16)[:64], ([0, 200, 17, 130] * 16)[:64])
_BATCH_65 = (([0, 1, 17, 130] * 17)[:65], ([0, 200, 17, 130] * 17)[:65])
_SOFTCAP = {"sm_scale": 0.125, "softcap": 5.0}


@pytest.mark.sm90
@pytest.mark.parametrize(
    "q_lens, kv_lens, is_causal, options, key, dim",
    [
        # Wide calls: three consumer warpgroups at head dim 64, two at 128.
        pytest.param(
            *_RAGGED, True, {}, "gqa_varlen_ws", 64, marks=pytest.mark.smoke, id="causal-ragged-64"
        ),
        pytest.param(
            *_RAGGED,
            True,
            {},
            "gqa_varlen_ws",
            128,
            marks=pytest.mark.smoke,
            id="causal-ragged-128",
        ),
        pytest.param(
            *_EMPTY_KV,
            False,
            _SOFTCAP,
            "gqa_varlen_ws",
            64,
            marks=pytest.mark.full,
            id="bidirectional-softcap-empty-kv-64",
        ),
        pytest.param(
            *_EMPTY_KV,
            False,
            _SOFTCAP,
            "gqa_varlen_ws",
            128,
            marks=pytest.mark.full,
            id="bidirectional-softcap-empty-kv-128",
        ),
        # No KV at all: TMA needs an extent, so the general kernel serves.
        pytest.param(
            [4, 128],
            [0, 0],
            True,
            {},
            "gqa_varlen",
            128,
            marks=pytest.mark.full,
            id="all-kv-empty-128",
        ),
        # More requests than the warp-specialized kernel's shared prefix holds.
        pytest.param(
            [1] * 449,
            [1] * 449,
            True,
            {},
            "gqa_varlen",
            128,
            marks=pytest.mark.full,
            id="batch-449-128",
        ),
        # Narrow calls of ranked (64) and unranked (65) requests, on the four-stage program
        # at head dim 64 and the two-stage one at 128.
        pytest.param(
            *_BATCH_64, True, {}, "gqa_varlen_ws", 64, marks=pytest.mark.full, id="batch-64-64"
        ),
        pytest.param(
            *_BATCH_65, True, {}, "gqa_varlen_ws", 128, marks=pytest.mark.full, id="batch-65-128"
        ),
        # A rotated width of 10 rotates an odd number of pairs per half.
        pytest.param(
            [256, 130],
            [300, 130],
            True,
            {"pos_encoding_mode": "rope", "rotary_dim": 10},
            "gqa_varlen_ws",
            128,
            marks=pytest.mark.full,
            id="rope-odd-half-128",
        ),
    ],
)
def test_varlen_ws_dims_serve_ragged_requests_on_sm90(
    q_lens: list[int], kv_lens: list[int], is_causal: bool, options: dict, key: str, dim: int
) -> None:
    """Partial tiles, q_len > kv_len, and empty requests on the one-head warp-specialized
    kernel: a group of 3 does not divide a warpgroup's rows, so no packed program serves."""
    workload = GQAVarlenFwdWorkload(
        len(q_lens), q_lens, kv_lens, 6, 2, dim, is_causal, -1, -1, torch.float16, **options
    )
    op = GQAVarlenFwdOp(is_causal=is_causal, **options)
    inputs = workload.gen_inputs()
    assert op.key_for("gqa_varlen", op._varlen_call(_padded(inputs))) == key
    check(workload, op, *inputs)


@pytest.mark.sm90
@pytest.mark.in_tree_kernels
@pytest.mark.parametrize(
    "q_lens, kv_lens, heads, heads_kv, dim, is_causal, wl, wr, dtype, options",
    [
        # One KV head a query head and no mask, as vision encoders attend: partial query and
        # key tiles, q_len > kv_len, and an empty request.
        pytest.param(
            [129, 65, 6, 0, 300],
            [33, 131, 2, 0, 400],
            4,
            4,
            72,
            False,
            -1,
            -1,
            torch.bfloat16,
            {},
            marks=pytest.mark.smoke,
            id="d72-bidirectional",
        ),
        # A group of 2 divides a warpgroup's rows: the packed program, whose tiles hold whole
        # 64-channel boxes, must leave the call to the one-head program.
        pytest.param(
            [129, 65, 6, 0, 300],
            [33, 131, 2, 0, 400],
            4,
            2,
            72,
            True,
            -1,
            -1,
            torch.float16,
            {},
            marks=pytest.mark.smoke,
            id="d72-causal",
        ),
        pytest.param(
            [130, 70],
            [200, 70],
            6,
            2,
            72,
            False,
            64,
            32,
            torch.bfloat16,
            {},
            marks=pytest.mark.full,
            id="d72-window",
        ),
        # Under 64 channels: one 48-channel tile.
        pytest.param(
            [129, 65],
            [200, 65],
            6,
            2,
            40,
            False,
            -1,
            -1,
            torch.bfloat16,
            {},
            marks=pytest.mark.full,
            id="d40",
        ),
        # Fused RoPE on a head padded to one 48-channel tile.
        pytest.param(
            [129, 65],
            [200, 65],
            6,
            2,
            40,
            True,
            -1,
            -1,
            torch.float16,
            {"pos_encoding_mode": "rope"},
            marks=pytest.mark.full,
            id="d40-rope",
        ),
        # A 32-channel edge (24 channels and 8 zeros) beside the 64-channel boxes.
        pytest.param(
            [129, 65],
            [200, 65],
            6,
            2,
            88,
            True,
            -1,
            -1,
            torch.float16,
            {},
            marks=pytest.mark.full,
            id="d88",
        ),
        # A multiple of 16 that 64 does not divide: a 32-channel edge with no padding.
        pytest.param(
            [129, 65],
            [200, 65],
            6,
            2,
            96,
            True,
            -1,
            -1,
            torch.bfloat16,
            {},
            marks=pytest.mark.full,
            id="d96",
        ),
        # A 64-channel edge (56 channels and 8 zeros) under a 128-byte swizzle.
        pytest.param(
            [129, 65],
            [200, 65],
            6,
            2,
            120,
            False,
            -1,
            -1,
            torch.bfloat16,
            {},
            marks=pytest.mark.full,
            id="d120",
        ),
    ],
)
def test_varlen_ws_serves_head_dims_off_the_contraction_step_on_sm90(
    q_lens: list[int],
    kv_lens: list[int],
    heads: int,
    heads_kv: int,
    dim: int,
    is_causal: bool,
    wl: int,
    wr: int,
    dtype: torch.dtype,
    options: dict,
) -> None:
    """A TMA row is a multiple of 16 bytes, a 16-bit WGMMA contracts 16 channels a step, and
    TMA fills a box past a tensor's last channel with zeros: on SM90 the warp-specialized
    kernel serves head dims of 8-channel steps on tiles padded to the WGMMA step."""
    workload = GQAVarlenFwdWorkload(
        len(q_lens), q_lens, kv_lens, heads, heads_kv, dim, is_causal, wl, wr, dtype, **options
    )
    op = GQAVarlenFwdOp(is_causal=is_causal, window_size_left=wl, window_size_right=wr, **options)
    inputs = workload.gen_inputs()
    assert op.key_for("gqa_varlen", op._varlen_call(_padded(inputs))) == "gqa_varlen_ws"
    check(workload, op, *inputs)


@pytest.mark.sm90
@pytest.mark.in_tree_kernels
@pytest.mark.parametrize(
    "q_lens, kv_lens, heads, heads_kv, dim, dtype, options",
    [
        # Requests that fill whole 192-row tiles and partial ones on a 64-channel block and a
        # 16-channel edge (8 channels and 8 zeros).
        pytest.param(
            [256, 512],
            [256, 512],
            4,
            4,
            72,
            torch.bfloat16,
            {},
            marks=pytest.mark.smoke,
            id="d72-bidirectional",
        ),
        # The causal ranking claims items of 192 rows; a group of 2 still leaves the call to
        # the one-head program, as its head has an edge.
        pytest.param(
            [256, 512],
            [256, 512],
            4,
            2,
            72,
            torch.float16,
            {"is_causal": True},
            marks=pytest.mark.smoke,
            id="d72-causal",
        ),
        # q_len > kv_len, a request shorter than a tile and an empty request in a wide call.
        pytest.param(
            [700, 65, 0, 450],
            [500, 900, 0, 450],
            4,
            4,
            72,
            torch.bfloat16,
            {},
            marks=pytest.mark.full,
            id="d72-ragged",
        ),
        # Causal masks aligned to the end of keys longer than the queries.
        pytest.param(
            [700, 300],
            [900, 300],
            4,
            2,
            72,
            torch.float16,
            {"is_causal": True},
            marks=pytest.mark.full,
            id="d72-causal-offset",
        ),
        # Windows long enough that a row's maximum rises after its first key tiles, which the
        # running partial sums must take as a correction.
        pytest.param(
            [600, 330],
            [700, 330],
            4,
            4,
            72,
            torch.bfloat16,
            {"window_size_left": 100, "window_size_right": 50},
            marks=pytest.mark.full,
            id="d72-window",
        ),
        pytest.param(
            [600, 330],
            [700, 330],
            4,
            4,
            72,
            torch.bfloat16,
            {"has_sinks": True},
            marks=pytest.mark.full,
            id="d72-sinks",
        ),
        # A whole 64-channel block, no edge; RoPE rotates each warpgroup's 64 rows.
        pytest.param(
            [700, 65, 450],
            [500, 900, 450],
            4,
            4,
            64,
            torch.float16,
            {"pos_encoding_mode": "rope"},
            marks=pytest.mark.full,
            id="d64-rope",
        ),
        # One part padded to 64 channels (56 and 8 zeros).
        pytest.param(
            [700, 450],
            [500, 450],
            4,
            4,
            56,
            torch.bfloat16,
            {},
            marks=pytest.mark.full,
            id="d56",
        ),
        # An edge of 16 channels with no padding.
        pytest.param(
            [700, 450],
            [500, 450],
            4,
            4,
            80,
            torch.bfloat16,
            {"is_causal": True},
            marks=pytest.mark.full,
            id="d80-causal",
        ),
    ],
)
def test_varlen_ws_runs_three_consumer_warpgroups_on_long_requests_on_sm90(
    q_lens: list[int],
    kv_lens: list[int],
    heads: int,
    heads_kv: int,
    dim: int,
    dtype: torch.dtype,
    options: dict,
) -> None:
    """SM90's register file leaves three consumer warpgroups too few registers for P beside the
    scores and the output, so with three consumer warpgroups each reads P from shared memory
    through an SS WGMMA."""
    options = dict(options)
    is_causal = options.pop("is_causal", False)
    wl = options.pop("window_size_left", -1)
    wr = options.pop("window_size_right", -1)
    has_sinks = options.pop("has_sinks", False)
    workload = GQAVarlenFwdWorkload(
        len(q_lens),
        q_lens,
        kv_lens,
        heads,
        heads_kv,
        dim,
        is_causal,
        wl,
        wr,
        dtype,
        has_sinks=has_sinks,
        **options,
    )
    op = GQAVarlenFwdOp(is_causal=is_causal, window_size_left=wl, window_size_right=wr, **options)
    inputs = workload.gen_inputs()
    check(workload, op, *inputs)
    assert _launched_rows(op, inputs) == 192


@pytest.mark.sm90
@pytest.mark.smoke
@pytest.mark.in_tree_kernels
def test_varlen_ws_keeps_two_consumers_for_short_requests_on_sm90() -> None:
    """Tiles of three 64-row consumer warpgroups pad short requests more than tiles of two, so a
    call of short requests keeps two. The d72-bidirectional case of
    test_varlen_ws_serves_head_dims_off_the_contraction_step_on_sm90 checks its output."""
    q_lens, kv_lens = [129, 65, 6, 0, 300], [33, 131, 2, 0, 400]
    workload = GQAVarlenFwdWorkload(
        len(q_lens), q_lens, kv_lens, 4, 4, 72, False, -1, -1, torch.bfloat16
    )
    assert _launched_rows(GQAVarlenFwdOp(), workload.gen_inputs()) == 128


@pytest.mark.sm90
@pytest.mark.in_tree_kernels
@pytest.mark.parametrize(
    "q_lens, kv_lens, options, reason",
    [
        # Fused RoPE rotates one query tile, and head dim 72 spans a box and an edge.
        pytest.param(
            [4, 128],
            [4, 128],
            {"pos_encoding_mode": "rope", "rotary_dim": 72},
            "fuses RoPE only into a head held in one tile",
            marks=pytest.mark.smoke,
            id="rope",
        ),
        # No key in the call: TMA has no extent to load.
        pytest.param(
            [4, 128],
            [0, 0],
            {},
            "does not serve an empty KV sequence",
            marks=pytest.mark.full,
            id="no-keys",
        ),
        # More requests than the warp-specialized kernel's shared prefix holds.
        pytest.param(
            [1] * 449,
            [1] * 449,
            {},
            "serves at most 448 sequences",
            marks=pytest.mark.full,
            id="batch-449",
        ),
    ],
)
def test_varlen_refuses_head_dim_72_where_the_ws_kernel_cannot_before_building(
    q_lens: list[int], kv_lens: list[int], options: dict, reason: str
) -> None:
    """The general kernel contracts the head dim 16 channels at a time, so a head dim-72 call
    the warp-specialized kernel refuses has no kernel."""
    workload = GQAVarlenFwdWorkload(
        len(q_lens), q_lens, kv_lens, 4, 4, 72, True, -1, -1, torch.bfloat16, **options
    )
    op = GQAVarlenFwdOp(is_causal=True, **options)
    with pytest.raises(OpNotAvailableError, match=reason):
        op(*workload.gen_inputs())
    assert not op._entries_built("gqa_varlen")


@pytest.mark.sm90
@pytest.mark.in_tree_kernels
@pytest.mark.smoke
@pytest.mark.parametrize(
    "q_lens, keys, heads, heads_kv, key",
    [
        # A group dividing 64 rows runs the packed program.
        pytest.param(
            [1] * 63 + [1024], 4096, 32, 8, "gqa_varlen_packed_ws", id="decodes-and-chunk"
        ),
        # A group of 3 does not divide a warpgroup's rows; one head a tile.
        pytest.param([1] * 8, 4096, 24, 8, "gqa_varlen_ws", id="group-3"),
    ],
)
def test_varlen_selects_the_packed_program_for_groups_dividing_a_warpgroup(
    q_lens: list[int], keys: int, heads: int, heads_kv: int, key: str
) -> None:
    """On SM90 a call whose group divides a warpgroup's 64 rows runs the program that packs a
    KV head's group into its tiles; other calls keep one head a tile."""
    q = torch.empty(sum(q_lens), heads, 128, device=run_device(), dtype=torch.bfloat16)
    k = torch.empty(keys, heads_kv, 128, device=run_device(), dtype=torch.bfloat16)
    cu = torch.zeros(len(q_lens) + 1, device=run_device(), dtype=torch.int32)
    op = GQAVarlenFwdOp(is_causal=True)
    call = op._varlen_call((q, k, k, cu, cu, *([None] * 6)))
    assert op.key_for("gqa_varlen", call) == key


@pytest.mark.sm90
@pytest.mark.in_tree_kernels
@pytest.mark.smoke
def test_varlen_one_op_selects_packed_programs_by_call() -> None:
    """One op moves between the packed program's variants as its calls change: decodes may
    split by chunk and run as short requests; long requests do neither."""
    op = GQAVarlenFwdOp(is_causal=True)
    calls = (
        ([1, 1], [3000, 2000], (True, False, False)),
        ([512, 512], [1024, 2048], (False, True, False)),
    )
    for q_lens, kv_lens, facts in (*calls, calls[0]):
        workload = GQAVarlenFwdWorkload(2, q_lens, kv_lens, 64, 8, 64, True, -1, -1, torch.bfloat16)
        inputs = workload.gen_inputs()
        check(workload, op, *inputs)
        kernel = _kernel(op, inputs)
        kernel = getattr(kernel, "__self__", kernel)
        assert kernel._program_facts(inputs[0], inputs[1]) == facts
    assert {key[1:] for key in kernel._generation.programs} == {facts for *_, facts in calls}

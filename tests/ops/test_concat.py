import pytest
import torch

from tests.compile_contract import register_compile_contract
from tests.workload_test_base import check
from tileops._utils.utils import device_facts
from tileops.indexing import ConcatFwdOp
from tileops.validation.workloads.device import run_device
from tileops.validation.workloads.indexing import ConcatWorkload, TransposedConcatWorkload
from tileops.validation.workloads.workload_base import manifest_call
from tileops_nvidia_h200.indexing.concat import _GROUP, _THREADS, ConcatKernel

_BF16, _FP16, _FP32 = "bfloat16", "float16", "float32"
_SMOKE = pytest.mark.smoke
_FULL = pytest.mark.full
# One case per dtype and per copy path: whole 16-byte reads, narrower vectors, one or several
# vectors per thread, rows that end inside a column tile, one input, several launches, and
# empty elements.
_CASES = (
    # Two inputs that each fill whole column tiles, along a negative dim: the MTP decode-4 row.
    pytest.param([[4, 5120], [4, 5120]], -1, [_BF16] * 2, marks=_SMOKE, id="bf16-tiles"),
    # Each input's row ends inside a column tile.
    pytest.param([[3, 40], [3, 24]], 1, [_FP16] * 2, marks=_SMOKE, id="fp16-tails"),
    pytest.param([[2, 3, 8], [2, 5, 8]], 1, [_FP32] * 2, marks=_SMOKE, id="fp32-middle-dim"),
    # Rows whose one-vector CTAs are all resident and outnumber the SMs: 16-byte vectors,
    # doubled to four per thread, where the launch fits the SMs.
    pytest.param([[32, 5120], [32, 5120]], -1, [_BF16] * 2, marks=_FULL, id="bf16-resident-rows"),
    # A resident launch of 1-element 2-byte vectors: four per thread, each an element store.
    pytest.param([[8, 4097], [8, 3]], 1, [_BF16] * 2, marks=_FULL, id="bf16-2-byte-resident"),
    # Rows whose one-vector CTAs are all resident and outnumber the SMs at two vectors, where
    # the next doubling removes no CTA: two vectors per thread.
    pytest.param(
        [[80, 1032], [80, 1032]], -1, [_BF16] * 2, marks=_FULL, id="bf16-resident-no-removal"
    ),
    # A launch just beyond one resident wave: the float32 input keeps one 16-byte vector and
    # the bfloat16 input doubles to two, which brings the launch within the wave; there both
    # double to the cap of eight, with more CTAs than SMs left.
    pytest.param(
        [[136, 4096], [136, 4096]], -1, [_FP32, _BF16], marks=_FULL, id="wave-then-cap-eight"
    ),
    # The MTP draft row: its CTAs are all resident at once, so each thread copies eight
    # vectors, the last ones past the input's row end.
    pytest.param(
        [[64, 5120], [64, 5120]], -1, [_BF16] * 2, marks=_FULL, id="bf16-eight-per-thread"
    ),
    # Widths that make a vector 8 bytes, on more one-vector CTAs than SMs: two per thread, each
    # an 8-byte store, the second one past the row end in the last tile.
    pytest.param([[32, 1036], [32, 1044]], 1, [_BF16] * 2, marks=_FULL, id="bf16-8-byte-vectors"),
    # Widths that make a vector 4 bytes: four per thread, each a 4-byte store of two elements.
    pytest.param([[32, 1034], [32, 1030]], 1, [_BF16] * 2, marks=_FULL, id="bf16-4-byte-vectors"),
    # bfloat16 and float16 promote to a float32 output: 8-byte reads, two per thread, converted.
    pytest.param(
        [[20, 1200], [20, 1032], [20, 8]], -1, [_BF16, _FP16, _BF16], marks=_FULL, id="promote"
    ),
    # float16 and float32 promote to float32: the float16 input takes twice the float32
    # input's vectors a thread, so each input's tiles take its own count.
    pytest.param(
        [[256, 4096], [256, 4096]],
        -1,
        [_FP16, _FP32],
        marks=_FULL,
        id="mixed-reads-per-thread",
    ),
    # Along dim 0 the output is one row.
    pytest.param([[5], [7]], 0, [_FP32] * 2, marks=_FULL, id="rank-1"),
    # One input: a launch with one tensor slot.
    pytest.param([[4, 16]], 1, [_BF16], marks=_FULL, id="single"),
    # More inputs than one launch takes.
    pytest.param(
        [[3, 2], [3, 1], [3, 4], [3, 3], [3, 1], [3, 9]], -1, [_FP16] * 6, marks=_FULL, id="six"
    ),
    # An empty element inside the first launch, and one alone after it.
    pytest.param(
        [[4, 8], [4, 0], [4, 8], [4, 8], [4, 0]], 1, [_BF16] * 5, marks=_FULL, id="empty-element"
    ),
    # More rows than the grid's y extent holds, each a whole number of lines: a second launch
    # of column tiles takes the last row.
    pytest.param([[65536, 64], [65536, 64]], 1, [_BF16] * 2, marks=_FULL, id="rows-past-grid-y"),
    # Rows of whole 16-byte vectors that end inside a line, past one resident wave, copied by
    # CTAs over the flat output. A CTA holds at least one warp and each row takes one, so 16385
    # rows pass one wave on any device of up to 256 SMs holding 64 warps each.
    # Rows of one vector: a vector's row is its position.
    pytest.param([[16385, 8]], 1, [_FP16], marks=_FULL, id="flat-one-vector-rows"),
    # Runs that cross rows and all four inputs, the last run partial.
    pytest.param(
        [[16385, 4], [16385, 12], [16385, 8], [16385, 4]],
        1,
        [_FP32] * 4,
        marks=_FULL,
        id="flat-four-inputs",
    ),
    # bfloat16 and float16 rows past one wave that are not whole groups: per-row tiles of
    # 8-byte reads, not the widening program's 16-byte reads.
    pytest.param(
        [[16385, _GROUP // 2], [16385, 3 * _GROUP // 2]],
        1,
        [_BF16, _FP16],
        marks=_FULL,
        id="widen-part-groups",
    ),
    # Five bfloat16 and float16 inputs past one wave: more than one launch takes, so per-row
    # tiles in two launches.
    pytest.param(
        [[16385, _GROUP]] * 5, 1, [_BF16, _FP16, _BF16, _FP16, _BF16], marks=_FULL, id="widen-five"
    ),
    # Rows that end inside a line, with more output elements than a 32-bit offset reaches: the
    # flat program's element addresses.
    pytest.param(
        [[262144, 4104], [262144, 4096]],
        1,
        [_BF16] * 2,
        marks=pytest.mark.nightly,
        id="flat-past-32-bit-offsets",
    ),
)


@pytest.mark.parametrize("S, dim, D", _CASES)
def test_concat(S, dim, D) -> None:
    call = manifest_call("ConcatFwdOp", {"D": D}, S=S, dim=dim)
    workload = ConcatWorkload(call)
    check(workload, ConcatFwdOp(**call.arguments()), *workload.gen_inputs())


def _checked_launches(call, monkeypatch) -> list[tuple[str, tuple]]:
    """Check the op on *call*'s inputs, and return each launch's program build and facts."""
    workload = ConcatWorkload(call)
    launches = []
    program = ConcatKernel.program

    def record(self, build, *facts):
        launches.append((build.__name__, facts))
        return program(self, build, *facts)

    monkeypatch.setattr(ConcatKernel, "program", record)
    check(workload, ConcatFwdOp(**call.arguments()), *workload.gen_inputs())
    return launches


@pytest.mark.in_tree_kernels
@pytest.mark.parametrize(
    "widths",
    [
        # Two inputs: each vector is read from the input its column picks.
        pytest.param([8, 24], marks=_SMOKE, id="two-inputs"),
        # One input: a vector's row is its position.
        pytest.param([8], marks=_FULL, id="one-input"),
    ],
)
def test_concat_flat_rows_within_one_wave_at_four(widths, monkeypatch) -> None:
    """float16 rows that end inside a line, one row past the flat program's default vectors a
    thread for every resident thread: past one wave at the default and within it at twice
    that, which every launch takes. The last run is partial."""
    props = torch.cuda.get_device_properties(run_device())
    resident_threads = props.multi_processor_count * props.max_threads_per_multi_processor
    vectors = sum(widths) // 8
    rows = resident_threads * ConcatKernel._FLAT_PER_THREAD // vectors + 1
    S = [[rows, w] for w in widths]
    call = manifest_call("ConcatFwdOp", {"D": [_FP16] * len(widths)}, S=S, dim=1)
    launches = _checked_launches(call, monkeypatch)
    doubled = ("_compile_flat", (len(widths), 2 * ConcatKernel._FLAT_PER_THREAD))
    assert launches and all((name, facts[:2]) == doubled for name, facts in launches), launches


@pytest.mark.in_tree_kernels
@pytest.mark.parametrize(
    "S, dim, fixed",
    [
        # Along the last dimension the flat program compiles in the inputs' widths, 1 and 3
        # vectors of 8 float16 elements, and the output width.
        pytest.param([[2048, 8], [2048, 24]], -1, (((1, 3), 4),), marks=_SMOKE, id="last-dim"),
        # Along an earlier dimension the same vectors keep runtime widths.
        pytest.param([[2048, 1, 8], [2048, 3, 8]], 1, (), marks=_FULL, id="middle-dim"),
    ],
)
def test_concat_flat_compiled_widths(S, dim, fixed, monkeypatch) -> None:
    """float16 inputs *S*, rows that end inside a line on more one-vector CTAs than one wave,
    joined along *dim*: the flat program compiles in *fixed*, its ``(widths, total)``, or
    none."""
    call = manifest_call("ConcatFwdOp", {"D": [_FP16] * len(S)}, S=S, dim=dim)
    launches = _checked_launches(call, monkeypatch)
    assert [name for name, _ in launches] == ["_compile_flat"], launches
    assert launches[0][1][3:] == fixed, launches


@pytest.mark.in_tree_kernels
@pytest.mark.parametrize(
    "dtypes, widths",
    [
        # bfloat16 around float16: each group is widened by the dtype of the input it is read from.
        # Rows of 2, 1 and 3 groups: each input's row offset scales by its own width.
        pytest.param([_BF16, _FP16, _BF16], [2, 1, 3], marks=_SMOKE, id="three-inputs"),
        # Four inputs, float16 first: every slot reads.
        pytest.param([_FP16, _BF16, _FP16, _BF16], [1, 1, 1, 1], marks=_FULL, id="four-inputs"),
        # An empty float16 input promotes one bfloat16 input: a group's row is its position.
        pytest.param([_BF16, _FP16], [1, 0], marks=_FULL, id="one-bf16-input"),
        # An empty bfloat16 input promotes one float16 input.
        pytest.param([_FP16, _BF16], [1, 0], marks=_FULL, id="one-f16-input"),
    ],
)
def test_concat_widen_rows(dtypes, widths, monkeypatch) -> None:
    """bfloat16 and float16 rows of *widths* whole groups, promoted to float32, one row past one
    resident wave of per-row tiles, which every launch widens with read-only loads: the call
    fits in L2. The last run is partial."""
    props = torch.cuda.get_device_properties(run_device())
    wave = props.multi_processor_count * props.max_threads_per_multi_processor // _THREADS
    rows = wave // sum(1 for w in widths if w) + 1
    S = [[rows, w * _GROUP] for w in widths]
    call = manifest_call("ConcatFwdOp", {"D": dtypes}, S=S, dim=1)
    launches = _checked_launches(call, monkeypatch)
    widen = ("_compile_widen", False)
    assert launches and all((name, facts[1]) == widen for name, facts in launches), launches


# The bytes a row of bfloat16 and float16 inputs of 1024 elements each reads and writes: 2 x 1024
# 2-byte elements in, 2048 4-byte ones out.
_WIDE_ROW_BYTES = 2 * 1024 * 2 + 2048 * 4


@pytest.mark.in_tree_kernels
@pytest.mark.parametrize(
    "rows, widths, program",
    [
        # Within half of L2: per-row tiles.
        pytest.param(
            lambda l2: l2 // 2 // _WIDE_ROW_BYTES + 1,
            [1024, 1024],
            ("_compile", None),
            marks=_SMOKE,
            id="within-l2",
        ),
        # Inputs and output past the device's L2: the widening program, read evict-last.
        pytest.param(
            lambda l2: 2 * l2 // _WIDE_ROW_BYTES + 1,
            [1024, 1024],
            ("_compile_widen", True),
            marks=_FULL,
            id="past-l2",
        ),
        # A bfloat16 input of 1024 elements fewer than 2**31: the widening program, its element
        # offsets at the top of the 32-bit range.
        pytest.param(
            lambda l2: 2**21 - 1,
            [1024, _GROUP],
            ("_compile_widen", True),
            marks=[_FULL, pytest.mark.large_memory],
            id="near-32-bit-offsets",
        ),
        # A bfloat16 input of more elements than a 32-bit offset reaches: per-row tiles.
        pytest.param(
            lambda l2: 2**21 + 1,
            [1024, _GROUP],
            ("_compile", None),
            marks=[_FULL, pytest.mark.large_memory],
            id="past-32-bit-offsets",
        ),
    ],
)
def test_concat_widen_dispatch(rows, widths, program, monkeypatch) -> None:
    """A bfloat16 and a float16 input of *widths*, promoted to float32, past one resident wave of
    per-row tiles, with ``rows(l2)`` rows on a device of ``l2`` bytes of L2; every launch takes
    *program*: its build, and for a widening launch its evict-last read."""
    l2 = torch.cuda.get_device_properties(run_device()).L2_cache_size
    S = [[rows(l2), w] for w in widths]
    call = manifest_call("ConcatFwdOp", {"D": [_BF16, _FP16]}, S=S, dim=1)
    launches = _checked_launches(call, monkeypatch)
    # A widening launch's second fact is its evict-last read; per-row launches state none.
    seen = [(name, facts[1] if name == "_compile_widen" else None) for name, facts in launches]
    assert seen and all(launch == program for launch in seen), launches


@pytest.mark.in_tree_kernels
@pytest.mark.parametrize(
    "S, dim, fixed",
    [
        # Along the last dimension each per-row launch compiles its inputs' widths, the output
        # width and its first column in, 640 vectors of 8 bfloat16 elements an input, and
        # computes offsets in int32.
        pytest.param(
            [[4, 5120], [4, 5120]],
            -1,
            [((640, 640), 1280, 0, "int32")],
            marks=_SMOKE,
            id="last-dim",
        ),
        # Along dim 0 the widths hold the token count: the launch keeps them at runtime.
        pytest.param([[4, 5120], [2, 5120]], 0, [None], marks=_SMOKE, id="dim-0"),
        # A 1-D concat joins token counts: its only dimension keeps runtime widths too.
        pytest.param([[37], [41]], -1, [None], marks=_SMOKE, id="1-d"),
        # Five inputs take two launches; the second starts at the fifth input's column.
        pytest.param(
            [[4, 128]] * 5,
            -1,
            [((16, 16, 16, 16), 80, 0, "int32"), ((16,), 80, 64, "int32")],
            marks=_FULL,
            id="last-dim-two-launches",
        ),
    ],
)
def test_concat_rows_compiled_widths(S, dim, fixed, monkeypatch) -> None:
    """bfloat16 inputs *S* joined along *dim*; each per-row launch compiles in *fixed*, its
    ``(widths, total, first column, offset type)``, or none."""
    call = manifest_call("ConcatFwdOp", {"D": [_BF16] * len(S)}, S=S, dim=dim)
    launches = _checked_launches(call, monkeypatch)
    seen = [
        (*facts[2], facts[3]) if len(facts) > 2 else None
        for name, facts in launches
        if name == "_compile"
    ]
    assert seen == fixed, launches


@pytest.mark.in_tree_kernels
@pytest.mark.parametrize(
    "S, bits",
    [
        pytest.param([[32, 1036], [32, 1044]], 64, marks=_SMOKE, id="8-byte-vectors"),
        pytest.param([[32, 1034], [32, 1030]], 32, marks=_FULL, id="4-byte-vectors"),
    ],
)
def test_concat_rows_compiled_widths_vector_reads(S, bits, monkeypatch) -> None:
    """bfloat16 inputs *S* joined along dim 1, whose vectors are *bits* wide: the compiled-width
    program reads each input's vector in one load of that width."""
    sources = []
    program = ConcatKernel.program

    def record(self, build, *facts):
        kernel = program(self, build, *facts)
        sources.append(kernel.get_kernel_source())
        return kernel

    monkeypatch.setattr(ConcatKernel, "program", record)
    call = manifest_call("ConcatFwdOp", {"D": [_BF16] * 2}, S=S, dim=1)
    workload = ConcatWorkload(call)
    check(workload, ConcatFwdOp(**call.arguments()), *workload.gen_inputs())
    assert len(sources) == 1, sources
    assert sources[0].count(f"tl::load_global_{bits}_conditional(") == len(S), sources[0]


@pytest.mark.in_tree_kernels
@pytest.mark.parametrize(
    "extra, per_thread",
    [
        # At eight vectors a thread the launch has as many CTAs as the thread limit admits on
        # the device at once: every thread copies eight vectors.
        pytest.param(0, 8, marks=_SMOKE, id="eight-vectors-within-thread-capacity"),
        # Two CTAs more at eight: the launch keeps one 16-byte vector a thread.
        pytest.param(1, 1, marks=_FULL, id="past-thread-capacity"),
    ],
)
def test_concat_rows_thread_capacity(extra, per_thread, monkeypatch) -> None:
    """Two bfloat16 inputs joined along dim 0, each row eight CTAs of 16-byte vectors at one
    vector a thread, with *extra* rows past half the CTAs the thread limit admits on the device;
    every launch copies *per_thread* vectors a thread."""
    device = device_facts(torch.device(run_device()).index)
    if not (device.hbm_latency and device.cta_interval):
        pytest.skip("the device profile holds no DRAM latency or CTA start interval")
    capacity = device.sm_count * (device.threads_per_sm // _THREADS)
    rows = capacity // 2 + extra
    call = manifest_call("ConcatFwdOp", {"D": [_BF16] * 2}, S=[[rows, 8192]] * 2, dim=0)
    launches = _checked_launches(call, monkeypatch)
    expected = ("_compile", ((per_thread,) * 2,))
    assert launches and all((name, facts[1:]) == expected for name, facts in launches), launches


@pytest.mark.smoke
@pytest.mark.in_tree_kernels
def test_concat_rows_without_profile_facts(monkeypatch) -> None:
    """Two float16 inputs of 4096 columns joined along dim 1, past one resident wave of
    one-vector CTAs and within it at eight, on a device whose profile holds no DRAM latency or
    CTA start interval: every launch keeps one 16-byte vector a thread."""
    target = ConcatKernel.build_target

    def unprofiled(self):
        return target.func(self)._replace(hbm_latency=0.0, cta_interval=0.0)

    monkeypatch.setattr(ConcatKernel, "build_target", property(unprofiled))
    props = torch.cuda.get_device_properties(run_device())
    capacity = props.multi_processor_count * (props.max_threads_per_multi_processor // _THREADS)
    # Eight CTAs a row at one vector a thread and two at eight.
    rows = capacity // 2 - 1
    call = manifest_call("ConcatFwdOp", {"D": [_FP16] * 2}, S=[[rows, 4096]] * 2, dim=1)
    launches = _checked_launches(call, monkeypatch)
    seen = [facts[1] for name, facts in launches if name == "_compile"]
    assert seen == [(1, 1)], launches


@pytest.mark.in_tree_kernels
@pytest.mark.parametrize(
    "extra, per_thread",
    [
        # At four vectors a thread the launch holds seven eighths of the device's thread slots
        # at once, 14 CTAs of 16 an SM: every thread copies four vectors.
        pytest.param(0, 4, marks=_SMOKE, id="four-vectors-at-crowded-share"),
        # One row more is held at once past that share: the launch takes two vectors a thread.
        pytest.param(1, 2, marks=_FULL, id="past-crowded-share"),
    ],
)
def test_concat_rows_crowded_share(extra, per_thread, monkeypatch) -> None:
    """Two float16 inputs of 4096 columns joined along dim 1, one CTA each a row at four vectors
    a thread, with *extra* rows past seven eighths of the CTAs the thread limit admits on the
    device; every launch copies *per_thread* vectors a thread."""
    device = device_facts(torch.device(run_device()).index)
    if not (device.hbm_latency and device.cta_interval):
        pytest.skip("the device profile holds no DRAM latency or CTA start interval")
    capacity = device.sm_count * (device.threads_per_sm // _THREADS)
    rows = 7 * capacity // 16 + extra
    call = manifest_call("ConcatFwdOp", {"D": [_FP16] * 2}, S=[[rows, 4096]] * 2, dim=1)
    launches = _checked_launches(call, monkeypatch)
    seen = [facts[1] for name, facts in launches if name == "_compile"]
    assert seen == [(per_thread,) * 2], launches


@pytest.mark.smoke
def test_concat_follows_each_call_shape() -> None:
    """One op joins each call's own shapes: new rows and widths, then the first call again."""
    op = ConcatFwdOp(-1)
    for S in ([[3, 40], [3, 24]], [[4, 5120], [4, 5120]], [[3, 40], [3, 24]]):
        workload = ConcatWorkload(manifest_call("ConcatFwdOp", {"D": [_FP16] * 2}, S=S, dim=-1))
        check(workload, op, *workload.gen_inputs())


@pytest.mark.smoke
def test_concat_strided_elements() -> None:
    """Elements that are transposed views are joined by their logical elements."""
    call = manifest_call("ConcatFwdOp", {"D": [_BF16] * 2}, S=[[3, 40], [3, 24]], dim=1)
    workload = TransposedConcatWorkload(call)
    check(workload, ConcatFwdOp(1), *workload.gen_inputs())


@pytest.mark.smoke
def test_concat_rejects_an_integer_element() -> None:
    """The signature takes float16, bfloat16 and float32 elements only."""
    tensors = [torch.zeros(2, 3, device=run_device(), dtype=torch.int32) for _ in range(2)]
    with pytest.raises(ValueError):
        ConcatFwdOp(1)(tensors)


register_compile_contract(ConcatFwdOp)


@pytest.mark.smoke
@pytest.mark.usefixtures("isolated_dynamo")
def test_concat_compiles_cold() -> None:
    """A cold ``fullgraph=True`` compile joins the elements as the eager op does."""
    call = manifest_call("ConcatFwdOp", {"D": [_BF16, _FP16]}, S=[[3, 40], [3, 24]], dim=-1)
    workload = ConcatWorkload(call)
    op = ConcatFwdOp(-1)
    check(workload, op, *workload.gen_inputs(), runs=torch.compile(op, fullgraph=True))

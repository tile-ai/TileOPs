"""What ``bench.Runner.compare`` promises a bench file.

Only the test of an accelerator other than CUDA times a kernel.
"""

import dataclasses
import inspect
import math
from types import SimpleNamespace

import pytest
import torch
from torch._inductor.exc import InductorError, TritonMissing

from benchmarks import conftest
from benchmarks.baselines import compiled_reference, vllm_state_lines
from tileops._utils.device import current_accelerator_type
from tileops.backend import OpNotAvailableError
from tileops.backend import _registry as registry
from tileops.manifest import load_adts, load_manifest
from tileops.manifest._signature import parse_signature
from tileops.norm import RMSNormFwdOp
from tileops.validation import api as bench
from tileops.validation import timing
from tileops.validation._cases import Entry, default_binder
from tileops.validation.api import private_inputs
from tileops.validation.outcomes import UNAVAILABLE_PROPERTY
from tileops.validation.report import BenchmarkReport
from tileops.validation.timing import Sample
from tileops.validation.workloads import calls as call_workloads
from tileops.validation.workloads.device import (
    run_device,
    run_device_available,
    torch_compile_unavailable,
)
from tileops.validation.workloads.numerics import Exact, Unestablished

pytestmark = pytest.mark.smoke


class SumFwdOp:
    """Stands in for the manifest op of that name: the runner reads its class name."""

    def __call__(self, x):
        return x * 2

    def eval_roofline(self):
        return 1.0, 1.0

    def roof_key(self):
        return None


class NotAManifestOp(SumFwdOp):
    """A wrapper of the kind a benchmark must not report under."""


def _signature(name):
    """The manifest signature of *name*, which binds the case's inputs as the op's ``forward``."""
    return parse_signature(name, load_manifest()[name], load_adts())


def _case(
    *,
    reference=lambda x: x * 2,
    binder=default_binder,
    count_copies=False,
    calls=None,
    evidence=None,
):
    def reference_counted(*inputs):
        if calls is not None:
            calls.append("reference")
        return reference(*inputs)

    workload = SimpleNamespace(
        gen_inputs=lambda: (torch.ones(4),),
        ref_program=reference_counted,
        verification=lambda *inputs: evidence or Exact(atol=0, rtol=0),
        arguments=dict,
    )
    call = SimpleNamespace(
        tensors={"input": ((4,), "float32")},
        params={"dim": [0]},
        signature=_signature("SumFwdOp"),
        written=frozenset(),
    )
    return bench.Case("probe", call, lambda _call: workload, Entry(count_copies, binder))


def _out_of_memory(*_):
    raise torch.OutOfMemoryError("out of memory")


@pytest.fixture
def timed(monkeypatch):
    """Record every bench_kernel call, answered with one sample, and every recorded row."""
    runs, rows = [], []

    def bench_kernel(run, args=(), reset=None, count_copies=False, start_block=None, **_):
        runs.append(
            SimpleNamespace(
                run=run, args=args, reset=reset, count_copies=count_copies, start_block=start_block
            )
        )
        return [Sample(device_busy_ms=1.0, latency_ms=1.0, n_kernels=1)]

    monkeypatch.setattr(bench, "bench_kernel", bench_kernel)
    monkeypatch.setattr(bench, "_capture_bench_meta", lambda: {"timing": "cupti"})
    monkeypatch.setattr(torch.accelerator, "synchronize", lambda: None)
    monkeypatch.setattr(torch.accelerator, "empty_cache", lambda: None)
    monkeypatch.setattr(
        BenchmarkReport, "record", lambda *a, **k: rows.append(k | {"params": a[1]})
    )
    return SimpleNamespace(runs=runs, rows=rows)


def test_collecting_cases_creates_no_data():
    for case in bench.cases("RMSNormFwdOp"):
        assert not {"workload", "inputs", "arguments", "reference"} & set(vars(case))


def test_every_implemented_op_has_one_call_workload():
    manifest = load_manifest()
    implemented = {name for name, e in manifest.items() if e.get("status") == "implemented"}
    assert implemented <= call_workloads.registered() <= set(manifest)
    with pytest.raises(ValueError, match="registered twice"):
        call_workloads._load(("norm", "norm"))


def test_an_op_without_a_call_workload_fails_at_collection(monkeypatch):
    monkeypatch.setattr(call_workloads, "_load", dict)
    with pytest.raises(KeyError, match="no call workload"):
        bench.cases("RMSNormFwdOp")


def test_a_released_case_creates_its_data_again():
    case = _case()
    first = case.inputs
    case._release()
    assert "inputs" not in vars(case) and case.inputs is not first


def test_the_runner_refuses_an_op_the_manifest_does_not_declare():
    with pytest.raises(KeyError, match="NotAManifestOp"):
        bench.Runner(NotAManifestOp(), _case())


def test_the_runner_refuses_a_case_for_another_op():
    case = _case()
    with pytest.raises(ValueError, match="cannot run case"):
        other_call = SimpleNamespace(signature=_signature("AbsFwdOp"), written=frozenset())
        bench.Runner(SumFwdOp(), dataclasses.replace(case, _call=other_call))


def test_the_reference_runs_once_for_every_implementation(timed):
    calls = []
    case = _case(calls=calls)
    bench.Runner(SumFwdOp(), case).compare(
        {"a": lambda x: x * 2, "b": lambda x: x + x, "torch": case.reference}
    )
    assert calls == ["reference"]
    assert [row["tag"] for row in timed.rows] == ["tileops", "a", "b", "torch"]


def test_the_reference_row_is_unverified_where_the_reference_could_not_run(timed):
    case = _case(reference=_out_of_memory)
    bench.Runner(SumFwdOp(), case).compare({"torch": case.reference})
    assert all(row["ratio"] is False and "memory" in row["unverified"] for row in timed.rows)


@pytest.mark.parametrize("serves", [False, True])
def test_a_row_whose_reference_fails_is_unavailable_only_where_the_op_says_so(timed, serves):
    def unserved(self, x):
        raise OpNotAvailableError("no implementation serves this call")

    def reference(x):
        raise RuntimeError("the reference has no such mode")

    op = SumFwdOp() if serves else type("SumFwdOp", (SumFwdOp,), {"__call__": unserved})()
    with pytest.raises(RuntimeError if serves else OpNotAvailableError):
        bench.Runner(op, _case(reference=reference)).compare({})


@pytest.mark.parametrize("error", [OpNotAvailableError("unserved"), ValueError("bad")])
def test_only_an_unserved_row_is_reported_as_an_unavailable_skip(error):
    item = SimpleNamespace(
        path="b.py",
        location=("b.py", 4, "t"),
        user_properties=[],
        callspec=SimpleNamespace(params={"case": _case()}),
    )
    report = SimpleNamespace(outcome="failed", longrepr=None)
    hook = conftest.pytest_runtest_makereport(
        item, SimpleNamespace(when="call", excinfo=SimpleNamespace(value=error))
    )
    next(hook)
    with pytest.raises(StopIteration):
        hook.send(SimpleNamespace(get_result=lambda: report))
    unserved = isinstance(error, OpNotAvailableError)
    assert report.outcome == ("skipped" if unserved else "failed")
    expected = [(UNAVAILABLE_PROPERTY, "unserved"), ("ops", "SumFwdOp")] if unserved else []
    assert item.user_properties == expected
    if unserved:
        assert report.longrepr == ("b.py", 5, "unavailable: unserved")


def test_a_callable_that_overwrites_the_shared_inputs_fails_before_timing(timed):
    with pytest.raises(AssertionError, match="overwrote the shared inputs"):
        bench.Runner(SumFwdOp(), _case()).compare({"in-place": lambda x: x.mul_(2)})
    assert not timed.runs


@pytest.mark.parametrize(
    "noncomparable, reference, evidence",
    [
        (False, None, None),
        (False, None, Unestablished()),
        (False, _out_of_memory, None),
        (True, None, None),
    ],
    ids=["checked", "unestablished", "reference-oom", "noncomparable"],
)
def test_explicit_args_cannot_overwrite_shared_inputs(timed, noncomparable, reference, evidence):
    case = _case(evidence=evidence, **({"reference": reference} if reference else {}))
    impl = bench.Implementation(
        run=lambda x: x.mul_(2),
        args=case.inputs,
        noncomparable_reason="different semantics" if noncomparable else None,
    )
    with pytest.raises(AssertionError, match="overwrote the shared inputs"):
        bench.Runner(SumFwdOp(), case).compare({"in-place": impl})
    assert not timed.runs


def _overwrite_then_out_of_memory(x):
    x.mul_(2)
    raise torch.OutOfMemoryError("out of memory")


@pytest.mark.parametrize("reference", [lambda x: x.mul_(2), _overwrite_then_out_of_memory])
def test_reference_timed_on_shared_inputs_must_preserve_them(timed, reference):
    case = _case(reference=reference)
    with pytest.raises(AssertionError, match="reference: overwrote the shared inputs"):
        bench.Runner(SumFwdOp(), case).compare({"torch": case.reference})
    assert not timed.runs


def test_an_in_place_implementation_runs_on_private_inputs_reset_every_round(timed):
    case = _case()
    bench.Runner(SumFwdOp(), case).compare(
        {"in-place": private_inputs(lambda x: x.mul_(2), case.inputs, 0)}
    )
    in_place = [r for r in timed.runs if r.args is not case.inputs]
    assert in_place and all(r.reset is not None for r in in_place)
    in_place[0].run(*in_place[0].args)
    in_place[0].reset()
    torch.testing.assert_close(in_place[0].args[0], case.inputs[0])
    torch.testing.assert_close(case.inputs[0], torch.ones(4))


def test_gdn_padded_decode_row_has_a_52_head_slot_stride(monkeypatch):
    monkeypatch.setattr("tileops.validation.workloads.workload_base.run_device", lambda: "cpu")
    [case] = [c for c in bench.cases("GDNFwdOp") if c.id == "qwen3.6-27b-dec-padded-bfloat16"]
    pool = case.inputs[5]
    assert pool.shape[1:] == (48, 128, 128)
    assert pool.stride(0) == 52 * 128 * 128


def test_private_state_pools_preserve_slot_padding_on_reset():
    pool = torch.ones(4, 52)[:, :48]
    impl = private_inputs(lambda x: x.zero_(), (pool,), 0)
    lines, _, reset = vllm_state_lines(pool, torch.arange(4))
    impl.run(*impl.args)
    lines.zero_()
    impl.reset()
    reset()
    for copy in (impl.args[0], lines[1:]):
        torch.testing.assert_close(copy, pool, check_stride=True)
    assert pool.all()


def test_the_registered_binder_decides_how_the_op_is_called(timed):
    def binder(op, case):
        return bench.Implementation(run=lambda: op(*case.inputs), args=())

    bench.Runner(SumFwdOp(), _case(binder=binder)).compare({})
    assert timed.runs[0].args == ()


def test_every_implementation_is_timed_with_the_cases_copy_policy(timed):
    bench.Runner(SumFwdOp(), _case(count_copies=True)).compare({"a": lambda x: x * 2})
    assert [r.count_copies for r in timed.runs] == [True] * 4


def test_a_noncomparable_implementation_is_timed_without_a_ratio(timed):
    differs = bench.Implementation(run=lambda x: x * 3, noncomparable_reason="other rounding")
    bench.Runner(SumFwdOp(), _case()).compare({"vendor": differs})
    vendor = next(row for row in timed.rows if row["tag"] == "vendor")
    assert vendor["ratio"] is False and "other rounding" in vendor["unverified"]


@pytest.mark.parametrize(
    "implementations, binder",
    [
        ({"tileops": lambda x: x * 2}, default_binder),
        (
            {"vendor": bench.Implementation(run=lambda x: x, noncomparable_reason=" ")},
            default_binder,
        ),
        ({}, lambda op, case: bench.Implementation(run=op, noncomparable_reason="exempt")),
    ],
    ids=["reserved-name", "empty-reason", "tileops-exempt"],
)
def test_a_malformed_comparison_fails_before_anything_runs(timed, implementations, binder):
    calls = []
    with pytest.raises(ValueError):
        bench.Runner(SumFwdOp(), _case(binder=binder, calls=calls)).compare(implementations)
    assert not calls and not timed.runs


def test_a_single_implementation_is_reported_as_baseline(timed):
    bench.Runner(SumFwdOp(), _case()).compare(lambda x: x * 2)
    assert [row["tag"] for row in timed.rows] == ["tileops", "baseline"]


def _passes_reporting(monkeypatch, passes: list) -> None:
    """Have every implementation's two passes report *passes*' ``block_samples`` in turn,
    ``None`` for a pass whose blocks held every sample, and the preparation that implies."""
    metas = iter(
        {
            "timing": "cupti",
            "l2_flush": timing._L2_FLUSH_CUDA_DRAINED if held == 0 else timing._L2_FLUSH_CUDA,
        }
        | ({} if held is None else {"block_samples": held})
        for held in passes * 2
    )
    monkeypatch.setattr(bench, "_capture_bench_meta", lambda: next(metas))


@pytest.mark.parametrize("passes, pooled", [([3, None], 3), ([None, 3], 3), ([0, 0], 0)])
def test_a_row_keeps_the_smallest_block_either_pass_fell_back_to(
    timed, monkeypatch, passes, pooled
):
    """A pass whose samples had to be queued in smaller blocks says so in the pooled row,
    whichever pass it was."""
    _passes_reporting(monkeypatch, passes)
    results = bench.Runner(SumFwdOp(), _case()).compare({})
    assert results["tileops"]["block_samples"] == pooled


@pytest.mark.parametrize("retries, pooled", [([2, None], 2), ([2, 1], 3)])
def test_a_row_counts_the_retries_of_both_passes(timed, monkeypatch, retries, pooled):
    """Each pass reports the attribution retries of its own reading; the pooled row sums them."""
    metas = iter(
        {"timing": "cupti"} | ({} if n is None else {"attribution_retries": n}) for n in retries * 2
    )
    monkeypatch.setattr(bench, "_capture_bench_meta", lambda: next(metas))
    results = bench.Runner(SumFwdOp(), _case()).compare({})
    assert results["tileops"]["attribution_retries"] == pooled


@pytest.mark.parametrize("block", [3, None, 0])
def test_the_second_pass_starts_from_the_block_the_first_settled_on(timed, monkeypatch, block):
    """The same call on the same inputs fills the launch queue at the same sample, so the
    second pass does not find the block size again through a block that times out."""
    _passes_reporting(monkeypatch, [block, block])
    bench.Runner(SumFwdOp(), _case()).compare({})
    assert [run.start_block for run in timed.runs] == [None, block]


@pytest.mark.parametrize("reference_ms, passes", [(10.0, 1), (9.0, 2)])
def test_the_nightly_sweep_times_a_reference_ten_times_the_fastest_baseline_once(
    timed, monkeypatch, reference_ms, passes
):
    """A baseline reads 1 ms: a 10 ms reference gets one pass, a 9 ms one two."""
    monkeypatch.setattr(bench, "nightly_sweep", True)
    case = _case()
    stub = bench.bench_kernel

    def bench_kernel(run, **kwargs):
        stub(run, **kwargs)
        busy = reference_ms if run is case.reference else 1.0
        return [Sample(device_busy_ms=busy, latency_ms=busy, n_kernels=1)]

    monkeypatch.setattr(bench, "bench_kernel", bench_kernel)
    bench.Runner(SumFwdOp(), case).compare({"torch-ref": case.reference, "fast": lambda x: x * 2})
    assert sum(run.run is case.reference for run in timed.runs) == passes
    assert {row["tag"] for row in timed.rows} == {"tileops", "torch-ref", "fast"}


def test_samples_no_blocker_held_are_not_pooled_with_held_ones(timed, monkeypatch):
    """A pass without the blocker drained its samples, which is another method than a held
    pass's."""
    _passes_reporting(monkeypatch, [None, 0])
    held, drained = timing._L2_FLUSH_CUDA, timing._L2_FLUSH_CUDA_DRAINED
    with pytest.raises(RuntimeError, match=f"cupti {held} then cupti {drained}"):
        bench.Runner(SumFwdOp(), _case()).compare({})


def test_a_row_reports_the_mean_sm_clock_of_both_passes(timed, monkeypatch):
    """nvbench summarizes a cold measurement's clock as the mean over its samples; a sample
    whose clock was not read takes no part."""
    clocks = iter([[1.4e9, None], [1.6e9]])

    def bench_kernel(*_, **__):
        return [
            Sample(device_busy_ms=1.0, latency_ms=1.0, n_kernels=1, sm_clock_hz=hz)
            for hz in next(clocks)
        ]

    monkeypatch.setattr(bench, "bench_kernel", bench_kernel)
    results = bench.Runner(SumFwdOp(), _case()).compare({})
    assert results["tileops"]["sm_clock_mhz"] == pytest.approx(1500)


def test_a_row_records_the_case_params(timed):
    bench.Runner(SumFwdOp(), _case()).compare({})
    assert timed.rows[0]["params"] == {"input": ((4,), "float32"), "dim": [0]}


@pytest.mark.parametrize(
    "reader, recorded", [(lambda: {"experts": 96}, {"experts": 96}), (lambda: 1 / 0, {})]
)
def test_what_decided_the_bytes_travels_with_the_reading(timed, reader, recorded):
    op = SumFwdOp()
    op.roofline_data_terms = reader
    results = bench.Runner(op, _case()).compare({})
    assert results["tileops"].get("roofline_data_terms", {}) == recorded


@pytest.fixture
def small_flush_buffer(monkeypatch):
    """Exercise real event timing without a benchmark-sized cache eviction buffer."""
    monkeypatch.setattr(
        timing,
        "l2_flush_buffer",
        lambda device: torch.empty(1024, dtype=torch.int32, device=device),
    )


@pytest.mark.skipif(
    torch.device(run_device()).type == "cpu" or not run_device_available(),
    reason="needs an accelerator run device",
)
@pytest.mark.parametrize("fallback", [False, True], ids=["no-fallback", "fallback"])
def test_a_device_cupti_cannot_time_is_timed_with_events_whatever_the_fallback_setting(
    monkeypatch, fallback, small_flush_buffer
):
    """The events timer is that device's instrument, not a fallback, and every row says so."""
    recorded = []
    monkeypatch.setattr(timing, "_instrument_for", lambda device: "events")
    monkeypatch.setattr(timing, "events_fallback_allowed", fallback)
    monkeypatch.setattr(
        BenchmarkReport, "record", lambda *a, **k: recorded.append((k["tag"], a[2]))
    )

    bench.Runner(SumFwdOp(), _case()).compare({"torch": lambda x: x * 2})

    assert {tag for tag, _ in recorded} == {"tileops", "torch"}
    for _, result in recorded:
        assert result["timing"] == "events" and "fallback_reason" not in result
        assert result["device_busy_ms"] == result["latency_ms"]


def test_a_non_cuda_accelerator_times_every_implementation_with_its_events(
    monkeypatch, small_flush_buffer
):
    """A row on a device that is not CUDA is timed with that device's events, no stand-in."""
    device = torch.device(run_device())
    if device.type in ("cpu", "cuda") or device.type != current_accelerator_type():
        pytest.skip("needs a run device of an accelerator other than CUDA")
    case = min(bench.cases("RMSNormFwdOp"), key=lambda c: math.prod(c.params["x"][0]))
    recorded = []
    monkeypatch.setattr(
        BenchmarkReport, "record", lambda *a, **k: recorded.append((k["tag"], a[2]))
    )
    state = registry.snapshot()
    try:
        registry._loaded = True  # no installed backend joins the registry
        registry.register_detector("acme", lambda d: d.type == device.type)
        # The target's kernel is the workload's reference, so the timed call verifies.
        registry.register_kernel_builder(
            "RMSNormFwdOp", "acme", lambda *specs, **params: case.reference
        )
        op = RMSNormFwdOp(**case.arguments, target="acme")
        bench.Runner(op, case).compare({"torch": case.torch})
    finally:
        registry.restore(state)

    assert {tag for tag, _ in recorded} == {"tileops", "torch"}
    for _, result in recorded:
        assert result["timing"] == "events"
        assert result["device_busy_ms"] == result["latency_ms"] > 0


@pytest.fixture
def compile_probe():
    """The torch-compile probe with its per-device cache emptied before and after."""
    torch_compile_unavailable.cache_clear()
    yield torch_compile_unavailable
    torch_compile_unavailable.cache_clear()


def _no_triton():
    """What Inductor raised on a device whose Triton import failed."""
    return InductorError(ModuleNotFoundError("No module named 'triton'", name="triton"), None)


def test_torch_compile_is_left_out_of_a_row_on_a_device_inductor_cannot_compile_for(
    timed, monkeypatch
):
    """Regression: torch-compile failing on such a device failed the row, and the op's own
    measurement with it."""
    monkeypatch.setattr(bench, "torch_compile_unavailable", lambda device: "TritonMissing: x")
    with pytest.warns(UserWarning, match="torch-compile left out: TritonMissing: x"):
        bench.Runner(SumFwdOp(), _case()).compare(
            {"torch": lambda x: x * 2, bench.TORCH_COMPILE_TAG: lambda x: x * 2}
        )
    assert [row["tag"] for row in timed.rows] == ["tileops", "torch"]


def test_a_torch_compile_failure_on_cuda_fails_the_row(timed, monkeypatch, compile_probe):
    """The runner image must compile on CUDA, so nothing there is probed or left out."""
    compiles = []

    def compile_(fn, **kwargs):
        compiles.append(fn)

        def compiled(*args):
            raise _no_triton()

        return compiled

    monkeypatch.setattr(bench, "bench_device", lambda: torch.device("cuda", 0))
    monkeypatch.setattr(torch, "compile", compile_)
    case = _case()
    with pytest.raises(InductorError):
        bench.Runner(SumFwdOp(), case).compare(
            {bench.TORCH_COMPILE_TAG: compiled_reference(case.reference)}
        )
    assert not timed.rows
    assert len(compiles) == 1, "only the reference compiles; CUDA is not probed"


@pytest.mark.parametrize(
    "error, verdict",
    [
        (_no_triton, "ModuleNotFoundError"),
        (lambda: TritonMissing(inspect.currentframe()), "TritonMissing"),
        (lambda: RuntimeError("a compiler bug"), None),
    ],
    ids=["triton-import", "triton-missing", "other-error-raises"],
)
def test_only_a_verdict_on_the_whole_device_leaves_torch_compile_out(
    monkeypatch, compile_probe, error, verdict
):
    """A probe failure for any other reason is a failure, not a missing baseline."""

    def compile_(fn, **kwargs):
        def compiled(*args):
            raise error()

        return compiled

    monkeypatch.setattr(torch, "compile", compile_)
    if verdict is None:
        with pytest.raises(RuntimeError, match="a compiler bug"):
            compile_probe(torch.device("cpu"))
    else:
        assert compile_probe(torch.device("cpu")).startswith(f"{verdict}: ")


def test_a_device_type_without_an_inductor_backend_is_not_compiled_for(monkeypatch, compile_probe):
    """Regression: Inductor failed such a device with a KeyError the probe raised."""

    def compile_(fn, **kwargs):
        raise AssertionError("compiled for a device type Inductor has no backend for")

    monkeypatch.setattr(torch, "compile", compile_)
    assert compile_probe(torch.device("meta")) == "no Inductor backend is registered for meta"

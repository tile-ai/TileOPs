"""Stand-ins for a tuning loop's builds, launches and readings, so a test checks which candidate
a kernel's own sweep publishes without compiling or timing one."""

import sys

import pytest

from tileops._utils import cupti

# A tuned-mode case fails on a candidate that does not build or run.
FAIL_ON_SKIPPED_CANDIDATE = pytest.mark.filterwarnings("error:Autotune:RuntimeWarning")


class Stub:
    """Any builder: every call returns the stub, so a candidate compiles and launches nothing."""

    def __call__(self, *args, **kwargs):
        return self


def lowest_in_the_middle(readings: list, swept: list):
    """A reading that records each candidate's reading in *readings*, lowest at the middle of
    *swept*, so neither sweep end wins by its position."""

    def reading(fn, n_warmup, n_repeat):
        readings.append(abs(len(readings) - len(swept) // 2) + 1.0)
        return readings[-1]

    return reading


def unavailable(fn, n_warmup, n_repeat):
    """A reading the collector fails to take."""
    raise cupti.CUPTIError("cupti-python is unavailable")


def stub_sweep(monkeypatch, kernel, reading) -> list:
    """Stub *kernel*'s builders and launch, read each candidate by *reading*, and return the list
    each config the sweep publishes is appended to.

    The builders are the ``_tl`` functions of the kernel's module; the reading replaces
    ``candidate_busy_ms`` in the module that defines the kernel's ``autotune``.
    """
    builders = sys.modules[type(kernel).__module__]
    for name in [n for n in vars(builders) if n.endswith("_tl")]:
        monkeypatch.setattr(builders, name, Stub())
    monkeypatch.setattr(kernel, "forward", Stub())
    timed = sys.modules[type(kernel).autotune.__module__]
    monkeypatch.setattr(timed, "candidate_busy_ms", reading)
    published = []
    monkeypatch.setattr(kernel, "_publish", lambda config, build, *facts: published.append(config))
    return published


def check_sweep_keeps_lowest_reading(monkeypatch, op, kernel) -> None:
    """*op*'s tuning reads every candidate *kernel*'s sweep offers and publishes the lowest."""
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


def check_sweep_fails_without_reading(monkeypatch, op, kernel) -> None:
    """*op*'s tuning raises, and publishes nothing, when no reading of *kernel* can be taken."""
    published = stub_sweep(monkeypatch, kernel, unavailable)

    with pytest.raises(cupti.CUPTIError, match="unavailable"):
        op.request_tune()
    assert not published


def sweep_tests(cases: list) -> tuple:
    """Sweep tests over `(kernel_type, serve)` cases; `serve()` returns a warmed op."""

    def served(kernel_type: type, serve) -> tuple:
        op = serve()
        (kernel,) = op.iter_kernels()
        assert type(kernel) is kernel_type
        return op, kernel

    def test_a_linear_attention_sweep_keeps_the_lowest_busy_reading(
        monkeypatch, kernel_type, serve
    ) -> None:
        """Every candidate is read by the tuner's reading, and the lowest reading is published."""
        check_sweep_keeps_lowest_reading(monkeypatch, *served(kernel_type, serve))

    def test_a_linear_attention_sweep_fails_when_no_reading_can_be_taken(
        monkeypatch, kernel_type, serve
    ) -> None:
        """A loop skips a candidate that fails, but not a reading the collector failed to take."""
        check_sweep_fails_without_reading(monkeypatch, *served(kernel_type, serve))

    marks = (
        pytest.mark.parametrize(("kernel_type", "serve"), cases),
        pytest.mark.in_tree_kernels,
        pytest.mark.smoke,
    )
    tests = (
        test_a_linear_attention_sweep_keeps_the_lowest_busy_reading,
        test_a_linear_attention_sweep_fails_when_no_reading_can_be_taken,
    )
    for mark in marks:
        tests = tuple(mark(test) for test in tests)
    return tests

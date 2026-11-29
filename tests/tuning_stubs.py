"""Stand-ins for a tuning loop's builds, launches and readings, so a test checks which candidate
a kernel's own sweep publishes without compiling or timing one."""

import sys

from tileops._utils import cupti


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

"""What the op tests reaching the SM90 GEMM template through dispatch share."""

import pytest

from tileops._kernels.call_spec import CallSpec
from workloads.device import run_device

# A tuned-mode case fails on a candidate that does not build or run.
FAIL_ON_SKIPPED_CANDIDATE = pytest.mark.filterwarnings("error:Autotune:RuntimeWarning")


def skip_off_a_132_sm_h200() -> None:
    """Skip where the template selector's H200 bands and grid do not hold."""
    facts = CallSpec(device=run_device())
    if facts.calibration != "h200" or facts.sm_count != 132:
        pytest.skip("the inputs route to this template tile on a 132-SM H200")


def count_tuning_readings(monkeypatch) -> list:
    """The timing readings tuning a template kernel takes, one entry each."""
    import tileops._kernels.gemm.persistent.wrapper as wrapper

    readings = []
    read = wrapper.candidate_busy_ms

    def counting(fn, warmup, rep):
        readings.append(fn)
        return read(fn, warmup, rep)

    monkeypatch.setattr(wrapper, "candidate_busy_ms", counting)
    return readings


def assert_swept(kernel, readings: list) -> None:
    """*kernel* timed every tuning candidate, more than one, and published one of them."""
    candidates = kernel.tuning_candidates(kernel.autotune_configs)
    assert len(readings) == len(candidates) > 1
    assert dict(kernel.config) in candidates

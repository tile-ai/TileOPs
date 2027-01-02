"""What the op tests reaching the SM90 GEMM template through dispatch share."""

import pytest

from tileops._kernels.call_spec import CallSpec
from tileops.validation.workloads.device import run_device

# A tuned-mode case fails on a candidate that does not build or run.
FAIL_ON_SKIPPED_CANDIDATE = pytest.mark.filterwarnings("error:Autotune:RuntimeWarning")


def skip_off_a_132_sm_h200() -> None:
    """Skip where the template selector's H200 bands and grid do not hold."""
    facts = CallSpec(device=run_device())
    if facts.calibration != "h200" or facts.sm_count != 132:
        pytest.skip("the inputs route to this template tile on a 132-SM H200")


def record_specs(monkeypatch) -> list:
    """The template specs the launches compile, in compile order."""
    import tileops_nvidia_h200.gemm.persistent.template as template

    specs = []
    build = template._grouped_gemm_kernel

    def recording(spec):
        specs.append(spec)
        return build(spec)

    monkeypatch.setattr(template, "_grouped_gemm_kernel", recording)
    return specs


def count_tuning_readings(monkeypatch) -> list:
    """The timing readings tuning a template kernel takes, one entry each."""
    import tileops_nvidia_h200.gemm.persistent.wrapper as wrapper
    import tileops_nvidia_h200.moe.shared_expert_mlp as shared_expert_mlp

    readings = []
    read = wrapper.candidate_busy_ms

    def counting(fn, warmup, rep):
        readings.append(fn)
        return read(fn, warmup, rep)

    for module in (wrapper, shared_expert_mlp):
        monkeypatch.setattr(module, "candidate_busy_ms", counting)
    return readings


def assert_swept(kernel, readings: list, tune: bool) -> None:
    """In tuned mode *kernel* timed every tuning candidate, more than one, and published one of
    them; untuned it timed none."""
    candidates = kernel.tuning_candidates(kernel.autotune_configs)
    assert len(readings) == (len(candidates) if tune else 0)
    assert not tune or (len(candidates) > 1 and dict(kernel.config) in candidates)

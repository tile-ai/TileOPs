"""The H200 kernels behind fft calls: selection, tuning and internals."""

from types import SimpleNamespace

import pytest
import torch

from tests.workload_test_base import check
from tileops.contracts.fft import FFTC2CCall
from tileops.fft import FFTC2CFwdOp
from tileops.validation.workloads.device import run_device
from tileops.validation.workloads.fft import FFTWorkload
from tileops_nvidia_h200.fft.c2c import FFTC2CFourStepKernel


@pytest.mark.in_tree_kernels
@pytest.mark.parametrize(
    "dtype",
    (
        pytest.param(torch.complex64, marks=pytest.mark.smoke, id="c64"),
        pytest.param(torch.complex128, marks=pytest.mark.smoke, id="c128"),
    ),
)
def test_every_power_of_two_through_2_28_has_a_kernel(dtype: torch.dtype) -> None:
    """Every length in the manifest's domain, 2 through 2**28, has an implementation."""
    op = FFTC2CFwdOp()
    for exponent in range(1, 29):
        op.key_for("fft_c2c", FFTC2CCall(n=1 << exponent, dtype=dtype))


@pytest.mark.in_tree_kernels
@pytest.mark.smoke
def test_tune_configures_every_kernel_of_a_four_step_plan(monkeypatch: pytest.MonkeyPatch) -> None:
    """Tuning a decomposed plan configures each of its factor kernels."""
    tuned: list = []

    def fake_tune(self, _builder, candidates, seed_config, **_kwargs):
        # Any candidate but the default, so the config check fails on kept defaults.
        won = next(c for c in candidates if c != seed_config)
        tuned.append(won)
        return SimpleNamespace(config=won)

    monkeypatch.setattr(FFTC2CFourStepKernel, "tune_jit_kernel", fake_tune)
    # The shortest decomposed length: two kernels.
    x = torch.randn(2, 1 << 14, device=run_device(), dtype=torch.complex128)
    op = FFTC2CFwdOp()
    op.request_tune()
    check(FFTWorkload(x.shape[-1], x.dtype), op, x)
    (kernel,) = op.iter_kernels()
    assert kernel.config == {
        "tile": tuple(won["tw"] for won in tuned),
        "pad": tuple(tuple(won[k] for k in ("row", "grp") if k in won) for won in tuned),
    }

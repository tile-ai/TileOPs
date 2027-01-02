"""Benchmark the TileOPs complex-to-complex FFT, one case per manifest call, against cuFFT through torch."""

import pytest

from benchmarks.baselines import TORCH_COMPILE_TAG, compiled_reference
from tileops.fft import FFTC2CFwdOp
from tileops.validation import api as bench


@pytest.mark.parametrize("case", bench.cases(FFTC2CFwdOp))
def test_fft_bench(case) -> None:
    op = FFTC2CFwdOp(**case.arguments)
    op.request_tune()
    bench.Runner(op, case).compare(
        {
            "torch-cufft": case.reference,
            TORCH_COMPILE_TAG: compiled_reference(case.reference),
        }
    )

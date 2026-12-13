"""Benchmarks for the Engram gate-conv ops."""

import pytest

from benchmarks import api as bench
from benchmarks.baselines import TORCH_COMPILE_TAG, compiled_reference
from tileops.sequence_modeling import EngramGateConvFwdOp


def _bench_against_reference(op_cls, case) -> None:
    op = op_cls(**case.arguments)
    op.request_tune()
    bench.Runner(op, case).compare(
        {
            "torch-ref": case.reference,
            TORCH_COMPILE_TAG: compiled_reference(case.reference),
        }
    )


@pytest.mark.parametrize("case", bench.cases(EngramGateConvFwdOp))
def test_engram_gate_conv_fwd_bench(case):
    _bench_against_reference(EngramGateConvFwdOp, case)

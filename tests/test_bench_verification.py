"""The pytest and benchmark adapters consume the same workload contract."""

from types import SimpleNamespace

import pytest
import torch

from tileops.validation.workloads.numerics import Exact

pytestmark = pytest.mark.smoke


def _workload():
    return SimpleNamespace(
        gen_inputs=lambda: (torch.ones(1),),
        ref_program=lambda x: x,
        verification=lambda *inputs: Exact(atol=0, rtol=0),
        arguments=dict,
    )


@pytest.mark.parametrize("consumer", ["test", "benchmark"])
def test_both_consumers_reject_the_same_wrong_result(consumer, monkeypatch):
    from tileops._ops.elementwise import AbsFwdOp

    if consumer == "test":
        from tests.workload_test_base import check

        with pytest.raises(AssertionError):
            check(_workload(), AbsFwdOp(), torch.ones(1), runs=lambda x: x + 0.001)
    else:
        from tileops.validation import api
        from tileops.validation._cases import Entry

        monkeypatch.setattr(
            api, "bench_kernel", lambda *_a, **_k: pytest.fail("timed wrong output")
        )

        # The op's own row is right; the wrong implementation alone must be rejected.
        def right(op, case):
            return api.Implementation(run=lambda x: x + 0)

        call = SimpleNamespace(signature=SimpleNamespace(name="AbsFwdOp"))
        case = api.Case("probe", call, lambda _call: _workload(), Entry(binder=right))
        with pytest.raises(AssertionError):
            api.Runner(AbsFwdOp(), case).compare({"wrong": lambda x: x + 0.001})

"""Gated decoder fusions against their torch compositions."""

import pytest

from tileops.sequence_modeling import (
    FusedGatedDeltaNetDecodeFwdOp,
    GatedResidualMixFwdOp,
    GatedResidualProjectionFwdOp,
    IndexedAttentionDecodeFwdOp,
    IndexedMoEResidualFwdOp,
    MoEResidualMergeFwdOp,
)
from tileops.validation import api as bench
from tileops.validation.api import private_written


@pytest.mark.parametrize("case", bench.cases(GatedResidualMixFwdOp))
def test_gated_residual_mix_bench(case):
    bench.Runner(GatedResidualMixFwdOp(**case.arguments), case).compare({"torch": case.torch})


@pytest.mark.parametrize("case", bench.cases(GatedResidualProjectionFwdOp))
def test_gated_residual_projection_bench(case):
    bench.Runner(GatedResidualProjectionFwdOp(**case.arguments), case).compare(
        {"torch": case.torch}
    )


@pytest.mark.parametrize("case", bench.cases(MoEResidualMergeFwdOp))
def test_moe_residual_merge_bench(case):
    bench.Runner(MoEResidualMergeFwdOp(**case.arguments), case).compare({"torch": case.torch})


@pytest.mark.parametrize("case", bench.cases(FusedGatedDeltaNetDecodeFwdOp))
def test_fused_gated_delta_net_decode_bench(case):
    bench.Runner(FusedGatedDeltaNetDecodeFwdOp(**case.arguments), case).compare(
        {"torch": private_written(case.torch, case)}
    )


@pytest.mark.parametrize("case", bench.cases(IndexedMoEResidualFwdOp))
def test_indexed_moe_residual_bench(case):
    bench.Runner(IndexedMoEResidualFwdOp(**case.arguments), case).compare({"torch": case.torch})


@pytest.mark.parametrize("case", bench.cases(IndexedAttentionDecodeFwdOp))
def test_indexed_attention_decode_bench(case):
    bench.Runner(IndexedAttentionDecodeFwdOp(**case.arguments), case).compare(
        {"torch": private_written(case.torch, case)}
    )

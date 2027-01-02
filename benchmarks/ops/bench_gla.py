"""Benchmarks for the GLA ops (chunkwise forward and backward, inference, decode), one case per manifest call,
against FLA and torch.
"""

import pytest

from benchmarks.baselines import (
    FLA_TAG,
    TORCH_COMPILE_TAG,
    backward_of,
    baseline_module,
    compiled_reference,
    optional_baseline,
)
from tileops.linear_attention import GLAChunkBwdOp, GLAChunkFwdOp, GLAFwdOp, GLARecurrentFwdOp
from tileops.validation import api as bench
from tileops.validation.workloads.linear_attention.gla import fla_chunkwise_verification

fused_recurrent_gla = optional_baseline("fla.ops.gla", "fla", "fused_recurrent_gla")


# Chunkwise: FLA's chunk_gla is required; a torch reference is not a comparison worth recording.
# TileOPs and FLA both use BTHD: q/k [B, T, H, K], v [B, T, H, V], g [B, T, H, K].
@pytest.mark.parametrize("case", bench.cases(GLAChunkFwdOp))
def test_gla_chunk_fwd_bench(case) -> None:
    chunk_gla = baseline_module("fla.ops.gla", "fla").chunk_gla

    q, k, v, g, initial_state = case.inputs
    op = GLAChunkFwdOp(**case.arguments)

    def fla_fwd():
        return chunk_gla(
            q, k, v, g, scale=op.scale, initial_state=initial_state, output_final_state=True
        )

    fla = bench.Implementation(run=fla_fwd, args=(), evidence=fla_chunkwise_verification(q.dtype))
    bench.Runner(op, case).compare({FLA_TAG: fla})


@pytest.mark.parametrize("case", bench.cases(GLAChunkBwdOp))
def test_gla_bwd_bench(case) -> None:
    chunk_gla = baseline_module("fla.ops.gla", "fla").chunk_gla

    do, _dfinal_state, q, k, v, g, h = case.inputs
    bwd_op = GLAChunkBwdOp(**case.arguments)
    seeded = bwd_op.has_initial_state
    q_fla, k_fla, v_fla, g_fla = (t.float().detach().requires_grad_(True) for t in (q, k, v, g))
    initial_state = h[:, 0].detach().clone().requires_grad_(True) if seeded else None
    o_fla, _ = chunk_gla(
        q_fla, k_fla, v_fla, g_fla, scale=bwd_op.scale, initial_state=initial_state
    )
    fla_backward = backward_of(o_fla)
    do_fla = do.float()

    def fla_bwd():
        grads = fla_backward(do_fla, None)
        return (*grads[:4], grads[5] if seeded else None)

    bench.Runner(bwd_op, case).compare({FLA_TAG: bench.Implementation(run=fla_bwd, args=())})


@pytest.mark.parametrize("case", bench.cases(GLAFwdOp))
def test_gla_fwd_bench(case) -> None:
    op = GLAFwdOp(**case.arguments)
    bench.Runner(op, case).compare({FLA_TAG: case.reference})


# Decode: against FLA's fused_recurrent_gla at T=1 when it is installed, and torch.


@pytest.mark.parametrize("case", bench.cases(GLARecurrentFwdOp))
def test_gla_decode_bench(case) -> None:
    op = GLARecurrentFwdOp(**case.arguments)
    implementations = {}

    if fused_recurrent_gla is not None:
        q, k, v, gk, state = case.inputs
        q_fla, k_fla, v_fla, gk_fla = (t.unsqueeze(1) for t in (q, k, v, gk))

        def fla_decode():
            o, new_state = fused_recurrent_gla(
                q_fla,
                k_fla,
                v_fla,
                gk=gk_fla,
                scale=op.scale,
                initial_state=state.contiguous(),
                output_final_state=True,
            )
            return o.squeeze(1), new_state.to(state.dtype)

        implementations[FLA_TAG] = bench.Implementation(run=fla_decode, args=())

    implementations["torch"] = case.reference
    implementations[TORCH_COMPILE_TAG] = compiled_reference(case.reference)

    bench.Runner(op, case).compare(implementations)

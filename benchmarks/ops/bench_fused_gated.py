"""Benchmarks for the fused gated elementwise ops, one case per manifest call.

Every row times the reference in torch eager and through inductor. A row that neither
clamps nor scales also times flashinfer's kernel, which takes the concatenated input the
reference splits. A clamped row also times vLLM's ``SiluAndMulWithClamp`` kernel, which
scales no row. A bfloat16 or float32 SiLU row also times TileKernels' ``quant.swiglu_forward``,
which clamps and scales rows as the op does.
"""

import pytest
import torch

from benchmarks.baselines import (
    FLASHINFER_TAG,
    TILEKERNELS_TAG,
    TORCH_COMPILE_TAG,
    VLLM_TAG,
    baseline_module,
    compiled_reference,
    flashinfer_op,
    vllm_config,
)
from tileops.elementwise import (
    GELUAndMulFwdOp,
    SiLUAndMulFwdOp,
)
from tileops.validation import api as bench


def _vllm_silu_and_mul_with_clamp(x: torch.Tensor, limit: float):
    """vLLM's ``SiluAndMulWithClamp`` kernel, into an output allocated outside timing."""
    activation = baseline_module("vllm.model_executor.layers.activation", VLLM_TAG)
    with vllm_config():
        layer = activation.SiluAndMulWithClamp(limit)
    out = x.new_empty(x.shape[0], x.shape[1] // 2)

    def run(x, *_absent):
        layer.op(out, x, limit, 1.0, 0.0)
        return out

    return run


def _tilekernels_swiglu(dtype: torch.dtype, limit: float):
    """TileKernels' ``quant.swiglu_forward``, writing the input dtype."""
    quant = baseline_module("tile_kernels.quant", TILEKERNELS_TAG)
    fmt = "bf16" if dtype == torch.bfloat16 else "fp32"

    def run(x, scale=None):
        return quant.swiglu_forward(
            x, fmt, topk_weights=scale, clamp_value=limit if limit > 0 else None
        )

    return run


# flashinfer names its fused gated kernels after the same three activations and
# takes the same concatenated input, so a key here doubles as its entry-point name.
def _profile_fused_gated(op_cls, case: bench.Case, library: str) -> None:
    op = op_cls(**case.arguments)
    flashinfer_fn = flashinfer_op(library)
    implementations = {}
    limit = case.arguments.get("swiglu_limit", 0.0)
    scaled = any(t is not None for t in case.inputs[1:])
    if limit > 0 or scaled:
        print(f"  [skip] {FLASHINFER_TAG}: {library} clamps no input and scales no row")
    else:
        implementations[FLASHINFER_TAG] = lambda x, *_absent: flashinfer_fn(x)
    if limit > 0:
        implementations[VLLM_TAG] = bench.Implementation(
            run=_vllm_silu_and_mul_with_clamp(case.inputs[0], limit),
            noncomparable_reason=(
                "scales no row: vLLM applies the routing weight in its down-projection GEMM"
                if scaled
                else None
            ),
        )
    if library == "silu_and_mul":
        x = case.inputs[0]
        if x.dtype in (torch.bfloat16, torch.float32):
            implementations[TILEKERNELS_TAG] = _tilekernels_swiglu(x.dtype, limit)
        else:
            print(
                f"  [skip] {TILEKERNELS_TAG}: swiglu_forward takes bfloat16 or float32, not {x.dtype}"
            )
    implementations["torch-ref"] = case.torch
    implementations[TORCH_COMPILE_TAG] = compiled_reference(case.torch)
    bench.Runner(op, case).compare(implementations)


@pytest.mark.parametrize("case", bench.cases(SiLUAndMulFwdOp))
def test_silu_and_mul_bench(case) -> None:
    _profile_fused_gated(SiLUAndMulFwdOp, case, "silu_and_mul")


@pytest.mark.parametrize("case", bench.cases(GELUAndMulFwdOp))
def test_gelu_and_mul_bench(case) -> None:
    tanh = case.arguments.get("approximate") == "tanh"
    _profile_fused_gated(GELUAndMulFwdOp, case, "gelu_tanh_and_mul" if tanh else "gelu_and_mul")

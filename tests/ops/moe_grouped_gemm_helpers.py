"""Inputs and the guarded-output check shared by the grouped GEMM op tests."""

import math

import torch

from tests.workload_test_base import check
from tileops.validation.workloads.moe import MoEGroupedGateUpFP8Workload
from tileops.validation.workloads.numerics import compare_outputs
from tileops.validation.workloads.workload_base import manifest_call

# An output value no valid row produces.
SENTINEL = -12288.0
# Partial last tiles, an empty expert, a one-row expert, and runs over several tiles.
SIZES = [5, 0, 77, 1, 300, 64, 129]


def contiguous_layout(packing: str, metadata_kind: str, alignment: int = 1) -> dict:
    return {
        "contiguous": {"packing": packing, "metadata_kind": metadata_kind, "alignment": alignment}
    }


def masked_call(op: str, max_m: int, dtype_case: dict | None = None, **dims):
    """*op*'s manifest call on slabs of *max_m* rows."""
    # T only feeds the generated counts; half the slabs' capacity keeps every count in range.
    dims.setdefault("T", dims["E"] * max_m // 2)
    return manifest_call(op, dtype_case, layout={"masked": {"max_m": max_m}}, **dims)


def contiguous_call(op: str, layout: dict, sizes: list, dtype_case: dict | None = None, **dims):
    """*op*'s manifest call on *layout*'s runs of *sizes* rows, one run an expert."""
    spec = layout["contiguous"]
    if spec["metadata_kind"] == "physical_psum":
        align = spec["alignment"]
        dims["P"] = sum(-(-size // align) * align for size in sizes)
    return manifest_call(op, dtype_case, layout=layout, E=len(sizes), sizes=sizes, **dims)


def gate_up_workload(layout: dict, sizes: list, **dims) -> MoEGroupedGateUpFP8Workload:
    dims = {"N": 512, "K": 512, "swiglu_limit": 10.0, "eps": 1e-4, **dims}
    return MoEGroupedGateUpFP8Workload(
        contiguous_call("MoEGroupedGateUpFP8FwdOp", layout, sizes, **dims)
    )


def check_manifest_row(op_type, workload_type, row: dict, dtype_case: dict | None = None) -> None:
    """A manifest row, with its generated valid counts, gives the reference in bfloat16."""
    fields = {key: value for key, value in row.items() if key not in ("label", "dtype_cases")}
    workload = workload_type(manifest_call(op_type.__name__, dtype_case, **fields))
    check(workload, op_type(**workload.call.arguments()), *workload.gen_inputs())


def with_counts(workload, counts: list) -> tuple:
    """The workload's inputs with *counts* valid rows per expert in place of the generated ones."""
    *operands, metadata = workload.gen_inputs()
    return (*operands, torch.tensor(counts, dtype=torch.int32, device=metadata.device))


def run_into_guarded_out(op, workload, *inputs) -> torch.Tensor:
    """Check output reuse, guard integrity and correctness on valid rows."""
    a, b, metadata = inputs[0], inputs[2], inputs[-1]
    shape = (*a.shape[:-1], b.shape[1])
    guard = 4096
    flat = torch.full((math.prod(shape) + guard,), SENTINEL, dtype=torch.bfloat16, device=a.device)
    out = flat[:-guard].view(shape)
    got = op(*inputs, out=out)
    assert got is out
    assert bool((flat[-guard:] == SENTINEL).all()), "a store ran past the output"
    # The workload's valid rows run a masked count past its slab into the next slab; the op
    # clamps each count to its slab.
    reference_inputs = (*inputs[:-1], metadata.clamp(0, a.shape[1])) if a.ndim == 3 else inputs
    compare_outputs(
        got, workload.ref_program(*reference_inputs), workload.verification(*reference_inputs)
    )
    return got

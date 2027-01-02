"""Case builders shared by the moe_staged tests of the op and of its H200 kernels."""

import torch

from tileops._ops.moe import (
    MoEGroupedGEMMFwdOp,
)
from tileops.validation.workloads.moe import (
    MoEGroupedGEMMWorkload,
)
from tileops.validation.workloads.numerics import compare_outputs
from tileops.validation.workloads.workload_base import manifest_call

TIGHT_MOE_GROUPED_GEMM = {
    "contiguous": {"packing": "tight", "metadata_kind": "physical_psum", "alignment": 1}
}


def aligned_layout(metadata_kind: str) -> dict:
    return {"contiguous": {"packing": "aligned", "metadata_kind": metadata_kind, "alignment": 128}}


def gemm_call(dtype: torch.dtype, layout: dict, **row):
    return manifest_call(
        "MoEGroupedGEMMFwdOp", {"D": str(dtype).removeprefix("torch.")}, layout=layout, **row
    )


def uneven_rows(layout: dict, sizes: list) -> tuple:
    """Row count and metadata placing ``sizes[e]`` rows on expert ``e``, empty experts included.

    Tight rows pack; an aligned expert starts on a multiple of the alignment; per-row ids
    pad each expert to the alignment and close with one tile of unassigned rows; a masked
    slab records each expert's count.
    """
    if "masked" in layout:
        return len(sizes) * layout["masked"]["max_m"], list(sizes)
    spec = layout["contiguous"]
    align = spec["alignment"]
    if spec["metadata_kind"] == "per_row":
        ids = [g for g, size in enumerate(sizes) for _ in range(-(-size // align) * align)]
        ids += [len(sizes)] * align
        return len(ids), ids
    row, ends = 0, []
    for size in sizes:
        row = (row if spec["packing"] == "tight" else -(-row // align) * align) + size
        ends.append(row)
    return (row if spec["packing"] == "tight" else -(-row // align) * align), ends


def check_every_defined_row_written(
    layout, sizes, activation, some, n, k=512, dtype=torch.bfloat16, tune=False
):
    """Run *sizes* rows an expert into a poisoned ``out``, check every defined row, and return
    the op."""
    rows, metadata = uneven_rows(layout, sizes)
    extra = {} if activation is None else {"activation": activation}
    extra |= {"some": list(some)} if some else {}
    rows_arg = {} if "masked" in layout else {"P": rows}
    call = gemm_call(dtype, layout, K=k, E=len(sizes), N=n, **rows_arg, **extra)
    workload = MoEGroupedGEMMWorkload(call)
    a, b, _, bias = workload.gen_inputs()
    metadata = torch.tensor(metadata, dtype=torch.int32, device=a.device)
    out = torch.full((*a.shape[:-1], n), 1e4, dtype=dtype, device=a.device)
    op = MoEGroupedGEMMFwdOp(**call.arguments())
    if tune:
        op.request_tune()
    assert op(a, b, metadata, out=out, bias=bias) is out
    compare_outputs(
        out,
        workload.ref_program(a, b, metadata, bias),
        workload.verification(a, b, metadata, bias),
    )
    return op

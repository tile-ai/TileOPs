"""The gated decoder fusions among the sequence_modeling ops, and their manifest cases."""

from tileops import sequence_modeling
from tileops.manifest import load_manifest
from tileops.validation.workloads.calls import call_workload
from tileops.validation.workloads.workload_base import manifest_call

# The gated decoder fusions among the sequence_modeling ops.
FUSIONS = (
    "IndexedAttentionDecodeFwdOp",
    "IndexedMoEResidualFwdOp",
    "FusedGatedDeltaNetDecodeFwdOp",
    "GatedResidualMixFwdOp",
    "GatedResidualProjectionFwdOp",
    "MoEResidualMergeFwdOp",
)


def case(name, row_index=0, **dimensions):
    row = dict(load_manifest()[name]["workloads"][row_index])
    row.pop("label")
    row.update(dimensions)
    workload = call_workload(name)(manifest_call(name, **row))
    return workload, getattr(sequence_modeling, name)(**workload.arguments())

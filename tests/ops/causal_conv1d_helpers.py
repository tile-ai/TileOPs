"""Case builders shared by the causal_conv1d tests of the op and of its H200 kernels."""

from tileops.validation.workloads.workload_base import manifest_call


def prefill_call(dtypes: dict, *, seq_lens: list, some: list, **row):
    """A CausalConv1dFwdOp call over *seq_lens*; with ``has_initial_state`` among *some*, every
    other sequence has a state."""
    if "has_initial_state" in some:
        row["history"] = [1 - b % 2 for b in range(len(seq_lens))]
    return manifest_call(
        "CausalConv1dFwdOp", dtypes, Tt=sum(seq_lens), seq_lens=seq_lens, some=some, **row
    )

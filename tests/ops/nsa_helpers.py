"""The wide-head NSA call the tests of the op and of its H200 kernels share."""

import torch

from tileops.validation.workloads.attention.nsa import (
    NSAFwdWorkload,
)

# Qwen3.8-Flash-Next full attention: 24 query heads over 2 KV heads, head dim 256, the
# top-512 4-key blocks plus the token's own, scale 1/16. 2051 keys is the most a token's
# selection holds, so a context past it makes the selection a strict subset of the keys.
WIDE_HEADS = {"heads": 24, "dim": 256, "scale": 0.0625, "block_size": 4, "groups": 12}


def wide_heads_workload(
    seq_lens: "list[int]",
    kv_lens: "list[int] | None",
    scale: float,
    selected_blocks: int,
    **options,
) -> NSAFwdWorkload:
    """A causal bfloat16 call of the ``WIDE_HEADS`` head shape at *scale*, its q, k and v drawn
    along the head dimension too."""
    return NSAFwdWorkload(
        len(seq_lens),
        WIDE_HEADS["heads"],
        sum(seq_lens),
        WIDE_HEADS["dim"],
        True,
        scale,
        WIDE_HEADS["block_size"],
        WIDE_HEADS["groups"],
        selected_blocks,
        torch.bfloat16,
        seq_lens,
        kv_lens=kv_lens,
        varied_dims=True,
        **options,
    )

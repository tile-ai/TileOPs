"""The merge of DSA decode's key-split partial outputs."""

import tilelang
import tilelang.language as T

from tileops._kernels.build_target import CUDA_COMPILE_FLAGS, target_cache
from tileops._kernels.constants import LOG2E

__all__ = ["dsa_paged_combine_kernel"]


@target_cache(maxsize=32)
def dsa_paged_combine_kernel(
    batch,
    seq_len,
    heads,
    split,
    target="sm_90",
    sink=False,
    dtype="bfloat16",
    sums=False,
    unroll=False,
    any_rows=False,
):
    """Cache the merge by its explicit compilation target as well as its shape."""
    builder = tilelang.jit(
        target={"kind": "cuda", "arch": target}, compile_flags=list(CUDA_COMPILE_FLAGS)
    )(_dsa_paged_combine)
    return builder(batch, seq_len, heads, split, sink, dtype, sums, unroll, any_rows)


def _dsa_paged_combine(batch, seq_len, heads, split, sink, dtype, sums, unroll, any_rows):
    """Merge each row's `split` partial outputs by their log-sum-exps into `dtype`; a row with
    no live key gets output 0. With `sink`, ``Sink`` joins each head's denominator.

    With `sums`, ``PartLSE`` holds each partial's base-2 row max, then its row sum, apart, so
    the weights keep the sums however large the maxes are, as one float32 log-sum-exp would
    not.

    With `any_rows`, a call has any number of tokens a batch row up to `seq_len`.

    With `unroll`, the loops over the partials unroll so their loads overlap; every output
    element takes the same operations in the same order either way.
    """
    dim = 512  # value dims
    threads = 128
    cols = dim // threads
    over_split = T.unroll if unroll else T.serial
    max_tokens = batch * seq_len
    if any_rows:
        seq_len = T.dynamic("seq_len")
    tokens = batch * seq_len

    @T.prim_func
    def combine(
        Part: T.Tensor([split, tokens, heads, dim], "float"),
        PartLSE: T.Tensor([2] * sums + [split, batch, heads, seq_len], "float"),
        Sink: T.Tensor([heads], "float"),
        O: T.Tensor([tokens, heads, dim], dtype),
        LSE: T.Tensor([batch, heads, seq_len], "float"),
    ):
        with T.Kernel(heads, tokens, threads=threads) as (h, t):
            T.assume(t < max_tokens)
            b = t // seq_len if batch > 1 else 0
            s_q = t % seq_len if batch > 1 else t
            tx = T.get_thread_binding()
            peak = T.alloc_var("float", init=-T.infinity("float"))
            total = T.alloc_var("float", init=0.0)
            acc = T.alloc_local([cols], "float")
            for s in over_split(split):
                peak = T.max(peak, PartLSE[0, s, b, h, s_q] if sums else PartLSE[s, b, h, s_q])
            for c in T.serial(cols):
                acc[c] = 0.0
            if peak > -T.infinity("float"):
                for s in over_split(split):
                    w = (
                        PartLSE[1, s, b, h, s_q] * T.exp2(PartLSE[0, s, b, h, s_q] - peak)
                        if sums
                        else T.exp2((PartLSE[s, b, h, s_q] - peak) * LOG2E)
                    )
                    total += w
                    for c in T.vectorized(cols):
                        acc[c] += w * Part[s, t, h, tx * cols + c]
            # The sink weighs e^(sink - peak). With no live key acc is 0, and the sink, whose
            # weight against a peak of -inf is undefined, stays out of the denominator.
            denom = T.max(total, 1.0)
            if sink:
                denom = denom + T.if_then_else(
                    peak > -T.infinity("float"),
                    T.exp2(Sink[h] * LOG2E - peak) if sums else T.exp2((Sink[h] - peak) * LOG2E),
                    0.0,
                )
            for c in T.vectorized(cols):
                O[t, h, tx * cols + c] = T.Cast(dtype, acc[c] / denom)
            if tx == 0:
                LSE[b, h, s_q] = T.if_then_else(
                    total > 0,
                    (peak + T.log2(total)) / LOG2E if sums else peak + T.log(total),
                    peak,
                )

    return combine

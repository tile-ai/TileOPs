"""Online softmax macros shared by the attention kernels."""

import tilelang.language as T

from tileops._kernels.constants import LOG2E

__all__ = [
    "finite_max_floor",
    "make_add_partial_sums",
    "make_apply_softcap",
    "make_dense_sink_scale",
    "make_online_softmax",
    "make_online_softmax_with_mask_guard",
    "make_rescale",
    "make_sink_scale",
    "make_store_lse",
    "make_ws_lazy_max",
    "make_ws_online_softmax",
]


def finite_max_floor(scale: float) -> float:
    """The finite floor of a running row maximum in raw score units.

    Keep ``m * scale`` finite so a masked score ``s = -inf`` has zero weight
    in ``exp2(s * scale - m * scale)``.
    """
    return -1e38 / max(1.0, scale)


def make_sink_scale(scale, accum_dtype, block_rows, rows_per_head=0, head_group=0):
    """Normalize with raw per-head sinks, guarding empty rows and infinite sinks.

    ``rows_per_head`` describes consecutive query rows of each head; ``head_group``
    describes rows interleaving a query-head group. Both zero means one head per tile.
    The sink is combined after the key reduction in the same stable max/exp frame.
    """

    @T.macro
    def sink_scale(scores_max, logsum, sinks, head, row_scale, row_offset=0):
        for i in T.Parallel(block_rows):
            if head_group:
                sink_head = head + (row_offset + i) % head_group
            else:
                sink_head = head + i // rows_per_head if rows_per_head else head
            sink = sinks[sink_head] * LOG2E
            maximum = T.max(scores_max[i] * scale, sink)
            weight = T.exp2(scores_max[i] * scale - maximum)
            row_scale[i] = T.if_then_else(
                (logsum[i] > 0) & (sink < T.infinity(accum_dtype)),
                weight / (logsum[i] * weight + T.exp2(sink - maximum)),
                0,
            )

    return sink_scale


def make_dense_sink_scale(scale, block_rows, head_of=None):
    """Merge a zero-value sink into a completed online softmax state.

    The returned factor multiplies the attention output; it needs the fully reduced row sum,
    kept apart from the maximum so large logits cannot round it away. ``scale`` converts the
    running maximum to base-2 logits. Row ``i`` takes the sink of head
    ``head_base + i * head_stride``, or of ``head_of(i, head_base, head_stride)`` when given.
    """

    @T.macro
    def sink_scale(logsum, scores_max, sinks, factors, head_base, head_stride, valid_rows):
        for i in T.Parallel(block_rows):
            if i < valid_rows:
                sink = (
                    sinks[
                        head_base + i * head_stride
                        if head_of is None
                        else head_of(i, head_base, head_stride)
                    ]
                    * LOG2E
                )
                maximum = T.max(scores_max[i] * scale, sink)
                mass = logsum[i] * T.exp2(scores_max[i] * scale - maximum)
                factors[i] = T.if_then_else(
                    (logsum[i] > 0) & (sink < T.infinity("float32")),
                    mass / (mass + T.exp2(sink - maximum)),
                    0.0,
                )
            else:
                factors[i] = 1.0

    return sink_scale


def make_store_lse(scale, block_rows):
    """A macro writing the natural-log log-sum-exp of a finished online softmax.

    Row ``i`` goes to ``Lse[batch, head, row0 + i]`` where that is below ``num_rows``; a row
    that saw no key gets ``-inf``. ``scale`` converts the running maximum to base-2 logits.
    """

    @T.macro
    def store_lse(Lse, logsum, scores_max, batch, head, row0, num_rows):
        for i in T.Parallel(block_rows):
            if row0 + i < num_rows:
                Lse[batch, head, row0 + i] = T.if_then_else(
                    logsum[i] > 0,
                    T.log(logsum[i]) + scores_max[i] * T.cast(scale / LOG2E, "float32"),
                    -T.infinity("float32"),
                )

    return store_lse


def make_online_softmax(scale, accum_dtype, block_rows, block_cols):
    """Create the online softmax update step as a T.macro.

    The running maximum never decreases across tiles, so ``scores_scale`` stays in ``[0, 1]``.
    The caller casts ``acc_s`` afterwards and rescales ``acc_o``. A kernel where a block may be
    fully masked uses ``make_online_softmax_with_mask_guard`` instead; *accum_dtype* is unused and
    keeps the two interchangeable.
    """

    @T.macro
    def online_softmax(acc_s, scores_max, scores_max_prev, scores_scale, scores_sum, logsum):
        T.copy(scores_max, scores_max_prev)
        T.reduce_max(acc_s, scores_max, dim=1, clear=False)
        for i in T.Parallel(block_rows):
            scores_scale[i] = T.exp2((scores_max_prev[i] - scores_max[i]) * scale)
        for i, j in T.Parallel(block_rows, block_cols):
            acc_s[i, j] = T.exp2(acc_s[i, j] * scale - scores_max[i] * scale)
        T.reduce_sum(acc_s, scores_sum, dim=1)
        for i in T.Parallel(block_rows):
            logsum[i] = logsum[i] * scores_scale[i] + scores_sum[i]

    return online_softmax


def make_online_softmax_with_mask_guard(scale, accum_dtype, block_rows, block_cols):
    """Create an online softmax T.macro for blocks that may be fully masked.

    The running maximum never decreases, and it is clamped to at least ``-1e38`` so
    ``exp2(-inf - (-inf))`` never produces NaN. The rescale subtracts the two maxima before
    scaling: scaling each side first lets fast math fuse an FMA whose rounding error at
    ``-1e38`` overflows exp2.
    """

    @T.macro
    def online_softmax(acc_s, scores_max, scores_max_prev, scores_scale, scores_sum, logsum):
        T.copy(scores_max, scores_max_prev)
        T.fill(scores_max, -T.infinity(accum_dtype))
        T.reduce_max(acc_s, scores_max, dim=1, clear=False)
        for i in T.Parallel(block_rows):
            scores_max[i] = T.max(scores_max[i], scores_max_prev[i])
        for i in T.Parallel(block_rows):
            scores_max[i] = T.max(scores_max[i], T.cast(-1e38, accum_dtype))
        for i in T.Parallel(block_rows):
            scores_scale[i] = T.exp2((scores_max_prev[i] - scores_max[i]) * scale)
        for i, j in T.Parallel(block_rows, block_cols):
            acc_s[i, j] = T.exp2(acc_s[i, j] * scale - scores_max[i] * scale)
        T.reduce_sum(acc_s, scores_sum, dim=1)
        for i in T.Parallel(block_rows):
            logsum[i] = logsum[i] * scores_scale[i] + scores_sum[i]

    return online_softmax


def make_ws_lazy_max(block_rows, block_cols):
    """Create the lazy running-max step of a warp-specialized consumer.

    The macro folds a WGMMA score tile into the running maximum ``sm`` and sets ``alpha`` to the
    factor that rescales earlier tiles. ``item_scale`` converts raw scores to base-2 logits and
    may change between work items. The maximum moves only when it grows by more than
    ``8 / item_scale``, so most tiles skip the output rescale.
    """

    @T.macro
    def ws_lazy_max(acc_s, sm, smp, alpha, red, item_scale):
        T.copy(sm, smp)
        # Per-thread partial maxima over the column groups, then one cross-thread reduce.
        T.reduce_max(T.reshape(acc_s, [block_rows, block_cols // 8, 8]), red, dim=1, clear=True)
        T.reduce_max(red, sm, dim=1, clear=False, batch=2)
        for i in T.Parallel(block_rows):
            sm[i] = T.if_then_else((sm[i] - smp[i]) * item_scale > 8.0, sm[i], smp[i])
            alpha[i] = 1.0
            if sm[i] != smp[i]:
                alpha[i] = T.exp2(smp[i] * item_scale - sm[i] * item_scale)

    return ws_lazy_max


def make_ws_online_softmax(block_rows, block_cols):
    """Create the lazy-rescale online softmax step of a warp-specialized consumer.

    The macro runs the :func:`make_ws_lazy_max` step, then leaves the tile's probabilities in
    ``acc_s``; the caller adds the row sums.
    """
    ws_lazy_max = make_ws_lazy_max(block_rows, block_cols)

    @T.macro
    def ws_online_softmax(acc_s, sm, smp, alpha, red, item_scale):
        ws_lazy_max(acc_s, sm, smp, alpha, red, item_scale)
        for i, j in T.Parallel(block_rows, block_cols):
            acc_s[i, j] = T.exp2(acc_s[i, j] * item_scale - sm[i] * item_scale)

    return ws_online_softmax


def make_add_partial_sums(block_rows, block_cols):
    """A macro adding a probability tile to per-thread partial row sums.

    Column ``j`` of the ``[block_rows, 16]`` fragment ``lp`` sums score columns ``j``,
    ``j + 16``, ..., which the WGMMA accumulator layout keeps in one thread, so no step
    reduces across threads. A given ``alpha`` first rescales ``lp`` row by row.
    """

    @T.macro
    def add_partial_sums(acc_s, lp, alpha=None):
        if alpha is not None:
            for i, j in T.Parallel(block_rows, 16):
                lp[i, j] *= alpha[i]
        for t in T.unroll(block_cols // 16):
            for i, j in T.Parallel(block_rows, 16):
                lp[i, j] += acc_s[i, j + t * 16]

    return add_partial_sums


def make_apply_softcap(score_scale, softcap, accum_dtype, block_rows, block_cols):
    """A macro mapping each raw score to ``softcap * tanh(score * score_scale / softcap)``,
    keeping masked ``-inf`` entries."""

    @T.macro
    def apply_softcap(acc_s):
        for i, j in T.Parallel(block_rows, block_cols):
            capped = T.cast(softcap, accum_dtype) * T.tanh(
                acc_s[i, j] * T.cast(score_scale / softcap, accum_dtype)
            )
            acc_s[i, j] = T.if_then_else(
                acc_s[i, j] == -T.infinity(accum_dtype),
                -T.infinity(accum_dtype),
                capped,
            )

    return apply_softcap


def make_rescale(block_rows, head_dim):
    """A macro scaling each row of the ``[block_rows, head_dim]`` accumulator ``acc_o``."""

    @T.macro
    def rescale(acc_o, scores_scale):
        for i, j in T.Parallel(block_rows, head_dim):
            acc_o[i, j] *= scores_scale[i]

    return rescale

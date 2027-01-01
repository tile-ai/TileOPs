"""Softmax / log-softmax of long rows read once and kept on chip.

A CTA holds its part of a row partly in registers and the rest in shared memory, reads it
once, and writes the result from there. A row larger than one SM's on-chip storage is split
across a thread-block cluster; the CTAs of a cluster exchange their partial ``(max, sum)``
through each other's shared memory.

A handful of long rows, which a CTA a row leaves most SMs idle for, takes the widest cluster
a row instead, each CTA's share held in registers; so do many 16-bit rows of whole shares
of eight vectors a thread, on a portable cluster. See :class:`SoftmaxClusterSplitKernel`.
"""

import operator

import tilelang
import tilelang.language as T
import torch

from tileops._kernels.build_target import target_cache
from tileops._kernels.constants import (
    LOG2E,
    MAX_PORTABLE_CLUSTER_BLOCKS,
    VECTOR_ACCESS_BYTES,
    WARP_LANES,
    WARP_SHUFFLE_STAGES,
)
from tileops.contracts.reduction import SoftmaxCall
from tileops_nvidia_h200._csrc import csrc_include
from tileops_nvidia_h200.reduction._primitives import (
    AUTOTUNE_THREADS,
    FRAGMENT_ELEMS_PER_THREAD,
    fold_max_sum,
    fold_max_sum_into,
)
from tileops_nvidia_h200.reduction.softmax import PlannedSoftmaxKernel
from tileops_nvidia_h200.streaming_load import load16
from tileops_nvidia_h200.tiling import align_up
from tileops_nvidia_h200.warp_reduce import warp_reduce

__all__ = ["SoftmaxClusterSplitKernel", "SoftmaxOnChipKernel"]


@target_cache(maxsize=32)
def _softmax_on_chip_kernel(
    M, N, op_kind, dtype, out_dtype, cluster, threads, held_vectors, ctas_per_sm
):
    """Build the program for ``(M, N)`` rows, each split across ``cluster`` CTAs.

    A CTA takes ``N // cluster`` columns: ``held_vectors`` 16-byte vectors a thread in
    registers, the rest staged in shared memory.
    The buffers are viewed as ``(M * cluster, N // cluster)``, one CTA a row of the view.
    """
    vec = VECTOR_ACCESS_BYTES // getattr(torch, dtype).itemsize
    chunk = N // cluster
    held = threads * held_vectors * vec
    staged = chunk - held
    staged_vectors = staged // (threads * vec)
    warps = threads // WARP_LANES
    # Floats a CTA's partial (max, sum) takes in a peer's shared memory.
    slot = 2
    # Warp maxima and sums, then one slot a CTA of the cluster; a CTA's own stays unused.
    own = 2 * warps
    neg_inf = float("-inf")
    # The output's exponent is raised by this many before the exp2 and the result scaled
    # back by a multiply, which keeps a subnormal probability.
    exp_bias = 64
    # Each width takes the order that runs faster for it. A 16-bit row takes its warp's
    # maximum before its terms, so the warp's sums add without a rescaling; an fp32 row
    # folds the warp's (max, sum) pairs after its terms.
    max_first = getattr(torch, dtype).itemsize == 2

    @tilelang.jit(
        out_idx=[1],
        compile_flags=csrc_include("cluster_partials.h", "approx_math.h"),
    )
    def build():
        def term(value, peak):
            """``exp(value - peak)`` of one element for the sum, which is at least one: a
            subnormal term reads as zero."""
            return T.call_extern(
                "float32", "tileops::approx_exp2", (T.cast(value, "float32") - peak) * LOG2E
            )

        def row_scale(total):
            """What a row's result takes from its sum: ``log2(sum)`` less the exponent
            bias, or ``log(sum)``."""
            if op_kind == "softmax":
                return T.log2(total) - float(exp_bias)
            return T.log(total)

        def finish(value, peak, scale):
            """The result for one element: exp(x - max) / sum, or x - max - log(sum)."""
            if op_kind == "softmax":
                # The division is one more term of the exponent, which the scaling
                # takes in the same FFMA.
                biased = T.call_extern(
                    "float32",
                    "tileops::approx_exp2",
                    (T.cast(value, "float32") - peak) * LOG2E - scale,
                )
                return biased * (2.0**-exp_bias)
            return T.cast(value, "float32") - peak - scale

        @T.prim_func
        def main(
            x: T.Tensor((M * cluster, chunk), dtype),
            y: T.Tensor((M * cluster, chunk), out_dtype),
        ):
            with T.ClusterKernel(M * cluster, threads=threads, cluster_dims=cluster) as cta:
                T.annotate_min_blocks_per_sm(ctas_per_sm)
                tx = T.get_thread_binding()
                rank = cta % cluster
                values = T.alloc_local([held_vectors * vec], dtype)
                piece = T.alloc_local([vec], dtype)
                peaks = T.alloc_local([vec], dtype)
                out = T.alloc_local([vec], out_dtype)
                stat = T.alloc_local([2], "float32")  # running (max, sum)
                peer = T.alloc_local([2], "float32")
                tile = T.alloc_shared((1, staged), dtype)
                # One buffer for the warp pairs and the partials: a peer writes its pair while
                # this CTA still folds its warps, so no slot may share their storage.
                sums = T.alloc_shared([own + slot * cluster], "float32")
                # One arrival, here; the peers' stores complete its bytes. A store reads
                # registers, so a CTA may leave once it has received every partial.
                received = T.alloc_barrier([1])
                if tx == 0:
                    T.mbarrier_arrive_expect_tx(received[0], 8 * (cluster - 1))
                # Peers may write here once this CTA's barrier is initialized; their wait
                # for that overlaps the loads below.
                T.cluster_arrive_relaxed()

                for v in T.unroll(held_vectors):
                    load16(values, v * vec, x, (cta, (v * threads + tx) * vec))
                # Staged through registers: T.copy lowers to the same vector copy, without
                # a cache policy.
                for v in T.unroll(staged_vectors):
                    load16(piece, 0, x, (cta, held + (v * threads + tx) * vec))
                    for i in T.vectorized(vec):
                        tile[0, (v * threads + tx) * vec + i] = piece[i]

                # The maximum is one of the values: taken in their own type, two 16-bit
                # elements a lane-wide instruction.
                for i in T.vectorized(vec):
                    peaks[i] = values[i]
                for v in T.unroll(1, held_vectors):
                    for i in T.vectorized(vec):
                        peaks[i] = T.max(peaks[i], values[v * vec + i])
                for v in T.serial(staged_vectors):
                    for i in T.vectorized(vec):
                        piece[i] = tile[0, (v * threads + tx) * vec + i]
                    for i in T.vectorized(vec):
                        peaks[i] = T.max(peaks[i], piece[i])
                stat[0] = T.cast(peaks[0], "float32")
                for i in T.unroll(1, vec):
                    stat[0] = T.max(stat[0], T.cast(peaks[i], "float32"))
                if max_first:
                    warp_reduce(stat, T.max)
                stat[1] = T.cast(0, "float32")
                if stat[0] != neg_inf:
                    for j in T.unroll(held_vectors * vec):
                        stat[1] += term(values[j], stat[0])
                    for v in T.serial(staged_vectors):
                        for i in T.vectorized(vec):
                            piece[i] = tile[0, (v * threads + tx) * vec + i]
                        for i in T.unroll(vec):
                            stat[1] += term(piece[i], stat[0])
                if max_first:
                    warp_reduce(stat, operator.add, first=1)
                else:
                    warp_reduce(stat, fold_max_sum_into, 2, peer=peer)
                if tx % WARP_LANES == 0:
                    sums[2 * (tx // WARP_LANES)] = stat[0]
                    sums[2 * (tx // WARP_LANES) + 1] = stat[1]
                T.sync_threads()
                stat[0] = T.cast(neg_inf, "float32")
                stat[1] = T.cast(0, "float32")
                for w in T.unroll(warps):
                    stat[0], stat[1] = fold_max_sum(stat[0], stat[1], sums[2 * w], sums[2 * w + 1])

                # Every peer's barrier is initialized past this wait.
                T.cluster_wait()
                # st.async takes a peer's memory only, so a CTA keeps its own pair in
                # registers.
                if tx < cluster and tx != rank:
                    T.call_extern(
                        "handle",
                        "tileops::send_partial2",
                        T.address_of(sums[own + slot * rank]),
                        T.address_of(received[0]),
                        tx,
                        stat[0],
                        stat[1],
                    )
                T.mbarrier_wait_parity(received[0], 0)
                for p in T.unroll(cluster):
                    if p != rank:
                        stat[0], stat[1] = fold_max_sum(
                            stat[0],
                            stat[1],
                            sums[own + slot * p],
                            sums[own + slot * p + 1],
                        )
                scale = row_scale(stat[1])

                for v in T.unroll(held_vectors):
                    for i in T.unroll(vec):
                        out[i] = T.cast(
                            finish(values[v * vec + i], stat[0], scale),
                            out_dtype,
                        )
                    for i in T.vectorized(vec):
                        y[cta, (v * threads + tx) * vec + i] = out[i]
                for v in T.serial(staged_vectors):
                    for i in T.vectorized(vec):
                        piece[i] = tile[0, (v * threads + tx) * vec + i]
                    for i in T.unroll(vec):
                        out[i] = T.cast(finish(piece[i], stat[0], scale), out_dtype)
                    for i in T.vectorized(vec):
                        y[cta, held + (v * threads + tx) * vec + i] = out[i]

        return main

    return build


class SoftmaxOnChipKernel(PlannedSoftmaxKernel):
    """Softmax / log-softmax reading each row once from registers and shared memory.

    A row is split across the smallest power-of-two cluster of two to eight CTAs whose
    CTAs each take at most 64 KB of a 16-bit row or 32 KB of an fp32 one. Several CTAs
    share an SM, so one computes its exponentials while another loads or stores. Rows
    narrower than 32768 elements, and rows :class:`SoftmaxSplitKernel` splits, stay with
    the other kernels.
    """

    supported_archs: list[int] = [90]
    preferred_over = frozenset({"softmax_streaming"})

    @classmethod
    def _plan(cls, call: SoftmaxCall) -> tuple | None:
        """``(cluster, threads, held_vectors, ctas_per_sm)`` for *call*'s rows, or ``None``."""
        elem = call.dtype.itemsize
        # A 16384-element fp32 row runs faster on SoftmaxKernel.
        if call.n < 32768 or cls.split_seg_n(call) != 0:
            return None
        # A 16-bit element costs the same exponential as a 32-bit one in half the bytes,
        # so a 16-bit CTA takes twice the bytes for the same work.
        cta_bytes = 64 * 1024 if elem == 2 else 32 * 1024
        cluster = 2
        while call.n * elem > cluster * cta_bytes and cluster < 8:
            cluster *= 2
        if call.n % cluster:
            return None
        share = call.n // cluster * elem
        # (threads, bytes a CTA holds in registers, CTAs an SM) by the share a CTA takes;
        # the rest of a share is staged in shared memory.
        if share <= 32 * 1024:
            threads, held_bytes, ctas_per_sm = 128, 16 * 1024, 4
        elif share <= 64 * 1024:
            threads, held_bytes, ctas_per_sm = 256, 32 * 1024, 3
        else:
            threads, held_bytes, ctas_per_sm = 128, 64 * 1024, 1
        staged = share - held_bytes
        if staged <= 0 or share % (threads * VECTOR_ACCESS_BYTES):
            return None
        # Each CTA keeps 1 KB for its sums and barrier rather than the row.
        if staged * ctas_per_sm > call.smem_budget - ctas_per_sm * 1024:
            return None
        return cluster, threads, held_bytes // (threads * VECTOR_ACCESS_BYTES), ctas_per_sm

    @classmethod
    def refusal(cls, call: SoftmaxCall) -> str | None:
        if cls._plan(call) is None:
            return f"no plan of this kernel holds a row of {call.n}"
        return super().refusal(call)

    def __init__(self, call: SoftmaxCall):
        super().__init__(call)
        self.cluster, threads, held_vectors, ctas_per_sm = self._plan(call)
        self.kernel = _softmax_on_chip_kernel(
            call.m,
            call.n,
            call.op_kind,
            self.dtype_str,
            self.dtype_to_str(call.out_dtype),
            self.cluster,
            threads,
            held_vectors,
            ctas_per_sm,
        )
        self.init_config()


@target_cache(maxsize=32)
def _softmax_cluster_split_kernel(M, N, op_kind, dtype, out_dtype, cluster, threads, min_blocks):
    """Build the softmax or log_softmax of ``(M, N)`` rows, each split across ``cluster`` CTAs
    in registers.

    A CTA holds ``N // cluster`` columns, vector ``v * threads + tx`` in thread ``tx``. The
    row's ``(max, sum)`` is found in three folds -- a warp, the CTA's warps, the cluster's
    CTAs -- and each takes the maximum first, so the exponential of a pair is taken once at
    each fold rather than at every step of a pairwise chain. Each element's exponential is
    taken once, against its warp's maximum; softmax keeps it until the output scales it, and
    log_softmax keeps the element instead.

    ``min_blocks`` is the CTAs each SM must keep resident, or 0 for no bound.
    """
    vec = VECTOR_ACCESS_BYTES // getattr(torch, dtype).itemsize
    chunk = N // cluster
    chunk_vectors = chunk // vec
    vectors = -(-chunk_vectors // threads)
    whole = chunk_vectors % threads == 0
    held = vectors * vec
    warps = threads // WARP_LANES
    neg_inf = float("-inf")
    # Exponentials are taken this many octaves up and the output scaled back by a multiply,
    # so a probability below the smallest normal float stays subnormal rather than zero.
    exp_bias = 64
    # A float16 maximum times log2(e) is finite in fp32, so a float16 term is shifted by
    # max * log2(e) inside one FFMA; a wider type's maximum can overflow that product, and
    # its terms subtract the maximum first.
    # In log-softmax the output subtracts the exact maximum, so rounding the shift
    # inside the exponential would leave a residual even at a single dominant peak.
    fold = dtype == "float16" and op_kind == "softmax"
    # A view of 2**31 elements or more indexes its rows in int64: the int32 product of row
    # and row length would overflow.
    wide_index = M * N >= 2**31

    @tilelang.jit(
        out_idx=[1],
        compile_flags=csrc_include("cluster_partials.h", "approx_math.h"),
    )
    def build():
        def warp_max(value):
            """*value*'s maximum over the warp, in every lane."""
            for stage in range(WARP_SHUFFLE_STAGES):
                value = T.max(
                    value, T.shfl_xor(value, T.int32(WARP_LANES // 2) >> stage, width=WARP_LANES)
                )
            return value

        def warp_sum(value):
            """*value*'s sum over the warp, in every lane."""
            for stage in range(WARP_SHUFFLE_STAGES):
                value = value + T.shfl_xor(
                    value, T.int32(WARP_LANES // 2) >> stage, width=WARP_LANES
                )
            return value

        @T.macro
        def fold_pairs(pair, stat, at):
            """Fold the warp's lanes' ``(max, sum)`` *pair* into ``stat[at]``, ``stat[at + 1]``.

            An all-negative-infinity warp has zero sum. A NaN among those values
            leaves the same maximum but a NaN sum, which the row must retain.
            """
            stat[at] = warp_max(pair[0])
            stat[at + 1] = warp_sum(
                T.if_then_else(
                    pair[1] == 0,
                    T.cast(0, "float32"),
                    pair[1] * T.exp2((pair[0] - stat[at]) * LOG2E),
                )
            )

        @T.prim_func
        def main(
            x: T.Tensor((M * cluster, chunk), dtype),
            y: T.Tensor((M * cluster, chunk), out_dtype),
        ):
            with T.ClusterKernel(M * cluster, threads=threads, cluster_dims=cluster) as cta:
                if min_blocks > 0:
                    T.annotate_min_blocks_per_sm(min_blocks)
                tx = T.get_thread_binding()
                lane = tx % WARP_LANES
                rank = cta % cluster
                raw = T.alloc_local([held], dtype)
                if op_kind == "softmax":
                    vals = T.alloc_local([held], "float32")
                out = T.alloc_local([vec], out_dtype)
                peaks = T.alloc_local([vec], dtype)
                # The warp's (max, sum), then the CTA's, then the row's.
                stat = T.alloc_local([6], "float32")
                pair = T.alloc_local([2], "float32")
                # The warp's shift of the exponents.
                shift = T.alloc_local([1], "float32")
                # One buffer for the warp pairs and the peers' pairs: a peer writes its pair
                # while this CTA still folds its warps, so no slot may share their storage.
                pairs = T.alloc_shared([2 * (warps + cluster)], "float32")
                received = T.alloc_barrier([1])
                if tx == 0:
                    T.mbarrier_arrive_expect_tx(received[0], 8 * (cluster - 1))
                T.cluster_arrive_relaxed()

                for v in T.unroll(vectors):
                    if whole or v * threads + tx < chunk_vectors:
                        row = T.cast(cta, "int64") if wide_index else cta
                        load16(raw, v * vec, x, (row, (v * threads + tx) * vec))
                if op_kind == "softmax":
                    for v in T.unroll(vectors):
                        for i in T.unroll(vec):
                            vals[v * vec + i] = T.if_then_else(
                                whole or v * threads + tx < chunk_vectors,
                                T.cast(raw[v * vec + i], "float32"),
                                neg_inf,
                            )
                # The maximum is one of the values: taken in their own type, two 16-bit
                # elements a lane-wide instruction.
                for i in T.vectorized(vec):
                    peaks[i] = T.cast(neg_inf, dtype)
                for v in T.unroll(vectors):
                    if whole or v * threads + tx < chunk_vectors:
                        for i in T.vectorized(vec):
                            peaks[i] = T.max(peaks[i], raw[v * vec + i])
                stat[0] = T.cast(peaks[0], "float32")
                for i in T.unroll(1, vec):
                    stat[0] = T.max(stat[0], T.cast(peaks[i], "float32"))
                stat[0] = warp_max(stat[0])
                # A warp of only -inf shifts by zero: its terms are exp(-inf) = 0, not NaN.
                pair[0] = T.if_then_else(stat[0] == neg_inf, T.cast(0, "float32"), stat[0])
                if fold:
                    # The shift rounds max * log2(e) - bias, below 2**17 for a float16
                    # maximum, by at most 2**-8; a warp's terms and its share of the sum
                    # carry that rounding alike, so between warps it scales a probability
                    # by a factor within 2**(2**-7) of one.
                    shift[0] = T.ieee_fmaf(pair[0], LOG2E, -float(exp_bias))
                stat[1] = T.cast(0, "float32")
                if op_kind == "softmax":
                    for i in T.unroll(held):
                        vals[i] = T.call_extern(
                            "float32",
                            "tileops::approx_exp2",
                            T.ieee_fmaf(vals[i], LOG2E, -shift[0])
                            if fold
                            else (vals[i] - pair[0]) * LOG2E + float(exp_bias),
                        )
                        stat[1] = stat[1] + vals[i]
                else:
                    for v in T.unroll(vectors):
                        if whole or v * threads + tx < chunk_vectors:
                            for i in T.unroll(vec):
                                x_f32 = T.cast(raw[v * vec + i], "float32")
                                stat[1] = stat[1] + T.call_extern(
                                    "float32",
                                    "tileops::approx_exp2",
                                    (x_f32 - pair[0]) * LOG2E + float(exp_bias),
                                )
                stat[1] = warp_sum(stat[1])
                if lane == 0:
                    pairs[2 * (tx // WARP_LANES)] = stat[0]
                    pairs[2 * (tx // WARP_LANES) + 1] = stat[1]
                T.sync_threads()

                # Lane w of every warp folds warp w's pair.
                pair[0] = T.if_then_else(lane < warps, pairs[2 * T.min(lane, warps - 1)], neg_inf)
                pair[1] = T.if_then_else(
                    lane < warps, pairs[2 * T.min(lane, warps - 1) + 1], T.cast(0, "float32")
                )
                fold_pairs(pair, stat, 2)

                # Every peer's barrier is initialized past this wait.
                T.cluster_wait()
                # st.async takes a peer's memory only, so a CTA keeps its own pair in
                # registers.
                if tx < cluster and tx != rank:
                    T.call_extern(
                        "handle",
                        "tileops::send_partial2",
                        T.address_of(pairs[2 * (warps + rank)]),
                        T.address_of(received[0]),
                        tx,
                        stat[2],
                        stat[3],
                    )
                T.mbarrier_wait_parity(received[0], 0)
                pair[0] = T.if_then_else(
                    lane == rank,
                    stat[2],
                    T.if_then_else(
                        lane < cluster, pairs[2 * (warps + T.min(lane, cluster - 1))], neg_inf
                    ),
                )
                # A CTA never writes its own peer slot. Padded lanes must contribute a
                # zero sum even when their clamped address names that unwritten slot.
                pair[1] = T.if_then_else(
                    lane == rank,
                    stat[3],
                    T.if_then_else(
                        lane < cluster,
                        pairs[2 * (warps + T.min(lane, cluster - 1)) + 1],
                        T.cast(0, "float32"),
                    ),
                )
                fold_pairs(pair, stat, 4)

                if op_kind == "softmax":
                    # exp(warp max - row max) / sum: the sum carries the bias, which the
                    # factor puts back so the last multiply alone takes it out.
                    stat[1] = T.exp2(
                        (stat[0] - stat[4]) * LOG2E - T.log2(stat[5]) + float(exp_bias)
                    )
                    for v in T.unroll(vectors):
                        for i in T.unroll(vec):
                            out[i] = T.cast(
                                vals[v * vec + i] * stat[1] * (2.0**-exp_bias), out_dtype
                            )
                        if whole or v * threads + tx < chunk_vectors:
                            row = T.cast(cta, "int64") if wide_index else cta
                            for i in T.vectorized(vec):
                                y[row, (v * threads + tx) * vec + i] = out[i]
                else:
                    # Undo the power-of-two scale exactly before taking the log. Subtracting
                    # two logs would lose the small correction for a near-unit row sum.
                    log_sum = T.log(stat[5] * (2.0**-exp_bias))
                    for v in T.unroll(vectors):
                        if whole or v * threads + tx < chunk_vectors:
                            for i in T.unroll(vec):
                                out[i] = T.cast(
                                    (T.cast(raw[v * vec + i], "float32") - stat[4]) - log_sum,
                                    out_dtype,
                                )
                            for i in T.vectorized(vec):
                                y[cta, (v * threads + tx) * vec + i] = out[i]

        return main

    return build


class SoftmaxClusterSplitKernel(PlannedSoftmaxKernel):
    """Softmax of long rows, each split across a thread-block cluster in registers.

    Serves same-dtype softmax and log-softmax on SM90. A handful of long rows, the
    calls :class:`SoftmaxSplitKernel` would split, take a 16-CTA cluster a row whose CTAs
    each read and write at most 48 KB of whole 16-byte vectors. Where the split exchanges
    segment statistics through global memory across a grid barrier, a cluster exchanges one
    ``(max, sum)`` pair per CTA through its peers' shared memory, and every fold of pairs is
    a shuffle tree. For softmax alone, many 16-bit rows take a cluster of 16 or 32 KB shares,
    held whole; see :meth:`_plan`.
    """

    supported_archs: list[int] = [90]
    preferred_over = frozenset({"softmax_split", "softmax_on_chip"})

    @classmethod
    def _plan(cls, call: SoftmaxCall) -> tuple | None:
        """``(cluster, threads, min_blocks)`` for *call*'s rows, or ``None``."""
        # A widened output writes each 16-byte input vector as two, which runs slower than
        # the split: it moves six bytes an element instead of four.
        if call.out_dtype != call.dtype:
            return None
        if cls.split_seg_n(call) > 0:
            # The widest cluster SM90 launches, which a kernel opts into past the portable 8.
            cluster = 16
            # Vectors a thread holds: the fewest threads that keep a thread's exponentials
            # within 40 fp32 registers for a 16-bit row and 20 for an fp32 one.
            vectors_per_thread = 5
            # Bytes a CTA reads and writes at most. A cluster moves a row through 16 SMs where
            # the split spreads it over the device, so a CTA's share bounds the cluster's
            # time; past this share the split is faster.
            max_cta_bytes = 48 * 1024
            vec = VECTOR_ACCESS_BYTES // call.dtype.itemsize
            if (
                call.n % (cluster * vec)
                or 2 * call.n * call.dtype.itemsize > cluster * max_cta_bytes
            ):
                return None
            chunk_vectors = call.n // (cluster * vec)
            threads = -(-chunk_vectors // vectors_per_thread)
            return cluster, align_up(threads, WARP_LANES), 0
        # With many rows the on-chip log-softmax already saturates memory bandwidth.
        if call.op_kind != "softmax":
            return None
        # Many rows hold each share in registers and keep every element's fp32 term, so
        # an element is exponentiated once. A 16-bit row at the DRAM rate asks for an
        # exponential every two bytes, twice an fp32 row's rate, which is where a second
        # exponential an element costs the most.
        if call.dtype.itemsize != 2:
            return None
        # A shorter row fits one CTA's registers whole, its fragment budget a thread across
        # the widest CTA the row kernels plan, and needs no cluster.
        if call.n < FRAGMENT_ELEMS_PER_THREAD * max(AUTOTUNE_THREADS):
            return None
        # Eight 16-byte vectors a thread, so each SM keeps that many loads in flight for every
        # resident thread. A row of two shares of ``wide`` threads takes a cluster of
        # two: SM90 places clusters of two CTAs in every CTA slot, where wider clusters leave
        # some slots idle; ``wide`` threads keep as many threads an SM resident as 128-thread
        # CTAs do. A wider row takes 128-thread CTAs, so the CTAs of a cluster take an SM in
        # the smallest steps its register file allows.
        vectors, wide = 8, 256
        row_bytes = call.n * call.dtype.itemsize
        threads = wide if row_bytes == 2 * wide * vectors * VECTOR_ACCESS_BYTES else 128
        share = threads * vectors * VECTOR_ACCESS_BYTES
        if row_bytes % share or row_bytes // share > MAX_PORTABLE_CLUSTER_BLOCKS:
            return None
        # A thread holds an fp32 term for each element it holds; ptxas gives the program 16
        # registers more, for the row statistics and addresses. That sets the CTAs an SM
        # keeps resident.
        terms = vectors * VECTOR_ACCESS_BYTES // call.dtype.itemsize
        resident = call.regs_per_sm // (threads * (terms + 16))
        # A partial last wave leaves up to one wave of SMs idle: a grid of 100 waves or more
        # keeps that under 1% of the kernel's time.
        if call.m * (row_bytes // share) < 100 * resident * call.sm_count:
            return None
        return row_bytes // share, threads, resident

    @classmethod
    def refusal(cls, call: SoftmaxCall) -> str | None:
        if cls._plan(call) is None:
            return (
                "not a same-dtype split of whole vectors and at most 48 KB a CTA, "
                "nor many 16-bit rows of whole 16 or 32 KB shares on a portable cluster"
            )
        return super().refusal(call)

    def __init__(self, call: SoftmaxCall):
        super().__init__(call)
        self.cluster, threads, min_blocks = self._plan(call)
        self.kernel = _softmax_cluster_split_kernel(
            call.m,
            call.n,
            call.op_kind,
            self.dtype_str,
            self.dtype_to_str(call.out_dtype),
            self.cluster,
            threads,
            min_blocks,
        )
        self.init_config()

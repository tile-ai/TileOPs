"""The manifold hyper-connection pre step.

The projection launch multiplies the flattened streams by ``fn`` on the tensor cores and
sums their squares, split over the reduction axis when the tokens are too few to fill the
device. ``fn`` takes part as three bfloat16 terms whose sum is its float32 value, so every
product is exact, and each 64-channel step's products are added to float32 accumulators. A
warpgroup of the projection splits each step's slice of ``fn`` as it arrives. The mix launch
reduces the splits and, one block per token, computes the mixes, runs Sinkhorn in one warp
and writes the weighted stream sum. A call of a few tokens runs one launch instead: its
blocks multiply by ``fn`` in float32 on CUDA cores, and the last to finish mixes.
"""

import math
import operator

import tilelang
import tilelang.language as T
import torch

from tileops._csrc import csrc_include
from tileops._kernels.build_target import (
    CUDA_BF16_COMPILE_FLAGS,
    CUDA_COMPILE_FLAGS,
    target_cache,
)
from tileops._kernels.constants import (
    SHARED_BUFFER_ALIGN_BYTES,
    WARP_LANES,
    WARPGROUP_THREADS,
    WGMMA_ROWS,
)
from tileops._kernels.gemm.wgmma import load_a_64x64, wgmma_64xn_k64_rs
from tileops._kernels.kernel_base import CompiledProgram, Kernel
from tileops._kernels.norm.rms_norm import paired_width, scaled_element, widened_square
from tileops._kernels.sequence_modeling.hyper_connection.call_spec import (
    HyperConnectionPostPreCall,
    HyperConnectionPostPreFwdInterface,
    HyperConnectionPreCall,
    HyperConnectionPreFwdInterface,
)
from tileops._kernels.sequence_modeling.hyper_connection.post import (
    POST_CONFIG,
    post_program,
    post_regime,
)
from tileops._kernels.warp_reduce import warp_reduce

__all__ = ["HyperConnectionPostPreKernel", "HyperConnectionPreKernel"]

# Channels of one projection step, the k extent of ``load_a_64x64`` and
# ``wgmma_64xn_k64_rs``.
_STEP = 64

# Channels one block of the one-launch program multiplies by ``fn``. The last block sums
# every block's partial in order on the call's critical path, so a wider span means fewer
# partials to sum; it stays narrow enough that ``n * C`` still spreads ``fn``'s read over
# many blocks.
_DECODE_SPAN = 256

# Warps of a one-launch block, each multiplying its share of ``fn``'s rows.
_DECODE_WARPS = 8

# Threads of a one-launch block that write the stream sum, the second half of the block.
_DECODE_WRITERS = _DECODE_WARPS * WARP_LANES // 2

# The bits of a one-launch partial slot no block has written: a NaN with the sign and payload
# set, which no float32 arithmetic produces (a computed NaN is 0x7fffffff).
_EMPTY_SLOT = -1


def _projection_smem(block_m: int, num_stages: int, mix_rows: int) -> int:
    """Shared bytes of a projection of ``block_m``-token tiles and ``num_stages`` slots, each
    slot holding ``_STEP`` channels of the tokens and of the ``3 * mix_rows`` terms in bfloat16
    and of the ``mix_rows`` rows of ``fn`` in float32, plus the barriers' aligned slot."""
    return SHARED_BUFFER_ALIGN_BYTES + num_stages * _STEP * (
        2 * block_m + 2 * 3 * mix_rows + 4 * mix_rows
    )


@T.macro
def _split_terms(fn_s, terms, slot, tid, mix_rows):
    # Splits slot ``slot`` of ``fn_s`` (mix_rows x 64 float32) into three bfloat16 terms
    # summing to each value; term t of row r goes to row (slot * 3 + t) * mix_rows + r of the
    # 128-byte-swizzled ``terms``. Thread ``tid`` takes 4-value units tid, tid + 128, ... of a
    # row's 16.
    units = mix_rows * 16 // WARPGROUP_THREADS
    values = T.alloc_local((units, 4), "float32")
    word = T.alloc_local((3, 4), "uint32")
    packed = T.alloc_local((3, 2), "uint32")
    for j in T.unroll(units):
        for e in T.vectorized(4):
            values[j, e] = fn_s[slot, (tid + j * WARPGROUP_THREADS) // 16, tid % 16 * 4 + e]
    for j in T.unroll(units):
        for e in T.unroll(4):
            word[0, e] = T.reinterpret(values[j, e], "uint32") & T.uint32(0xFFFF0000)
            rest = values[j, e] - T.reinterpret(word[0, e], "float32")
            word[1, e] = T.reinterpret(rest, "uint32") & T.uint32(0xFFFF0000)
            word[2, e] = T.reinterpret(rest - T.reinterpret(word[1, e], "float32"), "uint32")
        for t in T.unroll(3):
            for h in T.unroll(2):
                packed[t, h] = (word[t, 2 * h] >> 16) | (word[t, 2 * h + 1] & T.uint32(0xFFFF0000))
            row = (slot * 3 + t) * mix_rows + (tid + j * WARPGROUP_THREADS) // 16
            for h in T.vectorized(2):
                terms[row * 32 + (tid % 16 // 2 ^ row % 8) * 4 + tid % 2 * 2 + h] = packed[t, h]


@T.macro
def _sum4(value, bits):
    # The sum of ``value`` over the four lanes differing in lane bits ``bits`` and ``2 * bits``.
    peer1 = T.alloc_var("float32", init=T.shfl_xor(value, bits))
    peer2 = T.alloc_var("float32", init=T.shfl_xor(value, 2 * bits))
    peer3 = T.alloc_var("float32", init=T.shfl_xor(value, 3 * bits))
    return (value + peer1) + (peer2 + peer3)


def _rcp(y):
    # FIXME(staged-rollout): a reciprocal through csrc ``approx_rcp``, not ``T.fast_rcp``.
    #
    # Broken invariant: a TileLang primitive replaces csrc where one exists.
    # Why: ``T.fast_rcp`` includes TileLang's math.h, whose libcu++ globals slow decode launches.
    # Cleanup: use ``T.fast_rcp`` once that include no longer slows decode launches.
    return T.call_extern("float32", "tileops::approx_rcp", y)


@T.macro
def _sinkhorn4(logit, repeat, eps):
    # Sinkhorn on a 4 x 4 matrix, entry (i, j) on the lane whose bits 3..0 are 4 * i + j: a
    # row softmax plus ``eps``, a column normalization, then ``repeat - 1`` row-then-column
    # normalizations.
    held = T.alloc_var("float32", init=logit)
    row_max = T.max(
        T.max(held, T.shfl_xor(held, 1)), T.max(T.shfl_xor(held, 2), T.shfl_xor(held, 3))
    )
    entry = T.alloc_var("float32", init=T.exp(held - row_max))
    entry = entry * _rcp(_sum4(entry, 1)) + eps
    entry = entry * _rcp(_sum4(entry, 4) + eps)
    for _ in T.serial(repeat - 1):
        entry = entry * _rcp(_sum4(entry, 1) + eps)
        entry = entry * _rcp(_sum4(entry, 4) + eps)
    return entry


@target_cache(maxsize=32)
def _prenorm_gemm_kernel(
    n: int,
    c: int,
    streams: int,
    splits: int,
    block_m: int,
    num_stages: int,
    trigger: bool,
):
    """Per split of the ``n * c`` reduction: ``partial = x @ fn^T`` and ``sqr = sum(x^2)``.

    ``x`` holds ``streams`` stored streams a token, 1 for a broadcast residual, whose one
    stream stands for all ``n``. Split ``s`` takes the 64-channel steps from ``s * steps //
    splits`` up to the next split's first, so a split count that does not divide the steps
    still fills the SMs. The last warp loads each step's ``block_m`` tokens and float32 slice
    of ``fn`` into a ring of ``num_stages`` slots. The warpgroup before it splits the slice
    into its three bfloat16 terms in the slot. Each warpgroup before that takes 64 of the
    tokens into registers, sums their squares and multiplies them by the terms, one 64 x 72
    WGMMA per 16 channels, the step's products added into float32. With ``trigger`` each
    block releases the dependent mix launch as it starts, so the mix's blocks may start while
    the projection runs.

    ``load_a_64x64`` and ``wgmma_64xn_k64_rs`` take read-only shared pointers whose extents
    cover all participating threads. The splitter writes the separate terms tile; pipeline
    barriers order reuse of each slot.
    """
    k_total = n * c
    mix_rows = n * n + 2 * n
    rows = 3 * mix_rows
    steps = k_total // _STEP
    workers = block_m // WGMMA_ROWS * WARPGROUP_THREADS
    threads = workers + WARPGROUP_THREADS + WARP_LANES
    regs = rows // 2
    tokens = T.dynamic("tokens", "int64")

    @tilelang.jit(
        out_idx=[2, 3],
        pass_configs={tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True},
        compile_flags=[*CUDA_BF16_COMPILE_FLAGS],
    )
    def _func():
        @T.prim_func
        def main(
            x: T.Tensor((tokens, streams * c), "bfloat16"),
            fn: T.Tensor((mix_rows, k_total), "float32"),
            partial: T.Tensor((splits, tokens, mix_rows), "float32"),
            sqr: T.Tensor((splits, tokens), "float32"),
        ):
            with T.Kernel(T.ceildiv(tokens, block_m), splits, threads=threads) as (bm, bs):
                x_s = T.alloc_shared((num_stages, block_m, _STEP), "bfloat16")
                fn_s = T.alloc_shared((num_stages, mix_rows, _STEP), "float32")
                terms_s = T.alloc_shared((num_stages, rows, _STEP), "bfloat16")
                T.annotate_layout(
                    {
                        x_s: tilelang.layout.make_swizzled_layout(x_s),
                        terms_s: tilelang.layout.make_swizzled_layout(terms_s),
                    }
                )
                # A slot is full once the loader's tokens land and the splitter's terms are
                # stored; the slice the splitter reads has a barrier of its own.
                full = T.alloc_barrier([WARP_LANES + WARPGROUP_THREADS] * num_stages)
                sliced = T.alloc_barrier([WARP_LANES] * num_stages)
                empty = T.alloc_barrier([workers] * num_stages)
                x_frag = T.alloc_local((16,), "uint32")
                tile = T.alloc_local((regs,), "float32")
                total = T.alloc_local((regs,), "float32")
                squares = T.alloc_local((2,), "float32")
                tx = T.get_thread_binding()
                if trigger:
                    T.pdl_trigger()
                m0 = bm * block_m
                first = bs * steps // splits
                count = (bs + 1) * steps // splits - first
                if tx >= workers + WARPGROUP_THREADS:
                    for g in T.serial(count):
                        slot = g % num_stages
                        T.barrier_wait(empty[slot], ((g // num_stages) & 1) ^ 1)
                        k0 = (first + g) * _STEP
                        x_k0 = k0 % c if streams == 1 else k0
                        T.tma_copy(
                            x[m0 : m0 + block_m, x_k0 : x_k0 + _STEP],
                            x_s[slot, :, :],
                            barrier=full[slot],
                        )
                        T.tma_copy(
                            fn[0:mix_rows, k0 : k0 + _STEP], fn_s[slot, :, :], barrier=sliced[slot]
                        )
                        T.barrier_arrive(sliced[slot])
                        T.barrier_arrive(full[slot])
                elif tx >= workers:
                    terms = T.make_tensor_from_addr(
                        T.access_ptr(terms_s[0, 0, 0], "w"),
                        (num_stages * rows * _STEP // 2,),
                        "uint32",
                        storage_scope="shared.dyn",
                    )
                    for g in T.serial(count):
                        slot = g % num_stages
                        T.barrier_wait(sliced[slot], (g // num_stages) & 1)
                        _split_terms(fn_s, terms, slot, tx - workers, mix_rows)
                        T.fence_proxy_async()
                        T.barrier_arrive(full[slot])
                else:
                    wg = tx // WARPGROUP_THREADS
                    wg_thread = tx % WARPGROUP_THREADS
                    for r in T.unroll(regs):
                        total[r] = 0.0
                    squares[0] = 0.0
                    squares[1] = 0.0
                    for g in T.serial(count):
                        slot = g % num_stages
                        T.barrier_wait(full[slot], (g // num_stages) & 1)
                        load_a_64x64(
                            T.access_ptr(x_s[slot, wg * WGMMA_ROWS, 0], "r", WGMMA_ROWS * _STEP),
                            x_frag,
                        )
                        # Even registers of the ``load_a_64x64`` layout hold the thread's upper
                        # row, odd ones the row 8 below.
                        step_squares = T.alloc_local((2,), "float32")
                        step_squares[0] = 0.0
                        step_squares[1] = 0.0
                        for i in T.unroll(16):
                            lo = T.reinterpret(x_frag[i] << T.uint32(16), "float32")
                            hi = T.reinterpret(x_frag[i] & T.uint32(0xFFFF0000), "float32")
                            step_squares[i % 2] += lo * lo
                            step_squares[i % 2] += hi * hi
                        squares[0] += step_squares[0]
                        squares[1] += step_squares[1]
                        wgmma_64xn_k64_rs(
                            tile,
                            x_frag,
                            T.access_ptr(terms_s[slot, 0, 0], "r", rows * _STEP),
                            rows,
                            "bfloat16",
                        )
                        T.wait_wgmma(0)
                        T.warpgroup_fence_operand(tile, num_regs=regs)
                        T.barrier_arrive(empty[slot])
                        for r in T.unroll(regs):
                            total[r] += tile[r]
                    # A thread holds rows ``row`` and ``row + 8`` of its warpgroup's 64.
                    row = (
                        m0
                        + wg * WGMMA_ROWS
                        + wg_thread // WARP_LANES * 16
                        + wg_thread % WARP_LANES // 4
                    )
                    # A quad's four lanes hold parts of the same two rows' sums of squares.
                    warp_reduce(squares, operator.add, count=2, lanes=4)
                    if wg_thread % 4 == 0:
                        if row < tokens:
                            sqr[bs, row] = squares[0]
                        if row + 8 < tokens:
                            sqr[bs, row + 8] = squares[1]
                    for cg in T.unroll(mix_rows // 8):
                        for h in T.unroll(2):
                            for e in T.unroll(2):
                                if row + 8 * h < tokens:
                                    partial[bs, row + 8 * h, 8 * cg + 2 * (wg_thread % 4) + e] = (
                                        total[4 * cg + 2 * h + e]
                                        + (
                                            total[4 * (cg + mix_rows // 8) + 2 * h + e]
                                            + total[4 * (cg + mix_rows // 4) + 2 * h + e]
                                        )
                                    )

        return main

    return _func()


@T.macro
def _share_splits(partial, sqr, part_s, t, tx, mix_rows, splits, parts):
    # Thread tx sums part tx // mix_rows of the splits of mix tx % mix_rows, part p being
    # splits [p * splits // parts, (p + 1) * splits // parts), and each of the first `parts`
    # threads part tx of the squares. A part one split short reads its last split
    # again and adds it as zero, so no load waits on a branch. The splits are the
    # projection's output, so the wait for it comes first.
    T.pdl_sync()
    if tx < parts * mix_rows:
        lo = tx // mix_rows * splits // parts
        hi = (tx // mix_rows + 1) * splits // parts
        acc = T.alloc_var("float32")
        acc = 0.0
        for sp in T.unroll(-(-splits // parts)):
            acc += (
                T.if_then_else(lo + sp < hi, 1.0, 0.0)
                * partial[T.min(lo + sp, hi - 1), t, tx % mix_rows]
            )
        part_s[tx // mix_rows, tx % mix_rows] = acc
    if tx < parts:
        lo = tx * splits // parts
        hi = (tx + 1) * splits // parts
        acc = T.alloc_var("float32")
        acc = 0.0
        for sp in T.unroll(-(-splits // parts)):
            acc += T.if_then_else(lo + sp < hi, 1.0, 0.0) * sqr[T.min(lo + sp, hi - 1), t]
        part_s[tx, mix_rows] = acc


@T.macro
def _token_mixes(
    partial,
    sqr,
    part_s,
    hc_scale,
    hc_base,
    post_mix,
    comb_mix,
    t,
    tx,
    n,
    mix_rows,
    splits,
    parts,
    k_total,
    rms_eps,
    hc_sinkhorn_eps,
    hc_post_mult_value,
    sinkhorn_repeat,
    mix_dtype,
    summed,
    threads,
):
    # The first warp of a mix block: its share of the splits, then the token's post and comb
    # mixes, Sinkhorn in the warp, rounded to mix_dtype.
    _share_splits(partial, sqr, part_s, t, tx, mix_rows, splits, parts)
    T.sync_threads(barrier_id=summed, arrive_count=threads)
    if tx < n:
        post_sum = T.alloc_var("float32")
        post_squares = T.alloc_var("float32")
        post_sum = 0.0
        post_squares = 0.0
        for p in T.unroll(parts):
            post_sum += part_s[p, n + tx]
            post_squares += part_s[p, mix_rows]
        post_mix[t, tx] = T.cast(
            T.sigmoid(
                post_sum * T.rsqrt(post_squares / k_total + rms_eps) * hc_scale[1] + hc_base[n + tx]
            )
            * hc_post_mult_value,
            mix_dtype,
        )
    lane = tx % (n * n)
    comb_sum = T.alloc_var("float32")
    comb_squares = T.alloc_var("float32")
    comb_sum = 0.0
    comb_squares = 0.0
    for p in T.unroll(parts):
        comb_sum += part_s[p, 2 * n + lane]
        comb_squares += part_s[p, mix_rows]
    comb = _sinkhorn4(
        comb_sum * T.rsqrt(comb_squares / k_total + rms_eps) * hc_scale[2] + hc_base[2 * n + lane],
        sinkhorn_repeat,
        hc_sinkhorn_eps,
    )
    if tx < n * n:
        comb_mix[t, lane] = T.cast(comb, mix_dtype)


@T.macro
def _weighted_streams(
    x,
    partial,
    sqr,
    part_s,
    hc_scale,
    hc_base,
    dst,
    dst_t,
    t,
    tx,
    n,
    streams,
    c,
    block,
    mix_rows,
    splits,
    parts,
    rms_eps,
    hc_pre_eps,
    summed,
    weighed,
    threads,
):
    # The stream warps of a mix block: the token's pre-weighted stream sum, rounded to
    # bfloat16 into row dst_t of dst. The first stage's loads issue before the warps sum their
    # shares of the splits.
    pre = T.alloc_shared((n,), "float32")
    for b in T.Pipelined(c // block, num_stages=3):
        x_s = T.alloc_shared((streams, block), "bfloat16")
        x_frag = T.alloc_fragment((streams, block), "float32")
        T.copy(x[t, 0, b * block], x_s)
        if b == 0:
            _share_splits(partial, sqr, part_s, t, tx, mix_rows, splits, parts)
            T.sync_threads(barrier_id=summed, arrive_count=threads)
            if tx < WARP_LANES + n:
                stream = tx - WARP_LANES
                whole = T.alloc_var("float32")
                squares = T.alloc_var("float32")
                whole = 0.0
                squares = 0.0
                for p in T.unroll(parts):
                    whole += part_s[p, stream]
                    squares += part_s[p, mix_rows]
                pre[stream] = (
                    T.sigmoid(
                        whole * T.rsqrt(squares / (n * c) + rms_eps) * hc_scale[0] + hc_base[stream]
                    )
                    + hc_pre_eps
                )
            T.sync_threads(barrier_id=weighed, arrive_count=threads - WARP_LANES)
        T.copy(x_s, x_frag)
        part = T.alloc_fragment((block,), "float32")
        T.clear(part)
        for i in T.serial(n):
            for k in T.Parallel(block):
                part[k] += pre[i] * x_frag[0 if streams == 1 else i, k]
        T.copy(part, dst[dst_t, b * block])


@target_cache(maxsize=32)
def _pre_mix_kernel(
    n: int,
    c: int,
    streams: int,
    splits: int,
    rms_eps: float,
    hc_pre_eps: float,
    hc_sinkhorn_eps: float,
    hc_post_mult_value: float,
    sinkhorn_repeat: int,
):
    """One block a token. Every thread sums a share of the splits; then the first warp
    computes the post and comb mixes and runs Sinkhorn while the other two write the stream
    sum, staged through shared memory up to 512 channels at a time. The launch may start
    before the projection ends: once every projection block has started when the projection
    triggers it, else as the projection drains. Only the shares wait for the projection, and
    the two stream warps issue their first loads before summing theirs."""
    mix_rows = n * n + 2 * n
    # A mix warp and two stream warps; a thread sums each (part, mix) pair of the splits.
    threads = 3 * WARP_LANES
    parts = min(threads // mix_rows, splits)
    block = math.gcd(512, c)
    tokens = T.dynamic("tokens", "int64")

    @tilelang.jit(
        out_idx=[5, 6, 7],
        pass_configs={
            tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True,
            tilelang.PassConfigKey.TL_DISABLE_TMA_LOWER: True,
        },
        compile_flags=[*CUDA_COMPILE_FLAGS, *csrc_include("approx_math.h")],
    )
    def _func():
        @T.prim_func
        def main(
            x: T.Tensor((tokens, streams, c), "bfloat16"),
            partial: T.Tensor((splits, tokens, mix_rows), "float32"),
            sqr: T.Tensor((splits, tokens), "float32"),
            hc_scale: T.Tensor((3,), "float32"),
            hc_base: T.Tensor((mix_rows,), "float32"),
            post_mix: T.Tensor((tokens, n), "float32"),
            comb_mix: T.Tensor((tokens, n * n), "float32"),
            layer_input: T.Tensor((tokens, c), "bfloat16"),
        ):
            with T.Kernel(tokens, threads=threads) as t:
                tx = T.get_thread_binding()
                part_s = T.alloc_shared((parts, mix_rows + 1), "float32")
                # Every share is in ``part_s`` once all three warps arrive; the two stream warps
                # then wait for the pre weights.
                summed = 1
                weighed = 2
                if tx < WARP_LANES:
                    _token_mixes(
                        partial,
                        sqr,
                        part_s,
                        hc_scale,
                        hc_base,
                        post_mix,
                        comb_mix,
                        t,
                        tx,
                        n,
                        mix_rows,
                        splits,
                        parts,
                        n * c,
                        rms_eps,
                        hc_sinkhorn_eps,
                        hc_post_mult_value,
                        sinkhorn_repeat,
                        "float32",
                        summed,
                        threads,
                    )
                else:
                    _weighted_streams(
                        x,
                        partial,
                        sqr,
                        part_s,
                        hc_scale,
                        hc_base,
                        layer_input,
                        t,
                        t,
                        tx,
                        n,
                        streams,
                        c,
                        block,
                        mix_rows,
                        splits,
                        parts,
                        rms_eps,
                        hc_pre_eps,
                        summed,
                        weighed,
                        threads,
                    )

        return main

    return _func()


@target_cache(maxsize=32)
def _post_pre_mix_kernel(
    n: int,
    c: int,
    splits: int,
    mix_dtype: str,
    rms_eps: float,
    hc_pre_eps: float,
    hc_sinkhorn_eps: float,
    hc_post_mult_value: float,
    sinkhorn_repeat: int,
    norm_eps: float,
):
    """``_pre_mix_kernel`` on the new streams of a seam, writing the mixes in ``mix_dtype``
    and the stream sum RMS-normalized: the two stream warps stage the token's rounded sum in
    shared memory, sum its squares, a thread every 64th vector's in order, then the
    two warp sums in warp order, and scale it by the root and the weight, 16 bytes a load
    and a store."""
    mix_rows = n * n + 2 * n
    threads = 3 * WARP_LANES
    parts = min(threads // mix_rows, splits)
    writers = threads - WARP_LANES
    block = math.gcd(512, c)
    vec = 8
    vecs = c // (writers * vec)
    if vecs * writers * vec != c:
        raise ValueError(f"c = {c} must be whole {vec}-element vectors of {writers} threads")
    tokens = T.dynamic("tokens", "int64")

    @tilelang.jit(
        out_idx=[6, 7, 8],
        pass_configs={
            tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True,
            tilelang.PassConfigKey.TL_DISABLE_TMA_LOWER: True,
        },
        compile_flags=[*CUDA_COMPILE_FLAGS, *csrc_include("approx_math.h")],
    )
    def _func():
        @T.prim_func
        def main(
            x: T.Tensor((tokens, n, c), "bfloat16"),
            partial: T.Tensor((splits, tokens, mix_rows), "float32"),
            sqr: T.Tensor((splits, tokens), "float32"),
            hc_scale: T.Tensor((3,), "float32"),
            hc_base: T.Tensor((mix_rows,), "float32"),
            norm_weight: T.Tensor((c,), "bfloat16"),
            post_mix: T.Tensor((tokens, n), mix_dtype),
            comb_mix: T.Tensor((tokens, n * n), mix_dtype),
            layer_input: T.Tensor((tokens, c), "bfloat16"),
        ):
            with T.Kernel(tokens, threads=threads) as t:
                tx = T.get_thread_binding()
                part_s = T.alloc_shared((parts, mix_rows + 1), "float32")
                summed = 1
                weighed = 2
                normed = 3
                if tx < WARP_LANES:
                    _token_mixes(
                        partial,
                        sqr,
                        part_s,
                        hc_scale,
                        hc_base,
                        post_mix,
                        comb_mix,
                        t,
                        tx,
                        n,
                        mix_rows,
                        splits,
                        parts,
                        n * c,
                        rms_eps,
                        hc_sinkhorn_eps,
                        hc_post_mult_value,
                        sinkhorn_repeat,
                        mix_dtype,
                        summed,
                        threads,
                    )
                else:
                    row = T.alloc_shared((1, c), "bfloat16")
                    warp_sum = T.alloc_shared((writers // WARP_LANES,), "float32")
                    _weighted_streams(
                        x,
                        partial,
                        sqr,
                        part_s,
                        hc_scale,
                        hc_base,
                        row,
                        0,
                        t,
                        tx,
                        n,
                        n,
                        c,
                        block,
                        mix_rows,
                        splits,
                        parts,
                        rms_eps,
                        hc_pre_eps,
                        summed,
                        weighed,
                        threads,
                    )
                    T.sync_threads(barrier_id=normed, arrive_count=writers)
                    # Thread ``writer`` holds vectors k * writers + writer of the staged row.
                    writer = tx - WARP_LANES
                    held = T.alloc_local((vecs, vec), "bfloat16")
                    weight = T.alloc_local((vecs, vec), "bfloat16")
                    squares = T.alloc_local((1,), "float32")
                    for k in T.unroll(vecs):
                        for e in T.vectorized(vec):
                            held[k, e] = row[0, (k * writers + writer) * vec + e]
                        for e in T.vectorized(vec):
                            weight[k, e] = norm_weight[(k * writers + writer) * vec + e]
                    squares[0] = 0.0
                    for k in T.unroll(vecs):
                        for e in T.unroll(vec):
                            squares[0] += T.cast(held[k, e], "float32") * T.cast(
                                held[k, e], "float32"
                            )
                    warp_reduce(squares, operator.add)
                    if writer % WARP_LANES == 0:
                        warp_sum[writer // WARP_LANES] = squares[0]
                    T.sync_threads(barrier_id=normed, arrive_count=writers)
                    squares[0] = warp_sum[0]
                    for v in T.unroll(1, writers // WARP_LANES):
                        squares[0] += warp_sum[v]
                    squares[0] = T.rsqrt(squares[0] / float(c) + norm_eps)
                    for k in T.unroll(vecs):
                        for e in T.unroll(vec):
                            held[k, e] = T.cast(
                                T.cast(held[k, e], "float32")
                                * squares[0]
                                * T.cast(weight[k, e], "float32"),
                                "bfloat16",
                            )
                        for e in T.vectorized(vec):
                            layer_input[t, (k * writers + writer) * vec + e] = held[k, e]

        return main

    return _func()


@T.macro
def _project_span(
    x_lane,
    fn_lane,
    x_value,
    acc,
    squares,
    partial,
    b,
    warp,
    lane,
    tokens,
    rows,
    lane_channels,
    mix_rows,
):
    # The warp's rows of fn times the lane's channels of each token, and the token's squares,
    # summed over the warp and written to block b's partial slots. A slot holds float32 bits;
    # the stores are relaxed, as the last block polls each slot.
    for t in T.unroll(tokens):
        squares[t] = 0.0
        for r in T.unroll(rows):
            acc[t * rows + r] = 0.0
        for i in T.unroll(lane_channels):
            x_value[0] = T.cast(x_lane[t, i], "float32")
            squares[t] += x_value[0] * x_value[0]
            for r in T.unroll(rows):
                acc[t * rows + r] += x_value[0] * fn_lane[r, i]
    warp_reduce(acc, operator.add, count=tokens * rows)
    warp_reduce(squares, operator.add, count=tokens)
    if lane == 0:
        for t in T.unroll(tokens):
            for r in T.unroll(rows):
                T.atomic_store(
                    partial[b, t, warp * rows + r],
                    T.reinterpret(acc[t * rows + r], "int32"),
                    memory_order="relaxed",
                )
            if warp == 0:
                T.atomic_store(
                    partial[b, t, mix_rows],
                    T.reinterpret(squares[t], "int32"),
                    memory_order="relaxed",
                )


@T.macro
def _take_partials(partial, part_s, bits, tx, parts, sums, share, width):
    # Thread tx sums one of the `parts` shares of one sum in block order, polling each slot
    # until it is written and emptying it after.
    if tx < parts * sums:
        first = tx // sums * share
        token = tx % sums // width
        pending = T.alloc_var("int32")
        pending = 1
        while pending:
            pending = 0
            for i in T.unroll(share):
                bits[i] = T.atomic_load(
                    partial[first + i, token, tx % width], memory_order="relaxed"
                )
                pending = pending | T.Cast("int32", bits[i] == _EMPTY_SLOT)
        taken = T.alloc_var("float32")
        taken = 0.0
        for i in T.unroll(share):
            taken += T.reinterpret(bits[i], "float32")
            T.atomic_store(
                partial[first + i, token, tx % width],
                _EMPTY_SLOT,
                memory_order="relaxed",
            )
        part_s[tx // sums, tx % sums] = taken


@T.macro
def _post_comb_mixes(
    part_s,
    consts,
    post_mix,
    comb_mix,
    warp,
    lane,
    n,
    mix_rows,
    width,
    parts,
    k_total,
    rms_eps,
    hc_post_mult_value,
    hc_sinkhorn_eps,
    sinkhorn_repeat,
    mix_dtype,
):
    # Warp ``warp``, one a token, writes the token's post mixes and runs Sinkhorn on its comb
    # logits, a lane an entry; consts holds the post and comb scales and the lane's biases.
    comb_index = lane % (n * n)
    total = T.alloc_var("float32")
    squares = T.alloc_var("float32")
    total = 0.0
    squares = 0.0
    for p in T.unroll(parts):
        total += part_s[p, warp * width + 2 * n + comb_index]
        squares += part_s[p, warp * width + mix_rows]
    norm = T.rsqrt(squares / k_total + rms_eps)
    if lane < n:
        post = T.alloc_var("float32")
        post = 0.0
        for p in T.unroll(parts):
            post += part_s[p, warp * width + n + lane]
        post_mix[warp, lane] = T.cast(
            T.sigmoid(post * norm * consts[0] + consts[2]) * hc_post_mult_value, mix_dtype
        )
    comb = _sinkhorn4(total * norm * consts[1] + consts[3], sinkhorn_repeat, hc_sinkhorn_eps)
    if lane < n * n:
        comb_mix[warp, comb_index] = T.cast(comb, mix_dtype)


def _decode_shape(n: int, c: int, tokens: int) -> tuple[int, int, int, int, int, int]:
    """``(blocks, rows, lane_channels, width, parts, share)`` of a one-launch program of
    *tokens* tokens: its blocks, the rows of ``fn`` a warp multiplies, the channels a lane
    takes, the slots a token's sums take, the shares the last block sums each in and the
    blocks a share takes."""
    mix_rows = n * n + 2 * n
    k_total = n * c
    blocks = k_total // _DECODE_SPAN
    threads = _DECODE_WARPS * WARP_LANES
    width = mix_rows + 1
    sums = tokens * width
    parts = 1
    while 2 * parts * sums <= threads and blocks % (2 * parts) == 0:
        parts *= 2
    if k_total % _DECODE_SPAN or mix_rows % _DECODE_WARPS:
        raise ValueError(
            f"n * c = {k_total} must split into {_DECODE_SPAN}-channel blocks and the "
            f"{mix_rows} rows over {_DECODE_WARPS} warps"
        )
    if sums > threads:
        raise ValueError(f"tokens = {tokens} needs a thread for each of its {sums} sums")
    return (
        blocks,
        mix_rows // _DECODE_WARPS,
        _DECODE_SPAN // WARP_LANES,
        width,
        parts,
        blocks // parts,
    )


@target_cache(maxsize=32)
def _pre_decode_kernel(
    n: int,
    c: int,
    streams: int,
    tokens: int,
    rms_eps: float,
    hc_pre_eps: float,
    hc_sinkhorn_eps: float,
    hc_post_mult_value: float,
    sinkhorn_repeat: int,
):
    """The pre step of a few tokens in one launch.

    Each block multiplies ``_DECODE_SPAN`` channels of the tokens by ``fn``, a span the host
    sizes ``partial`` by too, and sums their squares on CUDA cores, a warp an eighth of
    ``fn``'s rows, and writes its sums to ``partial``. The last block to count itself in
    ``counter`` sums the partials in block order, each thread one of ``parts`` equal shares of
    a sum, polling each slot until it is written and emptying it after. Its first warp a token
    computes the post and comb mixes and runs Sinkhorn; its upper half loads the streams as it
    arrives and writes the weighted sum, 16 bytes a store. ``partial`` holds float32 bits and
    must hold ``_EMPTY_SLOT`` and ``counter`` zero, as each launch leaves them.
    """
    mix_rows = n * n + 2 * n
    k_total = n * c
    blocks, rows, lane_channels, width, parts, share = _decode_shape(n, c, tokens)
    threads = _DECODE_WARPS * WARP_LANES
    sums = tokens * width
    vec = 8
    writers = _DECODE_WRITERS
    chunks = c // vec
    vecs = -(-chunks // writers)
    tail = chunks % writers != 0
    if c % vec:
        raise ValueError(f"c = {c} must split into {vec}-element vectors")
    if tokens * WARP_LANES > writers:
        raise ValueError(f"tokens = {tokens} needs a warp a token below the {writers} writers")

    @tilelang.jit(
        out_idx=[6, 7, 8],
        compile_flags=[*CUDA_COMPILE_FLAGS, *csrc_include("approx_math.h")],
    )
    def _func():
        @T.prim_func
        def main(
            x: T.Tensor((tokens, streams * c), "bfloat16"),
            fn: T.Tensor((mix_rows, k_total), "float32"),
            hc_scale: T.Tensor((3,), "float32"),
            hc_base: T.Tensor((mix_rows,), "float32"),
            partial: T.Tensor((blocks, tokens, width), "int32"),
            counter: T.Tensor((1,), "int32"),
            post_mix: T.Tensor((tokens, n), "float32"),
            comb_mix: T.Tensor((tokens, n * n), "float32"),
            layer_input: T.Tensor((tokens, c), "bfloat16"),
        ):
            with T.Kernel(blocks, threads=threads) as b:
                tx = T.get_thread_binding()
                warp = tx // WARP_LANES
                lane = tx % WARP_LANES
                fn_lane = T.alloc_local((rows, lane_channels), "float32")
                x_lane = T.alloc_local((tokens, lane_channels), "bfloat16")
                x_value = T.alloc_local((1,), "float32")
                acc = T.alloc_local((tokens * rows,), "float32")
                token_squares = T.alloc_local((tokens,), "float32")
                consts = T.alloc_local((n + 1,), "float32")
                mixes = T.alloc_local((n + 1,), "float32")
                streams_in = T.alloc_local((tokens, vecs, streams, vec), "bfloat16")
                out = T.alloc_local((vec,), "float32")
                part_s = T.alloc_shared((parts, sums), "float32")
                arrived = T.alloc_var("int32")
                bits = T.alloc_local((share,), "int32")
                ch = b * _DECODE_SPAN + lane_channels * lane
                for r in T.unroll(rows):
                    for i in T.vectorized(lane_channels):
                        fn_lane[r, i] = fn[warp * rows + r, ch + i]
                # A token warp's post and comb scales and its lane's biases; the other warps'
                # pre biases, then the pre scale.
                if warp < tokens:
                    consts[0] = hc_scale[1]
                    consts[1] = hc_scale[2]
                    consts[2] = hc_base[n + lane % n]
                    consts[3] = hc_base[2 * n + lane % (n * n)]
                else:
                    consts[n] = hc_scale[0]
                    for i in T.unroll(n):
                        consts[i] = hc_base[i]
                for t in T.unroll(tokens):
                    for i in T.vectorized(lane_channels):
                        x_lane[t, i] = x[t, ch % c + i] if streams == 1 else x[t, ch + i]
                _project_span(
                    x_lane,
                    fn_lane,
                    x_value,
                    acc,
                    token_squares,
                    partial,
                    b,
                    warp,
                    lane,
                    tokens,
                    rows,
                    lane_channels,
                    mix_rows,
                )
                # The add is relaxed: a slot written before it may not show yet, so the last
                # block polls each slot.
                arrived = 0
                if tx == 0:
                    last = T.alloc_var("int32")
                    last = T.Cast(
                        "int32", T.atomic_add(counter[0], 1, return_prev=True) == blocks - 1
                    )
                    if last:
                        counter[0] = 0
                    arrived = last
                if T.syncthreads_or(arrived):
                    if tx >= writers:
                        for t in T.unroll(tokens):
                            for v in T.unroll(vecs):
                                channel = (tx - writers + v * writers) * vec
                                if not tail or channel < c:
                                    for s in T.unroll(streams):
                                        for e in T.vectorized(vec):
                                            streams_in[t, v, s, e] = x[t, s * c + channel + e]
                    _take_partials(partial, part_s, bits, tx, parts, sums, share, width)
                    T.sync_threads()
                    if warp < tokens:
                        _post_comb_mixes(
                            part_s,
                            consts,
                            post_mix,
                            comb_mix,
                            warp,
                            lane,
                            n,
                            mix_rows,
                            width,
                            parts,
                            k_total,
                            rms_eps,
                            hc_post_mult_value,
                            hc_sinkhorn_eps,
                            sinkhorn_repeat,
                            "float32",
                        )
                    elif tx >= writers:
                        for t in T.unroll(tokens):
                            # Token t's pre weights into mixes[:n]; consts holds the pre
                            # biases, then the pre scale.
                            for i in T.unroll(n + 1):
                                mixes[i] = 0.0
                            for p in T.unroll(parts):
                                for i in T.unroll(n):
                                    mixes[i] += part_s[p, t * width + i]
                                mixes[n] += part_s[p, t * width + mix_rows]
                            for i in T.unroll(n):
                                mixes[i] = (
                                    T.sigmoid(
                                        mixes[i] * T.rsqrt(mixes[n] / k_total + rms_eps) * consts[n]
                                        + consts[i]
                                    )
                                    + hc_pre_eps
                                )
                            for v in T.unroll(vecs):
                                channel = (tx - writers + v * writers) * vec
                                if not tail or channel < c:
                                    for e in T.unroll(vec):
                                        out[e] = 0.0
                                        for i in T.unroll(n):
                                            out[e] += mixes[i] * T.cast(
                                                streams_in[t, v, 0 if streams == 1 else i, e],
                                                "float32",
                                            )
                                    for e in T.vectorized(vec):
                                        layer_input[t, channel + e] = out[e]

        return main

    return _func()


@target_cache(maxsize=32)
def _post_pre_decode_kernel(
    n: int,
    c: int,
    tokens: int,
    mix_dtype: str,
    rms_eps: float,
    hc_pre_eps: float,
    hc_sinkhorn_eps: float,
    hc_post_mult_value: float,
    sinkhorn_repeat: int,
    norm_eps: float,
    pdl: bool = False,
):
    """A seam of a few tokens in one launch: the post mix, the pre step on the new streams and
    the next block's input RMSNorm.

    Block ``b`` owns ``_DECODE_SPAN`` channels of one new stream. Each warp mixes the lane's
    channels of the block output and the old streams into that stream as
    ``HyperConnectionPostFwdOp`` does, rounds them to bfloat16, multiplies them by its rows of
    ``fn`` as ``_pre_decode_kernel`` does, and the first warp stores them to ``residual_out``
    before the block counts itself in with a release. The last block to count itself in reads
    the new streams back after its acquire and sums the partials as ``_pre_decode_kernel``
    does. Its first warp a token writes the post and comb mixes; its upper half stands for the
    threads of ``RMSNormFwdOp``'s held-row program on a row of ``c``, each thread holding the
    vectors of one or more of them, and writes the weighted stream sum normalized in that
    program's order. ``partial`` holds float32 bits and must hold ``_EMPTY_SLOT`` and
    ``counter`` zero, as each launch leaves them. Under *pdl* every thread loads its rows of
    ``fn``, a weight, lets the next kernel launch, and waits for the previous one before it
    reads anything else.
    """
    mix_rows = n * n + 2 * n
    k_total = n * c
    blocks, rows, lane_channels, width, parts, share = _decode_shape(n, c, tokens)
    threads = _DECODE_WARPS * WARP_LANES
    sums = tokens * width
    vec = 8
    writers = _DECODE_WRITERS
    # RMSNormFwdOp runs a few rows on its held-row program: thread u of norm_threads holds
    # vectors k * norm_threads + u, two of them.
    norm_threads = paired_width(c, 2)
    if norm_threads is None or norm_threads % writers:
        raise ValueError(f"c = {c} is not two vectors a thread of a multiple of {writers} threads")
    stand_ins = norm_threads // writers
    steps = c // (norm_threads * vec)
    held_n = steps * vec
    if tokens * WARP_LANES > writers:
        raise ValueError(f"tokens = {tokens} needs a warp a token below the {writers} writers")

    @tilelang.jit(
        out_idx=[10, 11, 12, 13],
        compile_flags=[*CUDA_COMPILE_FLAGS, *csrc_include("approx_math.h")],
    )
    def _func():
        @T.prim_func
        def main(
            x: T.Tensor((tokens, c), "bfloat16"),
            residual: T.Tensor((tokens, n * c), "bfloat16"),
            post_layer_mix: T.Tensor((tokens, n), mix_dtype),
            comb_res_mix: T.Tensor((tokens, n * n), mix_dtype),
            fn: T.Tensor((mix_rows, k_total), "float32"),
            hc_scale: T.Tensor((3,), "float32"),
            hc_base: T.Tensor((mix_rows,), "float32"),
            norm_weight: T.Tensor((c,), "bfloat16"),
            partial: T.Tensor((blocks, tokens, width), "int32"),
            counter: T.Tensor((1,), "int32"),
            residual_out: T.Tensor((tokens, n * c), "bfloat16"),
            post_mix: T.Tensor((tokens, n), mix_dtype),
            comb_mix: T.Tensor((tokens, n * n), mix_dtype),
            layer_input: T.Tensor((tokens, c), "bfloat16"),
        ):
            with T.Kernel(blocks, threads=threads) as b:
                tx = T.get_thread_binding()
                warp = tx // WARP_LANES
                lane = tx % WARP_LANES
                fn_lane = T.alloc_local((rows, lane_channels), "float32")
                block_out = T.alloc_local((tokens, lane_channels), "bfloat16")
                old_streams = T.alloc_local((tokens, n, lane_channels), "bfloat16")
                mix_in = T.alloc_local((tokens, n + 1), "float32")
                x_lane = T.alloc_local((tokens, lane_channels), "bfloat16")
                x_value = T.alloc_local((1,), "float32")
                acc = T.alloc_local((tokens * rows,), "float32")
                token_squares = T.alloc_local((tokens,), "float32")
                consts = T.alloc_local((n + 1,), "float32")
                mixes = T.alloc_local((n + 1,), "float32")
                streams_in = T.alloc_local((tokens, n, stand_ins * held_n), "bfloat16")
                held = T.alloc_local((tokens * stand_ins * held_n,), "bfloat16")
                scale = T.alloc_local((stand_ins * held_n,), "bfloat16")
                out = T.alloc_local((stand_ins * held_n,), "bfloat16")
                squares = T.alloc_local((tokens * stand_ins,), "float32")
                rrms = T.alloc_local((1,), "float32")
                warp_sum = T.alloc_shared((tokens, norm_threads // WARP_LANES), "float32")
                part_s = T.alloc_shared((parts, sums), "float32")
                arrived = T.alloc_var("int32")
                bits = T.alloc_local((share,), "int32")
                ch = b * _DECODE_SPAN + lane_channels * lane
                # The block's new stream and the channels of it the lane takes.
                j_out = b * _DECODE_SPAN // c
                k0 = ch % c
                for r in T.unroll(rows):
                    for i in T.vectorized(lane_channels):
                        fn_lane[r, i] = fn[warp * rows + r, ch + i]
                if pdl:
                    T.pdl_trigger()
                    T.pdl_sync()
                for t in T.unroll(tokens):
                    mix_in[t, 0] = T.cast(post_layer_mix[t, j_out], "float32")
                    for i in T.unroll(n):
                        mix_in[t, 1 + i] = T.cast(comb_res_mix[t, i * n + j_out], "float32")
                    for i in T.vectorized(lane_channels):
                        block_out[t, i] = x[t, k0 + i]
                    for s in T.unroll(n):
                        for i in T.vectorized(lane_channels):
                            old_streams[t, s, i] = residual[t, s * c + k0 + i]
                # A token warp's post and comb scales and its lane's biases; the other warps'
                # pre biases, then the pre scale.
                if warp < tokens:
                    consts[0] = hc_scale[1]
                    consts[1] = hc_scale[2]
                    consts[2] = hc_base[n + lane % n]
                    consts[3] = hc_base[2 * n + lane % (n * n)]
                else:
                    consts[n] = hc_scale[0]
                    for i in T.unroll(n):
                        consts[i] = hc_base[i]
                # HyperConnectionPostFwdOp's chain: post times x, then each stream's product
                # added in stream order, rounded once.
                for t in T.unroll(tokens):
                    for i in T.unroll(lane_channels):
                        mixed = T.alloc_var("float32")
                        mixed = mix_in[t, 0] * T.cast(block_out[t, i], "float32")
                        for s in T.unroll(n):
                            mixed = mixed + mix_in[t, 1 + s] * T.cast(
                                old_streams[t, s, i], "float32"
                            )
                        x_lane[t, i] = T.cast(mixed, "bfloat16")
                if warp == 0:
                    for t in T.unroll(tokens):
                        for i in T.vectorized(lane_channels):
                            residual_out[t, ch + i] = x_lane[t, i]
                    # The lanes' stores precede lane 0's release below.
                    T.sync_warp()
                _project_span(
                    x_lane,
                    fn_lane,
                    x_value,
                    acc,
                    token_squares,
                    partial,
                    b,
                    warp,
                    lane,
                    tokens,
                    rows,
                    lane_channels,
                    mix_rows,
                )
                # The release publishes the block's new streams to the last block, whose
                # acquire the barrier below extends to its threads. The partial slots it
                # polls are relaxed atomics that need no ordering.
                arrived = 0
                if tx == 0:
                    last = T.alloc_var("int32")
                    last = T.Cast(
                        "int32",
                        T.atomic_add(counter[0], 1, memory_order="acq_rel", return_prev=True)
                        == blocks - 1,
                    )
                    if last:
                        counter[0] = 0
                    arrived = last
                if T.syncthreads_or(arrived):
                    if tx >= writers:
                        writer = tx - writers
                        for t in T.unroll(tokens):
                            for h in T.unroll(stand_ins):
                                for k in T.unroll(steps):
                                    for s in T.unroll(n):
                                        for e in T.vectorized(vec):
                                            streams_in[t, s, h * held_n + k * vec + e] = (
                                                residual_out[
                                                    t,
                                                    s * c
                                                    + (k * norm_threads + writer + h * writers)
                                                    * vec
                                                    + e,
                                                ]
                                            )
                        for h in T.unroll(stand_ins):
                            for k in T.unroll(steps):
                                for e in T.vectorized(vec):
                                    scale[h * held_n + k * vec + e] = norm_weight[
                                        (k * norm_threads + writer + h * writers) * vec + e
                                    ]
                    _take_partials(partial, part_s, bits, tx, parts, sums, share, width)
                    T.sync_threads()
                    if warp < tokens:
                        _post_comb_mixes(
                            part_s,
                            consts,
                            post_mix,
                            comb_mix,
                            warp,
                            lane,
                            n,
                            mix_rows,
                            width,
                            parts,
                            k_total,
                            rms_eps,
                            hc_post_mult_value,
                            hc_sinkhorn_eps,
                            sinkhorn_repeat,
                            mix_dtype,
                        )
                    elif tx >= writers:
                        writer = tx - writers
                        for t in T.unroll(tokens):
                            # Token t's pre weights into mixes[:n]; consts holds the pre
                            # biases, then the pre scale.
                            for i in T.unroll(n + 1):
                                mixes[i] = 0.0
                            for p in T.unroll(parts):
                                for i in T.unroll(n):
                                    mixes[i] += part_s[p, t * width + i]
                                mixes[n] += part_s[p, t * width + mix_rows]
                            for i in T.unroll(n):
                                mixes[i] = (
                                    T.sigmoid(
                                        mixes[i] * T.rsqrt(mixes[n] / k_total + rms_eps) * consts[n]
                                        + consts[i]
                                    )
                                    + hc_pre_eps
                                )
                            for h in T.unroll(stand_ins):
                                base = (t * stand_ins + h) * held_n
                                for e in T.unroll(held_n):
                                    weighted = T.alloc_var("float32")
                                    weighted = 0.0
                                    for i in T.unroll(n):
                                        weighted += mixes[i] * T.cast(
                                            streams_in[t, i, h * held_n + e], "float32"
                                        )
                                    held[base + e] = T.cast(weighted, "bfloat16")
                                # RMSNormFwdOp's per-thread sum: element pairs in order.
                                squares[t * stand_ins + h] = T.cast(0.0, "float32")
                                for p in T.unroll(held_n // 2):
                                    squares[t * stand_ins + h] += widened_square(
                                        held, base // 2 + p, 0, "bfloat16"
                                    )
                                    squares[t * stand_ins + h] += widened_square(
                                        held, base // 2 + p, 1, "bfloat16"
                                    )
                        # Thread writer + h * writers of the held row is in warp
                        # writer // 32 + 4 * h.
                        warp_reduce(
                            squares, operator.add, count=tokens * stand_ins, high_first=True
                        )
                        if lane == 0:
                            for t in T.unroll(tokens):
                                for h in T.unroll(stand_ins):
                                    warp_sum[
                                        t, writer // WARP_LANES + h * (writers // WARP_LANES)
                                    ] = squares[t * stand_ins + h]
                        T.sync_threads(barrier_id=1, arrive_count=writers)
                        for t in T.unroll(tokens):
                            rrms[0] = warp_sum[t, 0]
                            for v in T.unroll(1, norm_threads // WARP_LANES):
                                rrms[0] += warp_sum[t, v]
                            rrms[0] = T.rsqrt(rrms[0] / float(c) + norm_eps)
                            for h in T.unroll(stand_ins):
                                base = (t * stand_ins + h) * held_n
                                for p in T.unroll(held_n // 2):
                                    pair = h * held_n // 2 + p
                                    out[2 * pair] = scaled_element(
                                        held,
                                        base // 2 + p,
                                        0,
                                        rrms[0],
                                        scale,
                                        pair,
                                        "bfloat16",
                                        True,
                                    )
                                    out[2 * pair + 1] = scaled_element(
                                        held,
                                        base // 2 + p,
                                        1,
                                        rrms[0],
                                        scale,
                                        pair,
                                        "bfloat16",
                                        True,
                                    )
                                for k in T.unroll(steps):
                                    for e in T.vectorized(vec):
                                        layer_input[
                                            t, (k * norm_threads + writer + h * writers) * vec + e
                                        ] = out[h * held_n + k * vec + e]

        return main

    return _func()


def _mix_refusal(call, min_stages: int) -> str | None:
    """Why the projection and mix programs cannot serve ``call``, which states ``n``,
    ``sinkhorn_repeat`` and ``smem_budget``, or ``None``."""
    if call.n != 4:
        return f"serves four streams, got {call.n}"
    if call.sinkhorn_repeat < 1:
        return f"requires at least one Sinkhorn iteration, got {call.sinkhorn_repeat}"
    # A 128-token tile takes more than a 64-token one.
    need = _projection_smem(2 * WGMMA_ROWS, min_stages, call.n * call.n + 2 * call.n)
    if need > call.smem_budget:
        return (
            f"needs {need} bytes of shared memory for {min_stages} projection slots, "
            f"past the {call.smem_budget} a block may take"
        )
    return None


def projection_launch(
    n: int, c: int, tokens: int, sm_count: int, smem_budget: int
) -> tuple[int, int, int, bool]:
    """The ``block_m``, ``num_stages``, ``splits`` and ``trigger`` a projection of *tokens*
    tokens launches with on a device of *sm_count* SMs and *smem_budget* bytes a block;
    *tokens* is positive. A call within one WGMMA's rows triggers: it is short enough that the
    mix launch's start shows."""
    # A call within one WGMMA's rows would leave a second warpgroup idle.
    small = tokens <= WGMMA_ROWS
    block_m, num_stages = (WGMMA_ROWS, 4) if small else (2 * WGMMA_ROWS, 6)
    # A device whose blocks take less shared memory runs fewer slots; the kernel's refusal saw
    # that the fewest fit.
    mix_rows = n * n + 2 * n
    while _projection_smem(block_m, num_stages, mix_rows) > smem_budget:
        num_stages -= 1
    # The splits fill the SMs the token tiles leave. The projection lasts as long as its
    # longest split, and of the counts with that longest split the fewest leave the mix launch
    # the fewest partial sums.
    steps = n * c // _STEP
    fill = max(1, min(steps, sm_count // -(-tokens // block_m)))
    return block_m, num_stages, -(-steps // -(-steps // fill)), small


class HyperConnectionPreKernel(Kernel, HyperConnectionPreFwdInterface):
    """The manifold hyper-connection pre step on SM90 tensor cores, for four streams.

    The projection's products are exact and each 64-channel step's add into float32, so the
    mixes are as accurate as a float32 matrix product; a call of at most ``_DECODE_TOKENS``
    tokens multiplies in float32 on CUDA cores. Past that the token count is a runtime extent:
    a launch picks the tile and the reduction splits from it, so a new token count builds
    programs only where it picks a new pair. Launches of one kernel run in stream order: the
    short calls share its partials and counter.

    Args:
        call: The pre step. Its ``sm_count`` sizes the reduction splits and its
            ``smem_budget`` bounds the projection's ring.
    """

    supported_archs: list[int] = [90]
    # The fewest slots of the projection's ring: two let one step's loads land while the step
    # before is consumed. ``refusal`` refuses a device that cannot hold them; ``_launch``
    # lowers the ring to what the device holds.
    _MIN_STAGES = 2
    # The one-launch program keeps every token's streams in registers and runs one warp per
    # token, so it serves decode's one or two tokens.
    _DECODE_TOKENS = 2

    @classmethod
    def refusal(cls, call: HyperConnectionPreCall) -> str | None:
        if not call.c or call.c % 128:
            return f"requires the stream width to be a positive multiple of 128, got {call.c}"
        return _mix_refusal(call, cls._MIN_STAGES) or super().refusal(call)

    def __init__(self, call: HyperConnectionPreCall):
        super().__init__(device_index=call.device_index)
        self.n = call.n
        self.c = call.c
        self.broadcast = call.broadcast
        self.rms_eps = call.rms_eps
        self.hc_pre_eps = call.hc_pre_eps
        self.hc_sinkhorn_eps = call.hc_sinkhorn_eps
        self.hc_post_mult_value = call.hc_post_mult_value
        self.sinkhorn_repeat = call.sinkhorn_repeat
        self.sm_count = call.sm_count
        self.smem_budget = call.smem_budget

    def _launch(self, tokens: int) -> tuple[int, int, int, bool]:
        """``projection_launch`` of a call of *tokens* tokens on this kernel's device."""
        return projection_launch(self.n, self.c, tokens, self.sm_count, self.smem_budget)

    def forward(
        self,
        residual: torch.Tensor,
        fn: torch.Tensor,
        hc_scale: torch.Tensor,
        hc_base: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        self._require_devices(residual=residual, fn=fn, hc_scale=hc_scale, hc_base=hc_base)
        lead = residual.shape[:-2]
        tokens = math.prod(lead)
        stored = residual[..., :1, :] if self.broadcast else residual
        x = stored.reshape(tokens, stored.shape[-2], self.c).contiguous()
        if tokens <= self._DECODE_TOKENS:
            post_mix, comb_mix, layer_input = self._decode(tokens, x, fn, hc_scale, hc_base)
        else:
            gemm, mix = self.program(self._compile, *self._launch(tokens))
            partial, sqr = gemm(x.view(tokens, -1), fn)
            post_mix, comb_mix, layer_input = mix(x, partial, sqr, hc_scale, hc_base)
        return (
            post_mix.view(*lead, self.n, 1),
            comb_mix.view(*lead, self.n, self.n),
            layer_input.view(*lead, self.c),
        )

    def _decode(
        self,
        tokens: int,
        x: torch.Tensor,
        fn: torch.Tensor,
        hc_scale: torch.Tensor,
        hc_base: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Run the one-launch program of *tokens* tokens, at most ``_DECODE_TOKENS``, whose
        writer threads load every token's streams while the partials are summed. The
        partials of *x*'s device start at ``_EMPTY_SLOT`` and its counter at zero; each launch
        leaves them so for the next."""
        shape = (self.n * self.c // _DECODE_SPAN, tokens, self.n * self.n + 2 * self.n + 1)
        partial = self._workspace(
            ("partial", x.device, tokens),
            lambda: torch.full(shape, _EMPTY_SLOT, dtype=torch.int32, device=x.device),
        )
        counter = self._workspace(
            ("counter", x.device), lambda: torch.zeros(1, dtype=torch.int32, device=x.device)
        )
        program = self.program(self._compile_decode, tokens)
        return program(x.view(tokens, -1), fn, hc_scale, hc_base, partial, counter)

    def _compile_decode(self, cfg: dict, tokens: int) -> CompiledProgram:
        """The one-launch program of *tokens* tokens."""
        return CompiledProgram(
            _pre_decode_kernel(
                self.n,
                self.c,
                1 if self.broadcast else self.n,
                tokens,
                self.rms_eps,
                self.hc_pre_eps,
                self.hc_sinkhorn_eps,
                self.hc_post_mult_value,
                self.sinkhorn_repeat,
            )
        )

    def _compile(
        self, cfg: dict, block_m: int, num_stages: int, splits: int, trigger: bool
    ) -> tuple[CompiledProgram, CompiledProgram]:
        """The projection and mix programs a launch of these facts runs."""
        streams = 1 if self.broadcast else self.n
        gemm = _prenorm_gemm_kernel(self.n, self.c, streams, splits, block_m, num_stages, trigger)
        mix = _pre_mix_kernel(
            self.n,
            self.c,
            streams,
            splits,
            self.rms_eps,
            self.hc_pre_eps,
            self.hc_sinkhorn_eps,
            self.hc_post_mult_value,
            self.sinkhorn_repeat,
        )
        return CompiledProgram(gemm), CompiledProgram(mix)


class HyperConnectionPostPreKernel(Kernel, HyperConnectionPostPreFwdInterface):
    """A seam between two blocks on SM90 tensor cores, for four streams.

    A call of at most ``_DECODE_TOKENS`` tokens runs one launch, ``_post_pre_decode_kernel``,
    whose outputs equal those of ``HyperConnectionPostFwdOp``, ``HyperConnectionPreFwdOp`` and
    ``RMSNormFwdOp`` in turn bitwise. A longer call runs the post-mix program, then
    ``HyperConnectionPreKernel``'s projection on the new streams and a mix launch that also
    normalizes the stream sum: the new streams and the mixes equal the three ops' bitwise, and
    the normalized input sums its squares in an order of its own. Launches of one kernel run
    in stream order: the short calls share its partials and counter. Under ``call.pdl`` the one
    launch is a programmatic dependent launch that reads ``fn`` before it waits; a longer call
    runs without it.

    Args:
        call: The seam. Its ``sm_count`` sizes the reduction splits and its ``smem_budget``
            bounds the projection's ring.
    """

    supported_archs: list[int] = [90]
    _MIN_STAGES = HyperConnectionPreKernel._MIN_STAGES
    _DECODE_TOKENS = HyperConnectionPreKernel._DECODE_TOKENS

    @classmethod
    def refusal(cls, call: HyperConnectionPostPreCall) -> str | None:
        if call.mix_dtype not in (torch.float32, torch.bfloat16):
            return f"reads and writes float32 or bfloat16 mixes, got {call.mix_dtype}"
        # The one launch keeps RMSNormFwdOp's held-row order with its writer threads.
        writers = _DECODE_WRITERS
        norm_threads = paired_width(call.c, 2)
        if not call.c or call.c % writers or norm_threads is None or norm_threads % writers:
            return (
                f"requires a stream width that RMSNormFwdOp holds in a multiple of {writers} "
                f"threads, got {call.c}"
            )
        return _mix_refusal(call, cls._MIN_STAGES) or super().refusal(call)

    def __init__(self, call: HyperConnectionPostPreCall):
        super().__init__(device_index=call.device_index)
        self.n = call.n
        self.c = call.c
        self.mix_dtype = call.mix_dtype
        self.rms_eps = call.rms_eps
        self.hc_pre_eps = call.hc_pre_eps
        self.hc_sinkhorn_eps = call.hc_sinkhorn_eps
        self.hc_post_mult_value = call.hc_post_mult_value
        self.sinkhorn_repeat = call.sinkhorn_repeat
        self.norm_eps = call.norm_eps
        self.sm_count = call.sm_count
        self.smem_budget = call.smem_budget
        self.pdl = call.pdl

    def forward(
        self,
        x: torch.Tensor,
        residual: torch.Tensor,
        post_layer_mix: torch.Tensor,
        comb_res_mix: torch.Tensor,
        fn: torch.Tensor,
        hc_scale: torch.Tensor,
        hc_base: torch.Tensor,
        norm_weight: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        self._require_devices(
            x=x,
            residual=residual,
            post_layer_mix=post_layer_mix,
            comb_res_mix=comb_res_mix,
            fn=fn,
            hc_scale=hc_scale,
            hc_base=hc_base,
            norm_weight=norm_weight,
        )
        n, c = self.n, self.c
        lead = x.shape[:-1]
        tokens = math.prod(lead)
        post_in = post_layer_mix.view(tokens, n)
        comb_in = comb_res_mix.view(tokens, n * n)
        if tokens <= self._DECODE_TOKENS:
            shape = (n * c // _DECODE_SPAN, tokens, n * n + 2 * n + 1)
            partial = self._workspace(
                ("partial", x.device, tokens),
                lambda: torch.full(shape, _EMPTY_SLOT, dtype=torch.int32, device=x.device),
            )
            counter = self._workspace(
                ("counter", x.device), lambda: torch.zeros(1, dtype=torch.int32, device=x.device)
            )
            program = self.program(self._compile_decode, tokens)
            residual_out, post_mix, comb_mix, layer_input = program(
                x.view(tokens, c),
                residual.view(tokens, n * c),
                post_in,
                comb_in,
                fn,
                hc_scale,
                hc_base,
                norm_weight,
                partial,
                counter,
            )
        else:
            residual_out = torch.empty_like(residual)
            self.program(self._compile_post, post_regime(x, residual))(
                x.view(tokens, c),
                residual.view(tokens, n, c),
                post_in,
                comb_in.view(tokens, n, n),
                residual_out.view(tokens, n, c),
            )
            launch = projection_launch(n, c, tokens, self.sm_count, self.smem_budget)
            gemm, mix = self.program(self._compile, *launch)
            partial, sqr = gemm(residual_out.view(tokens, n * c), fn)
            post_mix, comb_mix, layer_input = mix(
                residual_out.view(tokens, n, c), partial, sqr, hc_scale, hc_base, norm_weight
            )
        return (
            residual_out.view(*lead, n, c),
            post_mix.view(*lead, n, 1),
            comb_mix.view(*lead, n, n),
            layer_input.view(*lead, c),
        )

    def _compile_decode(self, cfg: dict, tokens: int) -> CompiledProgram:
        """The one-launch program of *tokens* tokens."""
        return CompiledProgram(
            _post_pre_decode_kernel(
                self.n,
                self.c,
                tokens,
                self.dtype_to_str(self.mix_dtype),
                self.rms_eps,
                self.hc_pre_eps,
                self.hc_sinkhorn_eps,
                self.hc_post_mult_value,
                self.sinkhorn_repeat,
                self.norm_eps,
                self.pdl,
            )
        )

    def _compile_post(self, cfg: dict, regime: str) -> CompiledProgram:
        """The post-mix program of a longer call in *regime*."""
        return CompiledProgram(
            post_program(self.n, self.c, self.dtype_to_str(self.mix_dtype), POST_CONFIG, regime)
        )

    def _compile(
        self, cfg: dict, block_m: int, num_stages: int, splits: int, trigger: bool
    ) -> tuple[CompiledProgram, CompiledProgram]:
        """The projection and the normalizing mix a longer call of these facts runs."""
        gemm = _prenorm_gemm_kernel(self.n, self.c, self.n, splits, block_m, num_stages, trigger)
        mix = _post_pre_mix_kernel(
            self.n,
            self.c,
            splits,
            self.dtype_to_str(self.mix_dtype),
            self.rms_eps,
            self.hc_pre_eps,
            self.hc_sinkhorn_eps,
            self.hc_post_mult_value,
            self.sinkhorn_repeat,
            self.norm_eps,
        )
        return CompiledProgram(gemm), CompiledProgram(mix)

# Copyright (c) 2026 The Qwen team, Alibaba Group.
# Licensed under the MIT License.
# Adapted and modified for TileOps GDN prefill integration.
"""Gated DeltaNet (GDN) private fused forward stage."""

import tilelang
import tilelang.language as T
import torch

from tileops._kernels.build_target import CUDA_BF16_COMPILE_FLAGS, target_cache
from tileops._kernels.constants import LOG2E, WARP_MMA_ROWS
from tileops_nvidia_h200.linear_attention.prefill_common import (
    L2NORM_EPS,
    step_size,
    token_tensor,
)
from tileops_nvidia_h200.state_pool import state_pool_type, state_row


@target_cache(maxsize=32)
@tilelang.jit(
    pass_configs={
        tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: True,
    },
    compile_flags=list(CUDA_BF16_COMPILE_FLAGS),
)
def _build_fused_chunk_gdr_fwd_kernel(
    H,
    Hg,
    DK,
    DV,
    chunk_size,
    scale,
    accum_dtype,
    qkva_dtype,
    g_dtype,
    b_dtype,
    h0_dtype,
    ht_dtype,
    o_dtype,
    seqlen_dtype,
    use_initial_state,
    is_cp,
    l2norm=False,
    beta_sigmoid=False,
    allow_neg_eigval=False,
    block_DV=128,
    state_v_first=False,
    pooled=False,
    slot_stride=0,
    masked: bool = False,
    q_stride=None,
    k_stride=None,
    v_stride=None,
    b_stride=None,
):
    batch_size = T.dynamic("batch_size")
    num_tokens = T.dynamic("num_tokens")
    raw_batch_size = T.dynamic("raw_batch_size")
    pool_size = T.dynamic("pool_size")
    block_S = chunk_size
    # A build that does not normalize never reads this tensor, and the host hands it one
    # token so the allocation carries no cost.
    rnorm_tokens = num_tokens if l2norm else 1
    # Key columns one pass of the query's row reduction holds, which bounds the squares
    # it keeps in registers beside the warp group's own fragments.
    l2norm_reduce_width = 32

    rnorm_shape = (1, rnorm_tokens, Hg)
    q_shape = (1, num_tokens, Hg, DK)
    k_shape = (1, num_tokens, Hg, DK)
    v_shape = (1, num_tokens, H, DV)
    o_shape = (1, num_tokens, H, DV)
    a_shape = (1, num_tokens, H, chunk_size)
    g_shape = (1, num_tokens, H)
    b_shape = (1, num_tokens, H)
    # Under a value-major state the accumulator holds S^T, so every contraction reading or
    # writing it swaps operand order and the value tile becomes its leading extent.
    state_rows, state_cols = (block_DV, DK) if state_v_first else (DK, block_DV)
    state_axes = (DV, DK) if state_v_first else (DK, DV)
    h0_shape = (batch_size, H, *state_axes)
    ht_shape = (raw_batch_size, H, *state_axes)
    pool_shape = (pool_size, H, *state_axes)
    q_type = token_tensor(q_shape, q_stride, qkva_dtype)
    k_type = token_tensor(k_shape, k_stride, qkva_dtype)
    v_type = token_tensor(v_shape, v_stride, qkva_dtype)
    b_type = token_tensor(b_shape, b_stride, b_dtype)

    @T.macro
    def walk(
        q,
        k,
        v,
        a,
        g,
        b,
        k_rnorm,
        h0,
        slots,
        history,
        cu_seqlens,
        cp_seq_map,
        raw_cu_seqlens,
        o,
        ht,
    ):
        with T.Kernel(T.ceildiv(DV, block_DV) * batch_size * H, threads=512) as (bbhv,):
            bbh, bv = bbhv // T.ceildiv(DV, block_DV), bbhv % T.ceildiv(DV, block_DV)
            bb, bh = bbh // H, bbh % H
            bhg = bh // (H // Hg)

            batch_idx = T.alloc_var("int32")
            seq_start_idx = T.alloc_var("int32")
            seq_end_idx = T.alloc_var("int32")
            seq_split_idx = T.alloc_var("int32")

            batch_idx = 0
            seq_start_idx = cu_seqlens[bb]
            seq_end_idx = cu_seqlens[bb + 1]

            raw_batch_idx = T.alloc_var("int32")
            raw_seq_end_idx = T.alloc_var("int32")
            need_store_final_state = T.alloc_var("bool")
            raw_batch_idx = cp_seq_map[bb] if is_cp else bb
            raw_seq_end_idx = raw_cu_seqlens[raw_batch_idx + 1] if is_cp else seq_end_idx
            need_store_final_state = raw_seq_end_idx == seq_end_idx

            num_iters = T.alloc_var("int32")
            num_unmasked_iters = T.alloc_var("int32")
            num_iters = T.ceildiv(seq_end_idx - seq_start_idx, block_S)
            num_unmasked_iters = (seq_end_idx - seq_start_idx) // block_S

            q_shared = T.alloc_shared((2, block_S, DK), dtype=qkva_dtype)
            k_shared = T.alloc_shared((2, block_S, DK), dtype=qkva_dtype)
            v_shared = T.alloc_shared((2, block_S, block_DV), dtype=qkva_dtype)
            a_shared = T.alloc_shared((2, block_S, block_S), dtype=qkva_dtype)
            g_shared = T.alloc_shared((2, block_S), dtype=accum_dtype, scope="shared")
            b_shared = T.alloc_shared((2, block_S), dtype=accum_dtype, scope="shared")

            o_shared = T.alloc_shared((block_S, block_DV), dtype=o_dtype)
            h_shared = T.alloc_shared((state_rows, state_cols), dtype=qkva_dtype)
            vd_shared = T.alloc_shared((block_S, block_DV), dtype=qkva_dtype)
            vn_shared = T.alloc_shared((block_S, block_DV), dtype=qkva_dtype)
            p_shared = T.alloc_shared((block_S, block_S), dtype=qkva_dtype)
            g_exp_shared = T.alloc_shared((block_S), dtype=accum_dtype, scope="shared")
            g_rev_exp_shared = T.alloc_shared((block_S), dtype=accum_dtype, scope="shared")

            h_fragment = T.alloc_fragment((state_rows, state_cols), dtype=accum_dtype)
            o_fragment = T.alloc_fragment((block_S, block_DV), dtype=accum_dtype)
            v_fragment = T.alloc_fragment((block_S, block_DV), dtype=accum_dtype)
            u_fragment = T.alloc_fragment((block_S, block_DV), dtype=accum_dtype)
            p_fragment = T.alloc_fragment((block_S, block_S), dtype=accum_dtype)
            a_fragment = T.alloc_fragment((block_S, block_S), dtype=accum_dtype)
            g_fragment = T.alloc_fragment((block_S, block_S), dtype=accum_dtype)
            g_last_local = T.alloc_local((1), dtype=accum_dtype)

            if l2norm:
                square_fragment = T.alloc_fragment(
                    (block_S, l2norm_reduce_width), dtype=accum_dtype
                )
                sumsq_fragment = T.alloc_fragment((block_S,), dtype=accum_dtype)
                q_rnorm_shared = T.alloc_shared((block_S), dtype=accum_dtype, scope="shared")
                k_rnorm_shared = T.alloc_shared((2, block_S), dtype=accum_dtype, scope="shared")

            data_is_ready = T.alloc_barrier(arrive_count=[96] * 2)
            data_is_free = T.alloc_barrier(arrive_count=[384] * 2)

            bar_o = T.alloc_barrier(arrive_count=128)
            bar_0 = T.alloc_barrier(arrive_count=416)
            bar_1 = T.alloc_barrier(arrive_count=256)
            bar_3 = T.alloc_barrier(arrive_count=128)
            bar_4 = T.alloc_barrier(arrive_count=128)
            bar_5 = T.alloc_barrier(arrive_count=416)

            T.use_swizzle(10)

            tx = T.get_thread_binding()

            PRODUCER_NREG = 32
            CONSUMER_V_NREG = 128
            CONSUMER_S_NREG = 160
            CONSUMER_O_NREG = 128

            if tx < 128:
                T.set_max_nreg(CONSUMER_S_NREG, 1)

                if use_initial_state:
                    # In a pool, a state's row is its sequence's slot. A partitioned walk
                    # starts from the corrected states, one a partition, and ends in the slot.
                    if state_v_first:
                        T.copy(
                            h0[
                                state_row(
                                    None if is_cp else slots, bb, history if masked else None
                                ),
                                bh,
                                bv * block_DV : (bv + 1) * block_DV,
                                0:DK,
                            ],
                            h_fragment,
                        )
                    else:
                        T.copy(
                            h0[
                                state_row(
                                    None if is_cp else slots, bb, history if masked else None
                                ),
                                bh,
                                0:DK,
                                bv * block_DV : (bv + 1) * block_DV,
                            ],
                            h_fragment,
                        )
                else:
                    T.clear(h_fragment)

                for i_s in T.serial(num_iters):
                    T.barrier_wait(data_is_ready[i_s % 2], (i_s // 2 + 0) % 2)
                    T.barrier_arrive(bar_0)

                    T.barrier_wait(bar_0, i_s % 2)
                    T.copy(h_fragment, h_shared)
                    T.barrier_arrive(bar_1)

                    T.barrier_wait(bar_1, i_s % 2)
                    # S = g_last * S
                    g_last_local[0] = g_exp_shared[block_S - 1]
                    for j_a, j_b in T.Parallel(state_rows, state_cols):
                        h_fragment[j_a, j_b] *= g_last_local[0]
                    T.barrier_arrive(bar_5)

                    T.barrier_wait(bar_5, i_s % 2)
                    # S += K^T @ V'
                    if state_v_first:
                        T.gemm(
                            vn_shared,
                            k_shared[i_s % 2, :, :],
                            h_fragment,
                            transpose_A=True,
                            clear_accum=False,
                        )
                    else:
                        T.gemm(
                            k_shared[i_s % 2, :, :],
                            vn_shared,
                            h_fragment,
                            transpose_A=True,
                            clear_accum=False,
                        )

                    T.barrier_arrive(data_is_free[i_s % 2])

                if need_store_final_state:
                    if state_v_first:
                        T.copy(
                            h_fragment,
                            ht[
                                state_row(slots, raw_batch_idx),
                                bh,
                                bv * block_DV : (bv + 1) * block_DV,
                                0:DK,
                            ],
                        )
                    else:
                        T.copy(
                            h_fragment,
                            ht[
                                state_row(slots, raw_batch_idx),
                                bh,
                                0:DK,
                                bv * block_DV : (bv + 1) * block_DV,
                            ],
                        )

            elif tx < 256:
                T.set_max_nreg(CONSUMER_V_NREG, 1)

                for i_s in T.serial(num_iters):
                    T.barrier_wait(data_is_ready[i_s % 2], (i_s // 2 + 0) % 2)
                    T.barrier_arrive(bar_0)

                    T.barrier_wait(bar_0, i_s % 2)
                    if l2norm:
                        # The query and the key enter every product of this stage on a free
                        # index, so each row scale is folded into the per-row factors those
                        # products already carry and neither staged tile is rewritten. The
                        # key's reciprocal norm is the block solve's Gram diagonal, staged
                        # with the gate; only the query's is reduced here.
                        T.clear(sumsq_fragment)
                        for start in T.serial(DK // l2norm_reduce_width):
                            T.copy(
                                q_shared[
                                    i_s % 2,
                                    :,
                                    start * l2norm_reduce_width : (start + 1) * l2norm_reduce_width,
                                ],
                                square_fragment,
                            )
                            for j_s, j_k in T.Parallel(block_S, l2norm_reduce_width):
                                square_fragment[j_s, j_k] *= square_fragment[j_s, j_k]
                            T.reduce_sum(square_fragment, sumsq_fragment, dim=1, clear=False)
                        for j_s in T.Parallel(block_S):
                            q_rnorm_shared[j_s] = T.rsqrt(sumsq_fragment[j_s] + L2NORM_EPS)
                    # Precompute g, g_last/g
                    for j_s in T.Parallel(block_S):
                        g_exp_shared[j_s] = T.exp2(g_shared[i_s % 2, j_s] * LOG2E)
                    for j_s in T.Parallel(block_S):
                        g_rev_exp_shared[j_s] = T.if_then_else(
                            seq_start_idx + i_s * block_S + j_s < seq_end_idx,
                            T.exp2(
                                (g_shared[i_s % 2, block_S - 1] - g_shared[i_s % 2, j_s]) * LOG2E
                            ),
                            0.0,
                        )
                    T.barrier_arrive(bar_1)

                    T.barrier_wait(bar_1, i_s % 2)
                    # U = K @ S
                    T.gemm(
                        k_shared[i_s % 2, :, :],
                        h_shared,
                        u_fragment,
                        transpose_B=state_v_first,
                        clear_accum=True,
                    )

                    # W = V - g * U
                    if l2norm:
                        for j_s, j_v in T.Parallel(block_S, block_DV):
                            u_fragment[j_s, j_v] *= (
                                -g_exp_shared[j_s] * k_rnorm_shared[i_s % 2, j_s]
                            )
                    else:
                        for j_s, j_v in T.Parallel(block_S, block_DV):
                            u_fragment[j_s, j_v] *= -g_exp_shared[j_s]
                    for j_s, j_v in T.Parallel(block_S, block_DV):
                        u_fragment[j_s, j_v] += v_shared[i_s % 2, j_s, j_v]
                    for j_s, j_v in T.Parallel(block_S, block_DV):
                        v_shared[i_s % 2, j_s, j_v] = u_fragment[j_s, j_v]

                    T.barrier_wait(bar_3, i_s % 2)
                    # Vd = Ag @ W
                    T.gemm(
                        a_shared[i_s % 2, :, :],
                        v_shared[i_s % 2, :, :],
                        v_fragment,
                        clear_accum=True,
                    )
                    T.copy(v_fragment, vd_shared)
                    T.barrier_arrive(bar_4)

                    # V' = g_last/g Vd
                    if l2norm:
                        for j_s, j_v in T.Parallel(block_S, block_DV):
                            v_fragment[j_s, j_v] *= (
                                g_rev_exp_shared[j_s] * k_rnorm_shared[i_s % 2, j_s]
                            )
                    else:
                        for j_s, j_v in T.Parallel(block_S, block_DV):
                            v_fragment[j_s, j_v] *= g_rev_exp_shared[j_s]
                    T.copy(v_fragment, vn_shared)
                    T.barrier_arrive(bar_5)

                    T.barrier_wait(bar_5, i_s % 2)

                    T.barrier_arrive(data_is_free[i_s % 2])

            elif tx < 384:
                T.set_max_nreg(CONSUMER_O_NREG, 1)

                for i_s in T.serial(num_iters):
                    T.barrier_wait(data_is_ready[i_s % 2], (i_s // 2 + 0) % 2)
                    T.barrier_arrive(bar_0)

                    T.barrier_wait(bar_0, i_s % 2)
                    # P = Q K^T
                    T.gemm(
                        q_shared[i_s % 2, :, :],
                        k_shared[i_s % 2, :, :],
                        p_fragment,
                        transpose_B=True,
                        clear_accum=True,
                    )

                    # G = Lower(diag(g) @ I @ diag(1/g))
                    for j_s, j_t in T.Parallel(block_S, block_S):
                        g_fragment[j_s, j_t] = g_shared[i_s % 2, j_s] - g_shared[i_s % 2, j_t]
                    for j_s, j_t in T.Parallel(block_S, block_S):
                        if j_s >= j_t:
                            g_fragment[j_s, j_t] = T.exp2(g_fragment[j_s, j_t] * LOG2E)
                        else:
                            g_fragment[j_s, j_t] = 0
                    # Ag = G * Ar * b
                    for j_s, j_t in T.Parallel(block_S, block_S):
                        a_fragment[j_s, j_t] = a_shared[i_s % 2, j_s, j_t]
                    for j_s, j_t in T.Parallel(block_S, block_S):
                        a_fragment[j_s, j_t] *= g_fragment[j_s, j_t]
                    for j_s, j_t in T.Parallel(block_S, block_S):
                        a_fragment[j_s, j_t] *= b_shared[i_s % 2, j_t]
                    for j_s, j_t in T.Parallel(block_S, block_S):
                        a_shared[i_s % 2, j_s, j_t] = a_fragment[j_s, j_t]

                    T.barrier_wait(bar_1, i_s % 2)
                    # O = Q @ S
                    T.gemm(
                        q_shared[i_s % 2, :, :],
                        h_shared,
                        o_fragment,
                        transpose_B=state_v_first,
                        clear_accum=True,
                    )

                    # Pg = s * G * P
                    if l2norm:
                        for j_s, j_t in T.Parallel(block_S, block_S):
                            p_fragment[j_s, j_t] *= (
                                scale
                                * g_fragment[j_s, j_t]
                                * q_rnorm_shared[j_s]
                                * k_rnorm_shared[i_s % 2, j_t]
                            )
                    else:
                        for j_s, j_t in T.Parallel(block_S, block_S):
                            p_fragment[j_s, j_t] *= scale * g_fragment[j_s, j_t]
                    T.copy(p_fragment, p_shared)
                    T.barrier_arrive(bar_3)
                    # O = s * g * O
                    if l2norm:
                        for j_s, j_v in T.Parallel(block_S, block_DV):
                            o_fragment[j_s, j_v] *= scale * g_exp_shared[j_s] * q_rnorm_shared[j_s]
                    else:
                        for j_s, j_v in T.Parallel(block_S, block_DV):
                            o_fragment[j_s, j_v] *= scale * g_exp_shared[j_s]

                    T.barrier_wait(bar_4, i_s % 2)
                    # O += Pg @ Vd
                    T.gemm(p_shared, vd_shared, o_fragment, clear_accum=False)
                    T.barrier_arrive(bar_5)

                    T.barrier_wait(bar_5, i_s % 2)
                    T.copy(o_fragment, o_shared)

                    T.barrier_arrive(data_is_free[i_s % 2])

                T.barrier_arrive(bar_o)

            else:
                T.set_max_nreg(PRODUCER_NREG, 0)

                if tx < 384 + 32:
                    for i_s in T.serial(num_iters):
                        T.barrier_wait(data_is_free[i_s % 2], (i_s // 2 + 1) % 2)
                        left = seq_start_idx + i_s * block_S
                        right = left + block_S

                        T.tma_copy(
                            q[batch_idx, left:right, bhg, 0:DK],
                            q_shared[i_s % 2, :, :],
                            barrier=data_is_ready[i_s % 2],
                        )
                        T.tma_copy(
                            k[batch_idx, left:right, bhg, 0:DK],
                            k_shared[i_s % 2, :, :],
                            barrier=data_is_ready[i_s % 2],
                        )

                        T.barrier_arrive(data_is_ready[i_s % 2])

                elif tx < 384 + 64:
                    for i_s in T.serial(num_iters):
                        T.barrier_wait(data_is_free[i_s % 2], (i_s // 2 + 1) % 2)
                        left = seq_start_idx + i_s * block_S
                        right = left + block_S

                        T.tma_copy(
                            v[
                                batch_idx,
                                left:right,
                                bh,
                                bv * block_DV : (bv + 1) * block_DV,
                            ],
                            v_shared[i_s % 2, :, :],
                            barrier=data_is_ready[i_s % 2],
                        )
                        if right <= seq_end_idx:
                            for j_s in T.Parallel(block_S):
                                b_shared[i_s % 2, j_s] = step_size(
                                    b[batch_idx, left + j_s, bh], beta_sigmoid, allow_neg_eigval
                                )
                        else:
                            for j_s in T.Parallel(block_S):
                                if left + j_s < seq_end_idx:
                                    b_shared[i_s % 2, j_s] = step_size(
                                        b[batch_idx, left + j_s, bh],
                                        beta_sigmoid,
                                        allow_neg_eigval,
                                    )
                                else:
                                    b_shared[i_s % 2, j_s] = 0
                        if l2norm:
                            for j_s in T.Parallel(block_S):
                                k_rnorm_shared[i_s % 2, j_s] = k_rnorm[
                                    batch_idx, T.min(left + j_s, seq_end_idx - 1), bhg
                                ]

                        T.barrier_arrive(data_is_ready[i_s % 2])

                elif tx < 384 + 96:
                    for i_s in T.serial(num_iters):
                        T.barrier_wait(data_is_free[i_s % 2], (i_s // 2 + 1) % 2)
                        left = seq_start_idx + i_s * block_S
                        right = left + block_S

                        T.tma_copy(
                            a[batch_idx, left:right, bh, 0:block_S],
                            a_shared[i_s % 2, :, :],
                            barrier=data_is_ready[i_s % 2],
                        )
                        if right <= seq_end_idx:
                            for j_s in T.Parallel(block_S):
                                g_shared[i_s % 2, j_s] = g[batch_idx, left + j_s, bh]
                        else:
                            for j_s in T.Parallel(block_S):
                                if left + j_s < seq_end_idx:
                                    g_shared[i_s % 2, j_s] = g[batch_idx, left + j_s, bh]
                                else:
                                    g_shared[i_s % 2, j_s] = g[batch_idx, seq_end_idx - 1, bh]

                        T.barrier_arrive(data_is_ready[i_s % 2])

                else:
                    for i_s in T.serial(num_unmasked_iters):
                        right = seq_start_idx + i_s * block_S
                        left = right - block_S

                        T.barrier_arrive(bar_0)

                        T.barrier_wait(bar_0, i_s % 2)
                        if i_s > 0:
                            T.copy(
                                o_shared,
                                o[
                                    batch_idx,
                                    left:right,
                                    bh,
                                    bv * block_DV : (bv + 1) * block_DV,
                                ],
                            )
                        T.barrier_arrive(bar_5)

                        T.barrier_wait(bar_1, i_s % 2)

                    if num_unmasked_iters < num_iters:
                        seq_split_idx = seq_start_idx + num_unmasked_iters * block_S

                        T.barrier_arrive(bar_0)

                        T.barrier_wait(bar_0, num_unmasked_iters % 2)
                        if num_unmasked_iters > 0:
                            T.copy(
                                o_shared,
                                o[
                                    batch_idx,
                                    seq_split_idx - block_S : seq_split_idx,
                                    bh,
                                    bv * block_DV : (bv + 1) * block_DV,
                                ],
                            )
                        T.barrier_arrive(bar_5)

                        T.barrier_wait(bar_1, num_unmasked_iters % 2)

                    seq_split_idx = seq_start_idx + (num_iters - 1) * block_S

                    T.barrier_wait(bar_o, 0)
                    if num_iters > 0:
                        for j_s, j_v in T.Parallel(block_S, block_DV):
                            with T.If(seq_split_idx + j_s < seq_end_idx):  # noqa: SIM117
                                with T.Then():
                                    o[
                                        batch_idx,
                                        seq_split_idx + j_s,
                                        bh,
                                        bv * block_DV + j_v,
                                    ] = o_shared[j_s, j_v]

    if pooled:
        pool_type = state_pool_type(pool_shape, ht_dtype, slot_stride)
    if not pooled:

        @T.prim_func
        def fused_chunk_gdr_fwd_kernel(
            q: q_type,
            k: k_type,
            v: v_type,
            a: T.Tensor(a_shape, dtype=qkva_dtype),
            g: T.Tensor(g_shape, dtype=g_dtype),
            b: b_type,
            k_rnorm: T.Tensor(rnorm_shape, dtype=accum_dtype),
            h0: T.Tensor(h0_shape, dtype=h0_dtype),
            cu_seqlens: T.Tensor([batch_size + 1], dtype=seqlen_dtype),
            cp_seq_map: T.Tensor([batch_size], dtype=seqlen_dtype),
            raw_cu_seqlens: T.Tensor([raw_batch_size + 1], dtype=seqlen_dtype),
            o: T.Tensor(o_shape, dtype=o_dtype),
            ht: T.Tensor(ht_shape, dtype=ht_dtype),
        ):
            walk(
                q,
                k,
                v,
                a,
                g,
                b,
                k_rnorm,
                h0,
                None,
                None,
                cu_seqlens,
                cp_seq_map,
                raw_cu_seqlens,
                o,
                ht,
            )

    elif is_cp:

        @T.prim_func
        def fused_chunk_gdr_fwd_kernel(
            q: q_type,
            k: k_type,
            v: v_type,
            a: T.Tensor(a_shape, dtype=qkva_dtype),
            g: T.Tensor(g_shape, dtype=g_dtype),
            b: b_type,
            k_rnorm: T.Tensor(rnorm_shape, dtype=accum_dtype),
            h0: T.Tensor(h0_shape, dtype=h0_dtype),
            slots: T.Tensor([raw_batch_size], dtype="int32"),
            cu_seqlens: T.Tensor([batch_size + 1], dtype=seqlen_dtype),
            cp_seq_map: T.Tensor([batch_size], dtype=seqlen_dtype),
            raw_cu_seqlens: T.Tensor([raw_batch_size + 1], dtype=seqlen_dtype),
            o: T.Tensor(o_shape, dtype=o_dtype),
            ht: pool_type,
        ):
            walk(
                q,
                k,
                v,
                a,
                g,
                b,
                k_rnorm,
                h0,
                slots,
                None,
                cu_seqlens,
                cp_seq_map,
                raw_cu_seqlens,
                o,
                ht,
            )

    else:
        # A whole walk reads its starting state from the pool and writes its final state back
        # to the same slot, through the one buffer.

        @T.prim_func
        def fused_chunk_gdr_fwd_kernel(
            q: q_type,
            k: k_type,
            v: v_type,
            a: T.Tensor(a_shape, dtype=qkva_dtype),
            g: T.Tensor(g_shape, dtype=g_dtype),
            b: b_type,
            k_rnorm: T.Tensor(rnorm_shape, dtype=accum_dtype),
            h0: pool_type,
            slots: T.Tensor([batch_size], dtype="int32"),
            history: T.Tensor([batch_size], "uint8" if masked else "int32"),
            cu_seqlens: T.Tensor([batch_size + 1], dtype=seqlen_dtype),
            cp_seq_map: T.Tensor([batch_size], dtype=seqlen_dtype),
            raw_cu_seqlens: T.Tensor([raw_batch_size + 1], dtype=seqlen_dtype),
            o: T.Tensor(o_shape, dtype=o_dtype),
        ):
            walk(
                q,
                k,
                v,
                a,
                g,
                b,
                k_rnorm,
                h0,
                slots,
                history,
                cu_seqlens,
                cp_seq_map,
                raw_cu_seqlens,
                o,
                h0,
            )

    return fused_chunk_gdr_fwd_kernel


def forward_value_tile(grid_size: int, dim: int, state_v_first: bool, sm_count: int) -> int:
    """The forward's value tile over *grid_size* (row, head) pairs.

    The tile halves, down to 32 columns, each time the grid falls below 0.7 or 0.35 of the
    device's *sm_count* SMs, so a small grid runs more CTAs; the state's width and layout
    bound it.
    """
    # Fraction of the SMs the grid aims to fill.
    sm_fill = 0.7
    target_num_ctas = int(sm_count * sm_fill)
    if grid_size >= target_num_ctas:
        block_DV = min(128, dim)
    elif grid_size * 2 >= target_num_ctas:
        block_DV = min(64, dim)
    else:
        block_DV = min(32, dim)
    # The transposed accumulator's leading extent is the value tile, which no matrix
    # operand may take below one warp-level MMA.
    if state_v_first:
        block_DV = max(block_DV, min(WARP_MMA_ROWS, dim))
    return block_DV


def fused_gdr_fwd_program(
    heads,
    key_heads,
    dim,
    rows,
    scale,
    dtype,
    g_dtype,
    b_dtype,
    seqlen_dtype,
    *,
    h0_dtype=None,
    is_cp,
    state_v_first=False,
    l2norm=False,
    beta_sigmoid=False,
    allow_neg_eigval=False,
    pooled=False,
    slot_stride=0,
    masked: bool = False,
    sm_count,
    q_stride=None,
    k_stride=None,
    v_stride=None,
    b_stride=None,
):
    """The program :func:`fused_gdr_fwd` launches, over 64-token chunks.

    The value tile is :func:`forward_value_tile` of ``rows * heads``. *h0_dtype* is the
    initial state's dtype, ``None`` without one; *seqlen_dtype* is the offsets' dtype. Under *pooled* each sequence's final state is
    written to its slot of a state pool, and a whole walk also starts from that slot.
    *q_stride*, *k_stride*, *v_stride* and *b_stride* are the elements between two tokens of
    ``q``, ``k``, ``v`` and ``b``, each ``None`` where that tensor is packed.
    """
    assert dim in (64, 128)
    block_DV = forward_value_tile(rows * heads, dim, state_v_first, sm_count)
    return _build_fused_chunk_gdr_fwd_kernel(
        heads,
        key_heads,
        dim,
        dim,
        64,
        dim ** (-0.5) if scale is None else scale,
        qkva_dtype=dtype,
        g_dtype=g_dtype,
        b_dtype=b_dtype,
        h0_dtype=torch.float32 if h0_dtype is None else h0_dtype,
        ht_dtype=torch.float32,
        o_dtype=dtype,
        seqlen_dtype=seqlen_dtype,
        accum_dtype="float32",
        use_initial_state=h0_dtype is not None,
        is_cp=is_cp,
        l2norm=l2norm,
        beta_sigmoid=beta_sigmoid,
        allow_neg_eigval=allow_neg_eigval,
        block_DV=block_DV,
        state_v_first=state_v_first,
        pooled=pooled,
        slot_stride=slot_stride,
        masked=masked,
        q_stride=q_stride,
        k_stride=k_stride,
        v_stride=v_stride,
        b_stride=b_stride,
    )


def fused_gdr_fwd(
    program,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    a: torch.Tensor,
    g: torch.Tensor,
    b: torch.Tensor,
    initial_state: torch.Tensor | None,
    cu_seqlens: torch.LongTensor,
    cp_seq_map: torch.LongTensor | None = None,
    raw_cu_seqlens: torch.LongTensor | None = None,
    state_v_first: bool = False,
    k_rnorm: torch.Tensor | None = None,
    state_indices: torch.Tensor | None = None,
    history: torch.Tensor | None = None,
    pool: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
):
    """Launch *program*, which :func:`fused_gdr_fwd_program` built for these tensors.

    With *state_indices*, each sequence's final state goes to its slot of *pool*, which is
    returned as the final state; a whole walk (no *cp_seq_map*) also starts from that slot,
    unless *history* selects a zero start. A partitioned walk starts from the corrected
    *initial_state*. The optional *out* is a contiguous
    view with the shape and dtype of *v*.
    """
    batch_size, num_tokens, Hg, K = k.shape
    _, _, H, V = v.shape
    assert K == V and K in (64, 128)

    real_batch_size = len(cu_seqlens) - 1
    seqlen_dtype = cu_seqlens.dtype

    partitioned = cp_seq_map is not None
    if cp_seq_map is None:
        cp_seq_map = torch.empty((real_batch_size,), dtype=seqlen_dtype, device=k.device)

    if raw_cu_seqlens is None:
        raw_cu_seqlens = torch.empty((real_batch_size + 1,), dtype=seqlen_dtype, device=k.device)
    o = v.new_empty(v.shape) if out is None else out
    if k_rnorm is None:
        k_rnorm = torch.empty((batch_size, 1, Hg), dtype=torch.float32, device=k.device)
    if state_indices is not None:
        final_state = pool
        if partitioned:
            states, written = (initial_state, state_indices), (pool,)
        else:
            states, written = (
                (
                    pool,
                    state_indices,
                    state_indices if history is None else history.view(torch.uint8),
                ),
                (),
            )
    else:
        state_axes = (V, K) if state_v_first else (K, V)
        if initial_state is None:
            initial_state = torch.empty(
                (real_batch_size, H, *state_axes), dtype=torch.float32, device=k.device
            )
        final_state = torch.empty(
            (raw_cu_seqlens.shape[0] - 1, H, *state_axes), dtype=torch.float32, device=k.device
        )
        states, written = (initial_state,), (final_state,)
    program(
        q,
        k,
        v,
        a,
        g,
        b,
        k_rnorm,
        *states,
        cu_seqlens,
        cp_seq_map,
        raw_cu_seqlens,
        o,
        *written,
    )
    return o, final_state

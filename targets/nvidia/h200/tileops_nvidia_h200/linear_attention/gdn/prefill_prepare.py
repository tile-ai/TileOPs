# Copyright (c) 2026 The Qwen team, Alibaba Group.
# Licensed under the MIT License.
# Adapted and modified for TileOps GDN prefill integration.
"""Gated DeltaNet (GDN) private recurrence preparation and state-correction stages."""

import tilelang
import tilelang.language as T
import torch

from tileops._kernels.build_target import CUDA_BF16_COMPILE_FLAGS, target_cache
from tileops._kernels.constants import LOG2E
from tileops_nvidia_h200.linear_attention.chunk_plan import CHUNK_SIZE
from tileops_nvidia_h200.linear_attention.prefill_common import (
    INVERSE_BLOCK,
    block_inverse_macro,
    step_size,
    token_tensor,
)
from tileops_nvidia_h200.state_pool import state_pool_type, state_row


@target_cache(maxsize=32)
def prefill_solve_warpgroup_tl(
    total_tokens: int,
    num_sequences: int,
    head: int,
    key_head: int,
    dim_k: int,
    dtype: str,
    beta_sigmoid: bool,
    allow_neg_eigval: bool,
    seq_len: int,
    k_stride: int | None,
    beta_stride: int | None,
):
    """The block solve on one warp group a (chunk, head), for SM90, over rows of one length.

    The inverse is the one-warp block solve's: the Gram matrix of the chunk's key, its
    strictly lower part scaled by beta, and the inverse in 16 x 16 blocks, each block
    rounded and each partial sum added in that solve's order. The Gram matrix is one
    product over the whole key rather than ten block products. The four warps share the
    work, so a chunk waits on fewer serial steps. *k_stride* and *beta_stride* are the
    elements between two tokens of the key and of beta, each ``None`` where it is packed.
    """
    chunk_size = 64
    blk = INVERSE_BLOCK
    blocks = chunk_size // blk
    group = head // key_head
    chunks_per_sequence = tilelang.cdiv(seq_len, chunk_size)
    num_chunks = num_sequences * chunks_per_sequence
    accum_dtype = "float32"
    invert = block_inverse_macro(accum_dtype, dtype)

    @tilelang.jit(
        out_idx=[],
        pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: True},
        compile_flags=list(CUDA_BF16_COMPILE_FLAGS),
    )
    def _func():
        @T.prim_func
        def prefill_solve_warpgroup_tl(
            k: token_tensor((1, total_tokens, key_head, dim_k), k_stride, dtype),
            beta: token_tensor((1, total_tokens, head), beta_stride, dtype),
            A: T.Tensor([1, total_tokens, head, chunk_size], dtype),
        ):
            # The heads of one chunk launch next to each other, so the value heads of a key
            # head read its tile from L2 after the first brings it in.
            with T.Kernel(head, num_chunks, threads=128) as (hid, cid):
                k_shared = T.alloc_shared([chunk_size, dim_k], dtype)
                # Block row r of the 64 x 64 matrices sits at [r].
                lower_shared = T.alloc_shared([blocks, blk, chunk_size], dtype)
                inverse_shared = T.alloc_shared([blocks, blk, chunk_size], dtype)
                partial_shared = T.alloc_shared([7, blk, blk], dtype)
                gram_fragment = T.alloc_fragment([chunk_size, chunk_size], accum_dtype)
                beta_fragment = T.alloc_fragment([chunk_size], accum_dtype)
                block_fragment_0 = T.alloc_fragment([blk, blk], accum_dtype)
                block_fragment_1 = T.alloc_fragment([blk, blk], accum_dtype)
                block_fragment_2 = T.alloc_fragment([blk, blk], accum_dtype)
                block_fragment_3 = T.alloc_fragment([blk, blk], accum_dtype)
                steps = T.alloc_barrier(arrive_count=[128] * 3)
                T.annotate_layout(
                    {
                        lower_shared: tilelang.layout.make_swizzled_layout(lower_shared),
                        inverse_shared: tilelang.layout.make_swizzled_layout(inverse_shared),
                        partial_shared: tilelang.layout.make_swizzled_layout(partial_shared),
                    }
                )
                tx = T.get_thread_binding()

                row = cid // chunks_per_sequence * seq_len
                base = row + cid % chunks_per_sequence * chunk_size
                end = row + seq_len
                khid = hid // group

                # A row past the sequence's end takes a zero step size, so its row of the
                # strictly lower matrix is zero and its row of the inverse the identity's.
                if base + chunk_size <= end:
                    T.copy(k[0, base : base + chunk_size, khid, :], k_shared)
                else:
                    for t, d in T.Parallel(chunk_size, dim_k):
                        k_shared[t, d] = k[0, T.min(base + t, end - 1), khid, d]
                for t in T.Parallel(chunk_size):
                    beta_fragment[t] = T.if_then_else(
                        base + t < end,
                        T.cast(
                            step_size(
                                beta[0, T.min(base + t, end - 1), hid],
                                beta_sigmoid,
                                allow_neg_eigval,
                            ),
                            accum_dtype,
                        ),
                        T.float32(0.0),
                    )
                for b, i, j in T.Parallel(blocks, blk, chunk_size):
                    inverse_shared[b, i, j] = T.cast(0, dtype)
                T.gemm(k_shared, k_shared, gram_fragment, transpose_B=True, clear_accum=True)

                # L = strict_lower(diag(beta) K K^T).
                for i, j in T.Parallel(chunk_size, chunk_size):
                    lower_shared[i // blk, i % blk, j] = T.cast(
                        T.if_then_else(
                            i > j, gram_fragment[i, j] * beta_fragment[i], T.float32(0.0)
                        ),
                        dtype,
                    )
                T.sync_threads()
                invert(
                    tx,
                    0,
                    lower_shared,
                    inverse_shared,
                    partial_shared,
                    block_fragment_0,
                    block_fragment_1,
                    block_fragment_2,
                    block_fragment_3,
                    steps,
                    0,
                )
                T.sync_threads()

                for i, j in T.Parallel(chunk_size, chunk_size):
                    if base + i < end:
                        A[0, base + i, hid, j] = inverse_shared[i // blk, i % blk, j]

        return prefill_solve_warpgroup_tl

    return _func()


def prefill_solve_warpgroup(program, k: torch.Tensor, beta: torch.Tensor) -> torch.Tensor:
    """The per-chunk triangular inverse, one warp group a (chunk, head), on SM90.

    The inverse :func:`prefill_blocksolve_A_bthd` forms without a gate or a key norm, for
    rows packed back to back that all have one length.

    Args:
        program: What :func:`prefill_solve_warpgroup_tl` built for these tensors.
        k: ``(1, total_tokens, key_head, dim_k)`` keys, their tokens as far apart as
            *program* was built for.
        beta: ``(1, total_tokens, head)`` step sizes.

    Returns:
        New ``(1, total_tokens, head, 64)`` inverse in *k*'s dtype.
    """
    total_tokens = k.shape[1]
    head = beta.shape[-1]
    A = torch.empty(1, total_tokens, head, 64, dtype=k.dtype, device=k.device)
    program(k, beta, A)
    return A


@target_cache(maxsize=32)
@tilelang.jit()
def _build_warmup_chunks_kernel(
    num_heads,
    threshold,
    accum_dtype,
    g_dtype,
    mask_dtype,
    seqlen_dtype,
):
    chunk_size = CHUNK_SIZE
    batch_size = T.dynamic("batch_size")
    num_tokens = T.dynamic("num_tokens")
    num_threads = tilelang.cdiv(num_heads, 32) * 32

    @T.prim_func
    def warmup_chunks_kernel(
        g: T.Tensor([1, num_tokens, num_heads], dtype=g_dtype),
        ht_mask: T.Tensor([batch_size], dtype=mask_dtype),
        cu_seqlens: T.Tensor([batch_size + 1], dtype=seqlen_dtype),
        num_warmup_chunks: T.Tensor([batch_size, num_heads], dtype=seqlen_dtype),
        fallback_mask: T.Tensor([batch_size, num_heads], dtype=mask_dtype),
    ):
        with T.Kernel(batch_size, threads=num_threads) as (bb,):
            if ht_mask[bb]:
                for i_h in T.Parallel(num_heads):
                    num_warmup_chunks[bb, i_h] = 0
            else:
                seq_start_idx = T.alloc_var("int32")
                seq_end_idx = T.alloc_var("int32")
                num_iters = T.alloc_var("int32")
                seq_start_idx = cu_seqlens[bb]
                seq_end_idx = cu_seqlens[bb + 1]
                num_iters = (seq_end_idx - seq_start_idx) // chunk_size

                g_fragment = T.alloc_fragment((num_heads), dtype=accum_dtype)
                g_cumsum = T.alloc_fragment((num_heads), dtype=accum_dtype)
                n_fragment = T.alloc_fragment((num_heads), dtype=seqlen_dtype)
                f_fragment = T.alloc_fragment((num_heads), dtype=mask_dtype)
                T.clear(g_cumsum)
                T.fill(n_fragment, num_iters)
                T.fill(f_fragment, True)

                for i_s in T.serial(num_iters):
                    for i_h in T.Parallel(num_heads):
                        g_fragment[i_h] = g[0, seq_end_idx - i_s * chunk_size - 1, i_h]
                    for i_h in T.Parallel(num_heads):
                        g_cumsum[i_h] += g_fragment[i_h]
                    for i_h in T.Parallel(num_heads):
                        if g_cumsum[i_h] < threshold and n_fragment[i_h] == num_iters:
                            n_fragment[i_h] = i_s + 1
                            f_fragment[i_h] = False

                for i_h in T.Parallel(num_heads):
                    num_warmup_chunks[bb, i_h] = n_fragment[i_h]
                for i_h in T.Parallel(num_heads):
                    fallback_mask[bb, i_h] = f_fragment[i_h]

    return warmup_chunks_kernel


def warmup_chunks_program(num_heads, g_dtype, mask_dtype, seqlen_dtype):
    """The program :func:`get_warmup_chunks` launches, over 64-token chunks."""
    return _build_warmup_chunks_kernel(
        num_heads=num_heads,
        threshold=-10.0,
        accum_dtype="float32",
        g_dtype=g_dtype,
        mask_dtype=mask_dtype,
        seqlen_dtype=seqlen_dtype,
    )


def get_warmup_chunks(
    program,
    g: torch.Tensor,  # [1, num_total_tokens, num_v_heads]
    cu_seqlens: torch.Tensor,  # [cp_real_batch_size + 1]
    ht_mask: torch.Tensor,  # [cp_real_batch_size]
):
    batch_size, num_tokens, num_heads = g.shape
    real_batch_size = ht_mask.shape[0]
    assert cu_seqlens.shape[0] == real_batch_size + 1
    assert batch_size == 1

    num_warmup_chunks = torch.empty(
        [real_batch_size, num_heads], dtype=cu_seqlens.dtype, device=cu_seqlens.device
    )
    fallback_mask = torch.empty(
        [real_batch_size, num_heads], dtype=ht_mask.dtype, device=cu_seqlens.device
    )
    program(g, ht_mask, cu_seqlens, num_warmup_chunks, fallback_mask)

    return num_warmup_chunks, fallback_mask


@target_cache(maxsize=32)
# FIXME(staged-rollout): correct_h0 runs without automatic warp specialization.
#
# Broken invariant: TileLang's warp specialization serves every pipelined TMA kernel.
# Why: its producer has every thread wait on the empty mbarrier while one thread issues
#      the TMA; a producer warp that falls two phases behind waits on an aliased parity forever.
# Cleanup: drop the pass config once TileLang's producer waits stay within one phase.
@tilelang.jit(pass_configs={tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True})
def _build_correct_h0_kernel(
    H,
    DK,
    DV,
    res_dtype,
    accum_dtype,
    buffer_dtype,
    seqlen_dtype,
    mask_dtype,
    use_raw_h0,
    state_v_first: bool = False,
    pooled: bool = False,
    slot_stride=0,
    masked: bool = False,
):
    block_DV = 32
    cp_batch_size = T.dynamic("cp_batch_size")
    raw_batch_size = T.dynamic("raw_batch_size")
    pool_size = T.dynamic("pool_size")
    # Under a value-major state this accumulator holds the transpose, like the recurrence's.
    # The warmup pass writes ht_buffer and mt_buffer key-major either way, so a value-major
    # build transposes ht_buffer as it stages it.
    state_axes = (DV, DK) if state_v_first else (DK, DV)
    state_rows, state_cols = (block_DV, DK) if state_v_first else (DK, block_DV)

    @T.macro
    def kernel_body(
        bh,
        bv,
        seq_start_idx,
        num_iters,
        ht_buffer,
        mt_buffer,
        fallback_mask,
        cp_h0,
        h_fragment,
    ):
        h_shared = T.alloc_shared((DK, block_DV), dtype=buffer_dtype)
        hd_shared = T.alloc_shared((state_rows, state_cols), dtype=buffer_dtype)
        m_shared = T.alloc_shared((DK, DK), dtype=buffer_dtype)

        for i_s in T.Pipelined(num_iters - 1, num_stages=2):
            if fallback_mask[seq_start_idx + i_s, bh]:
                T.copy(h_fragment, hd_shared)
            T.copy(
                ht_buffer[seq_start_idx + i_s, bh, 0:DK, bv * block_DV : (bv + 1) * block_DV],
                h_shared,
            )
            if state_v_first:
                for iv, ik in T.Parallel(block_DV, DK):
                    h_fragment[iv, ik] = h_shared[ik, iv]
            else:
                T.copy(h_shared, h_fragment)
            if fallback_mask[seq_start_idx + i_s, bh]:
                T.copy(mt_buffer[seq_start_idx + i_s, bh, 0:DK, 0:DK], m_shared)
                if state_v_first:
                    T.gemm(hd_shared, m_shared, h_fragment, transpose_B=True, clear_accum=False)
                else:
                    T.gemm(m_shared, hd_shared, h_fragment, clear_accum=False)
            if state_v_first:
                T.copy(
                    h_fragment,
                    cp_h0[
                        seq_start_idx + i_s + 1,
                        bh,
                        bv * block_DV : (bv + 1) * block_DV,
                        0:DK,
                    ],
                )
            else:
                T.copy(
                    h_fragment,
                    cp_h0[
                        seq_start_idx + i_s + 1,
                        bh,
                        0:DK,
                        bv * block_DV : (bv + 1) * block_DV,
                    ],
                )

    @T.macro
    def start_from_raw(
        raw_h0, slots, history, ht_buffer, mt_buffer, fallback_mask, seq_map_r2c, cp_h0
    ):
        with T.Kernel(T.ceildiv(DV, block_DV) * H * raw_batch_size, threads=128) as (bbhv,):
            bbh, bv = (
                bbhv // T.ceildiv(DV, block_DV),
                bbhv % T.ceildiv(DV, block_DV),
            )
            bb, bh = bbh // H, bbh % H

            seq_start_idx = seq_map_r2c[bb]
            seq_end_idx = seq_map_r2c[bb + 1]
            num_iters = seq_end_idx - seq_start_idx

            h_fragment = T.alloc_fragment((state_rows, state_cols), dtype=accum_dtype)
            # The loop never writes the partition a sequence starts on, and a
            # fragment-to-global T.copy before it is dropped — the fragment's
            # layout comes from how the loop consumes it. Hence a plain store.
            if state_v_first:
                T.copy(
                    raw_h0[
                        state_row(slots, bb, history if masked else None),
                        bh,
                        bv * block_DV : (bv + 1) * block_DV,
                        0:DK,
                    ],
                    h_fragment,
                )
                for iv, ik in T.Parallel(block_DV, DK):
                    cp_h0[seq_start_idx, bh, bv * block_DV + iv, ik] = raw_h0[
                        state_row(slots, bb, history if masked else None),
                        bh,
                        bv * block_DV + iv,
                        ik,
                    ]
            else:
                T.copy(
                    raw_h0[
                        state_row(slots, bb, history if masked else None),
                        bh,
                        0:DK,
                        bv * block_DV : (bv + 1) * block_DV,
                    ],
                    h_fragment,
                )
                for ik, iv in T.Parallel(DK, block_DV):
                    cp_h0[seq_start_idx, bh, ik, bv * block_DV + iv] = raw_h0[
                        state_row(slots, bb, history if masked else None),
                        bh,
                        ik,
                        bv * block_DV + iv,
                    ]

            kernel_body(
                bh,
                bv,
                seq_start_idx,
                num_iters,
                ht_buffer,
                mt_buffer,
                fallback_mask,
                cp_h0,
                h_fragment,
            )

    if use_raw_h0 and pooled:
        pool_type = state_pool_type((pool_size, H, *state_axes), res_dtype, slot_stride)

        @T.prim_func
        def correct_h0_kernel(
            raw_h0: pool_type,
            slots: T.Tensor([raw_batch_size], dtype="int32"),
            history: T.Tensor([raw_batch_size], "uint8" if masked else "int32"),
            ht_buffer: T.Tensor([cp_batch_size, H, DK, DV], dtype=buffer_dtype),
            mt_buffer: T.Tensor([cp_batch_size, H, DK, DK], dtype=buffer_dtype),
            fallback_mask: T.Tensor([cp_batch_size, H], dtype=mask_dtype),
            seq_map_r2c: T.Tensor([raw_batch_size + 1], dtype=seqlen_dtype),
            cp_h0: T.Tensor([cp_batch_size, H, *state_axes], dtype=res_dtype),
        ):
            start_from_raw(
                raw_h0, slots, history, ht_buffer, mt_buffer, fallback_mask, seq_map_r2c, cp_h0
            )

    elif use_raw_h0:

        @T.prim_func
        def correct_h0_kernel(
            raw_h0: T.Tensor([raw_batch_size, H, *state_axes], dtype=res_dtype),
            ht_buffer: T.Tensor([cp_batch_size, H, DK, DV], dtype=buffer_dtype),
            mt_buffer: T.Tensor([cp_batch_size, H, DK, DK], dtype=buffer_dtype),
            fallback_mask: T.Tensor([cp_batch_size, H], dtype=mask_dtype),
            seq_map_r2c: T.Tensor([raw_batch_size + 1], dtype=seqlen_dtype),
            cp_h0: T.Tensor([cp_batch_size, H, *state_axes], dtype=res_dtype),
        ):
            start_from_raw(
                raw_h0, None, None, ht_buffer, mt_buffer, fallback_mask, seq_map_r2c, cp_h0
            )

    else:

        @T.prim_func
        def correct_h0_kernel(
            ht_buffer: T.Tensor([cp_batch_size, H, DK, DV], dtype=buffer_dtype),
            mt_buffer: T.Tensor([cp_batch_size, H, DK, DK], dtype=buffer_dtype),
            fallback_mask: T.Tensor([cp_batch_size, H], dtype=mask_dtype),
            seq_map_r2c: T.Tensor([raw_batch_size + 1], dtype=seqlen_dtype),
            cp_h0: T.Tensor([cp_batch_size, H, *state_axes], dtype=res_dtype),
        ):
            with T.Kernel(T.ceildiv(DV, block_DV) * H * raw_batch_size, threads=128) as (bbhv,):
                bbh, bv = (
                    bbhv // T.ceildiv(DV, block_DV),
                    bbhv % T.ceildiv(DV, block_DV),
                )
                bb, bh = bbh // H, bbh % H

                seq_start_idx = seq_map_r2c[bb]
                seq_end_idx = seq_map_r2c[bb + 1]
                num_iters = seq_end_idx - seq_start_idx

                h_fragment = T.alloc_fragment((state_rows, state_cols), dtype=accum_dtype)
                T.clear(h_fragment)
                # See the raw_h0 branch.
                if state_v_first:
                    for iv, ik in T.Parallel(block_DV, DK):
                        cp_h0[seq_start_idx, bh, bv * block_DV + iv, ik] = 0.0
                else:
                    for ik, iv in T.Parallel(DK, block_DV):
                        cp_h0[seq_start_idx, bh, ik, bv * block_DV + iv] = 0.0

                kernel_body(
                    bh,
                    bv,
                    seq_start_idx,
                    num_iters,
                    ht_buffer,
                    mt_buffer,
                    fallback_mask,
                    cp_h0,
                    h_fragment,
                )

    return correct_h0_kernel


def correct_initial_states_program(
    heads,
    dim,
    res_dtype,
    buffer_dtype,
    seqlen_dtype,
    mask_dtype,
    use_raw_h0,
    state_v_first,
    pooled=False,
    slot_stride=0,
    masked: bool = False,
):
    """The program :func:`correct_initial_states` launches.

    *res_dtype* is the dtype of the raw initial state, or float32 without one. Under *pooled*
    each sequence's raw state is its slot of a state pool.
    """
    assert dim in (64, 128)
    return _build_correct_h0_kernel(
        H=heads,
        DK=dim,
        DV=dim,
        res_dtype=res_dtype,
        accum_dtype="float32",
        buffer_dtype=buffer_dtype,
        seqlen_dtype=seqlen_dtype,
        mask_dtype=mask_dtype,
        use_raw_h0=use_raw_h0,
        state_v_first=state_v_first,
        pooled=pooled,
        slot_stride=slot_stride,
        masked=masked,
    )


def correct_initial_states(
    program,
    raw_h0: torch.Tensor | None,  # [raw_batch_size, num_v_heads, k_head_dim, v_head_dim]
    ht_buffer: torch.Tensor,  # [cp_batch_size, num_v_heads, k_head_dim, v_head_dim]
    mt_buffer: torch.Tensor,  # [cp_batch_size, num_v_heads, k_head_dim, k_head_dim]
    fallback_mask: torch.Tensor,  # [cp_batch_size, num_v_heads]
    seq_map_r2c: torch.Tensor,  # [raw_batch_size + 1]
    state_v_first: bool = False,
    state_indices: torch.Tensor | None = None,  # [raw_batch_size], the slots of raw_h0
    history: torch.Tensor | None = None,
):
    cp_batch_size = fallback_mask.shape[0]
    _, num_heads, k_head_dim, v_head_dim = ht_buffer.shape
    assert k_head_dim == v_head_dim and k_head_dim in (64, 128)

    res_dtype = torch.float32 if raw_h0 is None else raw_h0.dtype
    state_axes = (v_head_dim, k_head_dim) if state_v_first else (k_head_dim, v_head_dim)
    cp_h0 = torch.empty(
        (cp_batch_size, num_heads, *state_axes),
        dtype=res_dtype,
        device=ht_buffer.device,
    )
    if raw_h0 is not None:
        slots = (
            ()
            if state_indices is None
            else (state_indices, state_indices if history is None else history.view(torch.uint8))
        )
        program(
            raw_h0,
            *slots,
            ht_buffer,
            mt_buffer,
            fallback_mask,
            seq_map_r2c,
            cp_h0,
        )
    else:
        program(
            ht_buffer,
            mt_buffer,
            fallback_mask,
            seq_map_r2c,
            cp_h0,
        )

    return cp_h0


@target_cache(maxsize=32)
@tilelang.jit(
    pass_configs={
        tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: True,
    },
    compile_flags=list(CUDA_BF16_COMPILE_FLAGS),
)
def _build_prepare_h_kernel(
    H,
    Hg,
    DK,
    DV,
    accum_dtype,
    qkva_dtype,
    g_dtype,
    b_dtype,
    seqlen_dtype,
    l2norm=False,
    beta_sigmoid=False,
    allow_neg_eigval=False,
    k_stride=None,
    v_stride=None,
    b_stride=None,
):
    chunk_size = CHUNK_SIZE
    num_stages = 2
    batch_size = T.dynamic("batch_size")
    num_tokens = T.dynamic("num_tokens")
    block_S = chunk_size
    # A build that does not normalize never reads this tensor, and the host hands it one
    # token so the allocation carries no cost.
    rnorm_tokens = num_tokens if l2norm else 1

    k_shape = (1, num_tokens, Hg, DK)
    v_shape = (1, num_tokens, H, DV)
    a_shape = (1, num_tokens, H, chunk_size)
    g_shape = (1, num_tokens, H)
    b_shape = (1, num_tokens, H)
    rnorm_shape = (1, rnorm_tokens, Hg)
    ht_shape = (batch_size, H, DK, DV)
    m_shape = (batch_size, H, DK, DK)

    @T.prim_func
    def prepare_h_kernel(
        k: token_tensor(k_shape, k_stride, qkva_dtype),
        v: token_tensor(v_shape, v_stride, qkva_dtype),
        a: T.Tensor(a_shape, dtype=qkva_dtype),
        g: T.Tensor(g_shape, dtype=g_dtype),
        b: token_tensor(b_shape, b_stride, b_dtype),
        k_rnorm: T.Tensor(rnorm_shape, dtype=accum_dtype),
        cu_seqlens: T.Tensor([batch_size + 1], dtype=seqlen_dtype),
        num_warmup_chunks: T.Tensor([batch_size, H], dtype=seqlen_dtype),
        ht: T.Tensor(ht_shape, dtype=qkva_dtype),
        mt: T.Tensor(m_shape, dtype=qkva_dtype),
    ):
        with T.Kernel(batch_size * H, threads=512) as (bbh,):
            bb, bh = bbh // H, bbh % H
            bhg = bh // (H // Hg)

            batch_idx = T.alloc_var("int32")
            seq_start_idx = T.alloc_var("int32")
            seq_end_idx = T.alloc_var("int32")

            batch_idx = 0
            seq_start_idx = cu_seqlens[bb]
            seq_end_idx = cu_seqlens[bb + 1]

            num_iters = T.alloc_var("int32")
            num_iters = num_warmup_chunks[bb, bh]

            # A bound value, not a local variable: TileLang lifts the warp groups' barriers out
            # of a branch on a local and splits the branch around them, and ptxas spills the
            # split loops. The value is taken before seq_start_idx moves to the warmup start.
            calc_mt = num_iters >= T.ceildiv(seq_end_idx - seq_start_idx, block_S)
            seq_start_idx = seq_end_idx - num_iters * block_S

            k_shared = T.alloc_shared((num_stages, block_S, DK), dtype=qkva_dtype)
            v_shared = T.alloc_shared((num_stages, block_S, DV), dtype=qkva_dtype)
            a_shared = T.alloc_shared((num_stages, block_S, block_S), dtype=qkva_dtype)
            g_shared = T.alloc_shared((num_stages, block_S), dtype=accum_dtype, scope="shared")
            b_shared = T.alloc_shared((num_stages, block_S), dtype=accum_dtype, scope="shared")
            h_shared = T.alloc_shared((DK, DV), dtype=qkva_dtype)
            x_shared = T.alloc_shared((block_S, DK), dtype=qkva_dtype)
            y_shared = T.alloc_shared((block_S, DV), dtype=qkva_dtype)
            m_shared_L = T.alloc_shared((DK, DK // 2), dtype=qkva_dtype)
            m_shared_R = T.alloc_shared((DK, DK // 2), dtype=qkva_dtype)
            z_shared_L = T.alloc_shared((block_S, DK // 2), dtype=qkva_dtype)
            z_shared_R = T.alloc_shared((block_S, DK // 2), dtype=qkva_dtype)
            g_rev_exp_shared = T.alloc_shared((block_S), dtype=accum_dtype, scope="shared")

            h_fragment = T.alloc_fragment((DK, DV), dtype=accum_dtype)
            x_fragment = T.alloc_fragment((block_S, DK), dtype=accum_dtype)
            y_fragment = T.alloc_fragment((block_S, DV), dtype=accum_dtype)
            m_fragment_L = T.alloc_fragment((DK, DK // 2), dtype=accum_dtype)
            m_fragment_R = T.alloc_fragment((DK, DK // 2), dtype=accum_dtype)
            z_fragment_L = T.alloc_fragment((block_S, DK // 2), dtype=accum_dtype)
            z_fragment_R = T.alloc_fragment((block_S, DK // 2), dtype=accum_dtype)
            if l2norm:
                k_rnorm_shared = T.alloc_shared(
                    (num_stages, block_S), dtype=accum_dtype, scope="shared"
                )

            g_last_local_S = T.alloc_local((1), dtype=accum_dtype)
            g_last_local_X = T.alloc_local((1), dtype=accum_dtype)
            g_last_local_Y = T.alloc_local((1), dtype=accum_dtype)
            g_prod_X = T.alloc_fragment((1), dtype=accum_dtype)
            g_prod_Y = T.alloc_fragment((1), dtype=accum_dtype)

            data_is_ready = T.alloc_barrier(arrive_count=[96] * num_stages)
            data_is_free = T.alloc_barrier(arrive_count=[384] * num_stages)

            bar_0 = T.alloc_barrier(arrive_count=416)
            bar_1 = T.alloc_barrier(arrive_count=256)
            bar_2 = T.alloc_barrier(arrive_count=384)
            bar_3 = T.alloc_barrier(arrive_count=128)

            T.use_swizzle(10)

            tx = T.get_thread_binding()

            PRODUCER_NREG = 24
            CONSUMER_S_NREG = 168
            CONSUMER_X_NREG = 160
            CONSUMER_Y_NREG = 160

            if tx < 128:
                T.set_max_nreg(CONSUMER_S_NREG, 1)

                T.clear(h_fragment)

                for i_s in T.serial(num_iters):
                    T.barrier_wait(data_is_ready[i_s % num_stages], (i_s // num_stages + 0) % 2)
                    T.barrier_arrive(bar_0)

                    T.barrier_wait(bar_0, i_s % 2)
                    T.copy(h_fragment, h_shared)
                    T.barrier_arrive(bar_1)

                    T.barrier_wait(bar_1, i_s % 2)
                    # S = g_last * S
                    g_last_local_S[0] = T.exp2(g_shared[i_s % num_stages, block_S - 1] * LOG2E)
                    for j_k, j_v in T.Parallel(DK, DV):
                        h_fragment[j_k, j_v] *= g_last_local_S[0]
                    T.barrier_arrive(bar_2)

                    T.barrier_wait(bar_2, i_s % 2)
                    # S += X^T @ Y
                    T.gemm(
                        x_shared,
                        y_shared,
                        h_fragment,
                        transpose_A=True,
                        clear_accum=False,
                    )
                    T.barrier_arrive(bar_3)

                    T.barrier_arrive(data_is_free[i_s % num_stages])

                T.copy(h_fragment, ht[bb, bh, 0:DK, 0:DV])

            elif tx < 256:
                T.set_max_nreg(CONSUMER_X_NREG, 1)

                if calc_mt:
                    for j_k, j_v in T.Parallel(DK, DK // 2):
                        if j_k == j_v + DK // 2:
                            m_fragment_R[j_k, j_v] = 1
                        else:
                            m_fragment_R[j_k, j_v] = 0
                    g_prod_X[0] = 0

                for i_s in T.serial(num_iters):
                    T.barrier_wait(data_is_ready[i_s % num_stages], (i_s // num_stages + 0) % 2)
                    if l2norm:
                        # The key enters ``A^T @ K`` on the contracted index, so the row
                        # scale cannot be folded into that product's result and the staged
                        # tile is normalized instead. The two products below read the same
                        # tile, so one pass serves all three. Every warp group waits on
                        # ``bar_0`` while this one runs, and this group arrives last.
                        for j_s, j_k in T.Parallel(block_S, DK):
                            k_shared[i_s % num_stages, j_s, j_k] = T.cast(
                                T.cast(k_shared[i_s % num_stages, j_s, j_k], accum_dtype)
                                * k_rnorm_shared[i_s % num_stages, j_s],
                                qkva_dtype,
                            )
                    T.barrier_arrive(bar_0)

                    T.barrier_wait(bar_0, i_s % 2)
                    # X = A^T @ K
                    T.gemm(
                        a_shared[i_s % num_stages, :, :],
                        k_shared[i_s % num_stages, :, :],
                        x_fragment,
                        transpose_A=True,
                        clear_accum=True,
                    )

                    # X = - b * X
                    for j_s, j_k in T.Parallel(block_S, DK):
                        x_fragment[j_s, j_k] *= -b_shared[i_s % num_stages, j_s]
                    T.copy(x_fragment, x_shared)
                    T.barrier_arrive(bar_2)

                    if calc_mt:
                        g_prod_X[0] += g_shared[i_s % num_stages, block_S - 1]
                        T.copy(m_fragment_R, m_shared_R)

                        T.barrier_wait(bar_3, i_s % 2)
                        # Z = K @ M
                        T.gemm(
                            k_shared[i_s % num_stages, :, :],
                            m_shared_R,
                            z_fragment_R,
                            clear_accum=True,
                        )
                        T.copy(z_fragment_R, z_shared_R)
                        # M += X^T @ Z
                        T.gemm(
                            x_shared,
                            z_shared_R,
                            m_fragment_R,
                            transpose_A=True,
                            clear_accum=False,
                        )

                    T.barrier_arrive(data_is_free[i_s % num_stages])

                if calc_mt:
                    g_last_local_X[0] = T.exp2(g_prod_X[0] * LOG2E)
                    for j_k, j_v in T.Parallel(DK, DK // 2):
                        m_fragment_R[j_k, j_v] *= g_last_local_X[0]
                    T.copy(m_fragment_R, mt[bb, bh, 0:DK, DK // 2 :])

            elif tx < 384:
                T.set_max_nreg(CONSUMER_Y_NREG, 1)

                if calc_mt:
                    for j_k, j_v in T.Parallel(DK, DK // 2):
                        if j_k == j_v:
                            m_fragment_L[j_k, j_v] = 1
                        else:
                            m_fragment_L[j_k, j_v] = 0
                    g_prod_Y[0] = 0

                for i_s in T.serial(num_iters):
                    T.barrier_wait(data_is_ready[i_s % num_stages], (i_s // num_stages + 0) % 2)
                    T.barrier_arrive(bar_0)

                    T.barrier_wait(bar_0, i_s % 2)
                    # Precompute g_last/g
                    g_last_local_Y[0] = g_shared[i_s % num_stages, block_S - 1]
                    for j_s in T.Parallel(block_S):
                        g_rev_exp_shared[j_s] = T.exp2(
                            (g_last_local_Y[0] - g_shared[i_s % num_stages, j_s]) * LOG2E
                        )
                    g_last_local_Y[0] = T.exp2(g_last_local_Y[0] * LOG2E)
                    T.barrier_arrive(bar_1)

                    T.barrier_wait(bar_1, i_s % 2)
                    # U = K @ S
                    T.gemm(
                        k_shared[i_s % num_stages, :, :],
                        h_shared,
                        y_fragment,
                        clear_accum=True,
                    )
                    # Y = g_last * U - g_last/g * V
                    for j_s, j_v in T.Parallel(block_S, DV):
                        y_fragment[j_s, j_v] *= g_last_local_Y[0]
                    for j_s, j_v in T.Parallel(block_S, DV):
                        y_fragment[j_s, j_v] -= (
                            v_shared[i_s % num_stages, j_s, j_v] * g_rev_exp_shared[j_s]
                        )
                    T.copy(y_fragment, y_shared)
                    T.barrier_arrive(bar_2)

                    if calc_mt:
                        g_prod_Y[0] += g_shared[i_s % num_stages, block_S - 1]
                        T.copy(m_fragment_L, m_shared_L)

                        T.barrier_wait(bar_3, i_s % 2)
                        # Z = K @ M
                        T.gemm(
                            k_shared[i_s % num_stages, :, :],
                            m_shared_L,
                            z_fragment_L,
                            clear_accum=True,
                        )
                        T.copy(z_fragment_L, z_shared_L)
                        # M += X^T @ Z
                        T.gemm(
                            x_shared,
                            z_shared_L,
                            m_fragment_L,
                            transpose_A=True,
                            clear_accum=False,
                        )

                    T.barrier_arrive(data_is_free[i_s % num_stages])

                if calc_mt:
                    g_last_local_Y[0] = T.exp2(g_prod_Y[0] * LOG2E)
                    for j_k, j_v in T.Parallel(DK, DK // 2):
                        m_fragment_L[j_k, j_v] *= g_last_local_Y[0]
                    T.copy(m_fragment_L, mt[bb, bh, 0:DK, : DK // 2])

            else:
                T.set_max_nreg(PRODUCER_NREG, 0)

                if tx < 384 + 32:
                    for i_s in T.serial(num_iters):
                        T.barrier_wait(data_is_free[i_s % num_stages], (i_s // num_stages + 1) % 2)
                        left = seq_start_idx + i_s * block_S
                        right = left + block_S

                        T.tma_copy(
                            k[batch_idx, left:right, bhg, 0:DK],
                            k_shared[i_s % num_stages, :, :],
                            barrier=data_is_ready[i_s % num_stages],
                        )

                        T.barrier_arrive(data_is_ready[i_s % num_stages])

                elif tx < 384 + 64:
                    for i_s in T.serial(num_iters):
                        T.barrier_wait(data_is_free[i_s % num_stages], (i_s // num_stages + 1) % 2)
                        left = seq_start_idx + i_s * block_S
                        right = left + block_S

                        T.tma_copy(
                            v[batch_idx, left:right, bh, 0:DV],
                            v_shared[i_s % num_stages, :, :],
                            barrier=data_is_ready[i_s % num_stages],
                        )
                        # Partition warmup visits only complete chunks, so A needs no mask.
                        T.tma_copy(
                            a[batch_idx, left:right, bh, 0:block_S],
                            a_shared[i_s % num_stages, :, :],
                            barrier=data_is_ready[i_s % num_stages],
                        )

                        T.barrier_arrive(data_is_ready[i_s % num_stages])

                elif tx < 384 + 96:
                    for i_s in T.serial(num_iters):
                        T.barrier_wait(data_is_free[i_s % num_stages], (i_s // num_stages + 1) % 2)
                        left = seq_start_idx + i_s * block_S
                        right = left + block_S

                        if right <= seq_end_idx:
                            for j_s in T.Parallel(block_S):
                                g_shared[i_s % num_stages, j_s] = g[batch_idx, left + j_s, bh]
                        else:
                            for j_s in T.Parallel(block_S):
                                if left + j_s < seq_end_idx:
                                    g_shared[i_s % num_stages, j_s] = g[batch_idx, left + j_s, bh]
                                else:
                                    g_shared[i_s % num_stages, j_s] = g[
                                        batch_idx, seq_end_idx - 1, bh
                                    ]
                        if right <= seq_end_idx:
                            for j_s in T.Parallel(block_S):
                                b_shared[i_s % num_stages, j_s] = step_size(
                                    b[batch_idx, left + j_s, bh], beta_sigmoid, allow_neg_eigval
                                )
                        else:
                            for j_s in T.Parallel(block_S):
                                if left + j_s < seq_end_idx:
                                    b_shared[i_s % num_stages, j_s] = step_size(
                                        b[batch_idx, left + j_s, bh],
                                        beta_sigmoid,
                                        allow_neg_eigval,
                                    )
                                else:
                                    b_shared[i_s % num_stages, j_s] = 0
                        if l2norm:
                            for j_s in T.Parallel(block_S):
                                k_rnorm_shared[i_s % num_stages, j_s] = k_rnorm[
                                    batch_idx, T.min(left + j_s, seq_end_idx - 1), bhg
                                ]

                        T.barrier_arrive(data_is_ready[i_s % num_stages])

                else:
                    for i_s in T.serial(num_iters):
                        T.barrier_arrive(bar_0)

                        T.barrier_wait(bar_0, i_s % 2)
                        T.barrier_wait(bar_1, i_s % 2)

    return prepare_h_kernel


def fused_gdr_h_program(
    heads,
    key_heads,
    dim,
    dtype,
    g_dtype,
    b_dtype,
    seqlen_dtype,
    *,
    l2norm=False,
    beta_sigmoid=False,
    allow_neg_eigval=False,
    k_stride=None,
    v_stride=None,
    b_stride=None,
):
    """The program :func:`fused_gdr_h` launches, over 64-token chunks of packed partitions.

    Each partition starts from zero after replaying its warmup chunks; *seqlen_dtype* is the
    offsets' dtype. *k_stride*, *v_stride* and *b_stride* are the elements between two tokens
    of ``k``, ``v`` and ``b``, each ``None`` where that tensor is packed.
    """
    assert dim in (64, 128)
    return _build_prepare_h_kernel(
        heads,
        key_heads,
        dim,
        dim,
        qkva_dtype=dtype,
        g_dtype=g_dtype,
        b_dtype=b_dtype,
        seqlen_dtype=seqlen_dtype,
        accum_dtype="float32",
        l2norm=l2norm,
        beta_sigmoid=beta_sigmoid,
        allow_neg_eigval=allow_neg_eigval,
        k_stride=k_stride,
        v_stride=v_stride,
        b_stride=b_stride,
    )


def fused_gdr_h(
    program,
    k: torch.Tensor,
    v: torch.Tensor,
    a: torch.Tensor,
    g: torch.Tensor,
    b: torch.Tensor,
    cu_seqlens: torch.LongTensor,
    num_warmup_chunks: torch.LongTensor,
    k_rnorm: torch.Tensor | None = None,
):
    """Launch *program*, which :func:`fused_gdr_h_program` built for these tensors."""
    batch_size, num_tokens, Hg, K = k.shape
    _, _, H, V = v.shape
    assert K == V and K in (64, 128)

    partitions = len(cu_seqlens) - 1
    final_state = torch.empty((partitions, H, K, V), dtype=k.dtype, device=k.device)
    final_correction = torch.empty((partitions, H, K, K), dtype=k.dtype, device=k.device)
    if k_rnorm is None:
        k_rnorm = torch.empty((batch_size, 1, Hg), dtype=torch.float32, device=k.device)
    program(k, v, a, g, b, k_rnorm, cu_seqlens, num_warmup_chunks, final_state, final_correction)
    return final_state, final_correction

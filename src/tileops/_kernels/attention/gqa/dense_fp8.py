from collections.abc import Callable

import tilelang
import tilelang.language as T
import torch

from tileops._csrc import csrc_include
from tileops._kernels.attention.call_spec import (
    ATTENTION_DTYPES,
    AttentionCall,
    GQADenseFwdInterface,
    check_head_groups,
)
from tileops._kernels.attention.fp8_fa3_layouts import (
    fa3_acc_fragment,
    fa3_qk_acc_column,
    fa3_qk_row_fragment,
)
from tileops._kernels.attention.gqa.dense_rope import make_dense_qk_rope_preprocessor
from tileops._kernels.attention.online_softmax import make_dense_sink_scale
from tileops._kernels.build_target import CUDA_BF16_COMPILE_FLAGS, target_cache
from tileops._kernels.constants import (
    LOG2E,
    TMA_DTYPE_UINT8,
    TMA_INTERLEAVE_NONE,
    TMA_L2_PROMOTION_128B,
    TMA_OOB_FILL_NONE,
    TMA_SWIZZLE_128B,
)
from tileops._kernels.kernel_base import CompiledProgram, Entry, Kernel

__all__ = ["GQADenseFP8Kernel"]


def make_online_softmax_with_score_scale(scale, accum_dtype, block_rows, block_cols):
    """Create an online softmax macro that fuses a positive score scale.

    ``scores_max`` stores the max of the actual scaled logits for the most
    recent tile, not the raw QK max. This keeps the rescale factor valid even
    when ``score_scale`` changes between KV tiles.
    """

    @T.macro
    def online_softmax(
        acc_s, scores_max, scores_max_prev, scores_scale, scores_sum, logsum, score_scale
    ):
        score_scale_softmax = score_scale * scale
        T.copy(scores_max, scores_max_prev)
        T.fill(scores_max, -T.infinity(accum_dtype))
        T.reduce_max(acc_s, scores_max, dim=1, clear=False)
        for i in T.Parallel(block_rows):
            scores_max[i] *= score_scale
        for i in T.Parallel(block_rows):
            scores_scale[i] = T.exp2(scores_max_prev[i] * scale - scores_max[i] * scale)
        for i, j in T.Parallel(block_rows, block_cols):
            acc_s[i, j] = T.exp2(acc_s[i, j] * score_scale_softmax - scores_max[i] * scale)
        T.reduce_sum(acc_s, scores_sum, dim=1)
        for i in T.Parallel(block_rows):
            logsum[i] = logsum[i] * scores_scale[i] + scores_sum[i]

    return online_softmax


@target_cache(maxsize=32)
def _gqa_fwd_fp8_bn224_tma_v_kernel(
    batch: int,
    heads: int,
    heads_kv: int,
    seq_len_q: int,
    seq_len_kv: int,
    dim: int,
    out_dtype: str,
    is_causal: bool,
    sm_scale: float,
    softcap: float,
    num_sms: int,
    overlap_softmax_pv: bool,
    has_sinks: bool = False,
) -> Callable:
    check_head_groups(heads, heads_kv)
    if is_causal and seq_len_q > seq_len_kv:
        raise ValueError("causal attention requires seq_len_q <= seq_len_kv")
    # Each K slot needs its own phase: sharing one release barrier would
    # prevent the producer from prefetching K(n + 1) while QK(n) runs.
    k_stages = 2 if overlap_softmax_pv else 1
    row_sum_helper = (
        "tileops::fp8_partial_row_sum_raw_acc_64x224<4>"
        if overlap_softmax_pv
        else "tileops::fp8_partial_row_sum_raw_acc_64x224"
    )
    block_m = 128
    half_m = block_m // 2
    groups = heads // heads_kv
    accum_dtype = "float"
    fp8_dtype = "float8_e4m3fn"
    attention_scale = sm_scale
    scale = sm_scale * LOG2E
    use_softcap = softcap > 0.0
    capped_softmax_scale = softcap * LOG2E
    lse_scale = capped_softmax_scale if use_softcap else scale
    defer_row_sum = use_softcap or is_causal or (seq_len_kv + 223) // 224 < 32
    causal_offset = seq_len_kv - seq_len_q

    @tilelang.jit(
        out_idx=[7],
        pass_configs={
            tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: True,
            tilelang.PassConfigKey.TL_DISABLE_THREAD_STORAGE_SYNC: True,
        },
        compile_flags=[
            *CUDA_BF16_COMPILE_FLAGS,
            "-DCUTE_SM90_EXTENDED_MMA_SHAPES_ENABLED",
            *csrc_include("fp8_gqa_helper.h"),
        ],
    )
    def func():
        sink_scale = make_dense_sink_scale(lse_scale, half_m)

        @T.macro
        def online_softmax_partial_sum(
            acc_s,
            scores_max,
            scores_max_prev,
            scores_scale,
            scores_sum,
            logsum,
            score_scale,
            keep_max,
        ):
            """Online softmax that adds each thread's partial row sums; the quad reduces them
            at finalization. ``keep_max`` keeps the running maximum from falling, for tiles
            the causal mask may leave without a key. A capped score arrives already capped."""
            T.copy(scores_max, scores_max_prev)
            T.fill(scores_max, -T.infinity(accum_dtype))
            T.reduce_max(acc_s, scores_max, dim=1, clear=False)
            if use_softcap:
                for i in T.Parallel(half_m):
                    scores_max[i] = T.max(scores_max[i], scores_max_prev[i])
                    scores_scale[i] = T.exp2(
                        (scores_max_prev[i] - scores_max[i])
                        * T.cast(capped_softmax_scale, accum_dtype)
                    )
                for i, j in T.Parallel(half_m, 224):
                    acc_s[i, j] = T.exp2(
                        (acc_s[i, j] - scores_max[i]) * T.cast(capped_softmax_scale, accum_dtype)
                    )
            else:
                score_scale_softmax = score_scale * scale
                if keep_max:
                    for i in T.Parallel(half_m):
                        scores_max[i] = T.max(scores_max[i] * score_scale, scores_max_prev[i])
                        scores_scale[i] = T.exp2(scores_max_prev[i] * scale - scores_max[i] * scale)
                else:
                    for i in T.Parallel(half_m):
                        scores_max[i] *= score_scale
                    for i in T.Parallel(half_m):
                        scores_scale[i] = T.exp2(scores_max_prev[i] * scale - scores_max[i] * scale)
                for i, j in T.Parallel(half_m, 224):
                    acc_s[i, j] = T.exp2(acc_s[i, j] * score_scale_softmax - scores_max[i] * scale)
            T.call_extern("handle", row_sum_helper, acc_s.data, scores_sum.data)
            for i in T.Parallel(half_m):
                logsum[i] = logsum[i] * scores_scale[i] + scores_sum[i]

        q_shape = (batch, seq_len_q, heads, dim)
        kv_shape = (batch, seq_len_kv, heads_kv, dim)
        descale_shape = (batch, heads_kv)
        # A long non-causal call reduces each tile's row sums across the quad. Every other
        # call adds lane partials and reduces them once, at finalization, so that the causal
        # boundary masking adds no quad reduction to a tile; every tile must then add
        # partials, as a tile below the diagonal adding the reduced sum would count it four
        # times.
        full_row_sum_softmax = (
            None
            if defer_row_sum
            else make_online_softmax_with_score_scale(scale, accum_dtype, half_m, 224)
        )
        pv_helper = (
            "tileops::fp8_pv_from_p_regs_fa3_raw_64x128x224"
            if overlap_softmax_pv
            else "tileops::fp8_pv_ptx_unit_begin_accumulate_fa3_raw_64x128x224"
        )
        has_q_tail = seq_len_q % block_m != 0
        has_kv_tail = seq_len_kv % 224 != 0
        use_out_of_place_v = is_causal or has_kv_tail
        v_transform_helper = (
            "tileops::fp8_transpose_v_128x224_fa3_src_ldsm_stsm<false>"
            if use_out_of_place_v
            else "tileops::fp8_transpose_v_128x224_fa3_src_ldsm_stsm<true>"
        )

        @T.macro
        def store_output_tile(o_shared, output, tile_b, row_start, tile_h):
            if not has_q_tail:
                T.call_extern(
                    "handle",
                    "tileops::fp8_fa3_o_smem_store_global_cute_64x128",
                    o_shared.access_ptr("r"),
                    T.address_of(output[tile_b, row_start, tile_h, 0]),
                    heads * dim,
                )
            else:
                if row_start + half_m <= seq_len_q:
                    T.call_extern(
                        "handle",
                        "tileops::fp8_fa3_o_smem_store_global_cute_64x128",
                        o_shared.access_ptr("r"),
                        T.address_of(output[tile_b, row_start, tile_h, 0]),
                        heads * dim,
                    )
                elif row_start < seq_len_q:
                    T.call_extern(
                        "handle",
                        "tileops::fp8_fa3_o_smem_store_global_cute_64x128_tail",
                        o_shared.access_ptr("r"),
                        T.address_of(output[tile_b, row_start, tile_h, 0]),
                        heads * dim,
                        seq_len_q - row_start,
                    )

        @T.macro
        def scores(acc_s, sm, smp, ss, ssum, ls, qk_descale, n_idx, row_base):
            if use_softcap:
                T.call_extern(
                    "handle",
                    "tileops::fp8_apply_softcap_raw_acc_64x224",
                    acc_s.data,
                    qk_descale * attention_scale / softcap,
                )
            if has_kv_tail and (n_idx + 1) * 224 > seq_len_kv:
                for i, j in T.Parallel(half_m, 224):
                    if n_idx * 224 + fa3_qk_acc_column(j) >= seq_len_kv:
                        acc_s[i, j] = -T.infinity(accum_dtype)
            if is_causal and (n_idx + 1) * 224 > causal_offset + row_base + 1:
                for i, j in T.Parallel(half_m, 224):
                    acc_s[i, j] = T.if_then_else(
                        n_idx * 224 + fa3_qk_acc_column(j) <= causal_offset + row_base + i,
                        acc_s[i, j],
                        -T.infinity(accum_dtype),
                    )
            if full_row_sum_softmax is not None:
                full_row_sum_softmax(acc_s, sm, smp, ss, ssum, ls, qk_descale)
            elif is_causal and not overlap_softmax_pv:
                # A tile wholly below the diagonal has a key in every row.
                if (n_idx + 1) * 224 <= causal_offset + row_base + 1:
                    online_softmax_partial_sum(acc_s, sm, smp, ss, ssum, ls, qk_descale, False)
                else:
                    online_softmax_partial_sum(acc_s, sm, smp, ss, ssum, ls, qk_descale, True)
            else:
                online_softmax_partial_sum(acc_s, sm, smp, ss, ssum, ls, qk_descale, is_causal)

        @T.macro
        def issue_qk(q_tile, k0, k1, acc_s, step):
            if step % 2 == 0:
                T.call_extern(
                    "handle",
                    "tileops::fp8_qk_cute_grouped_fa3_raw_64x224x128",
                    q_tile.access_ptr("r"),
                    k0.access_ptr("r"),
                    acc_s.data,
                )
            else:
                T.call_extern(
                    "handle",
                    "tileops::fp8_qk_cute_grouped_fa3_raw_64x224x128",
                    q_tile.access_ptr("r"),
                    k1.access_ptr("r"),
                    acc_s.data,
                )

        @T.macro
        def issue_pv(probabilities, v0, v1, acc_o, step):
            if step % 2 == 0:
                T.call_extern(
                    "handle",
                    pv_helper,
                    probabilities.data,
                    v0.access_ptr("r"),
                    acc_o.data,
                )
            else:
                T.call_extern(
                    "handle",
                    pv_helper,
                    probabilities.data,
                    v1.access_ptr("r"),
                    acc_o.data,
                )

        @T.macro
        def rescale_output(acc_o, scales, shared_scales, barrier_id):
            T.copy(scales, shared_scales)
            # One lane per quad publishes scales read by the whole warpgroup.
            T.sync_threads(barrier_id=barrier_id, arrive_count=128)
            T.call_extern(
                "handle",
                "tileops::fp8_fa3_raw_acc_rescale_keep_ptx_layout_64x128",
                acc_o.data,
                shared_scales.access_ptr("r"),
            )

        @T.macro
        def wait_v_full(v_full_0, v_full_1, step):
            if step % 2 == 0:
                T.barrier_wait(v_full_0, (step // 2) % 2)
            else:
                T.barrier_wait(v_full_1, (step // 2) % 2)

        @T.macro
        def release_v(v_empty_0, v_empty_1, step):
            if step % 2 == 0:
                T.barrier_arrive(v_empty_0)
            else:
                T.barrier_arrive(v_empty_1)

        @T.macro
        def wait_v_empty(v_empty_0, v_empty_1, step):
            """Wait until both consumers have released the V stage that ``step`` reuses."""
            if step >= 2:
                if step % 2 == 0:
                    T.barrier_wait(v_empty_0, (step // 2 - 1) % 2)
                else:
                    T.barrier_wait(v_empty_1, (step // 2 - 1) % 2)

        @T.macro
        def transform_v(
            v_vt_smem_0,
            v_vt_smem_1,
            v_tc_smem_0,
            v_tc_smem_1,
            v_raw_full,
            v_full_0,
            v_full_1,
            v_empty_0,
            v_empty_1,
            step,
        ):
            """Transpose the loaded V tile of ``step`` into its WGMMA operand and publish it."""
            wait_v_empty(v_empty_0, v_empty_1, step)
            if step % 2 == 0:
                T.barrier_wait(v_raw_full, step % 2)
                T.call_extern(
                    "handle",
                    v_transform_helper,
                    v_vt_smem_0.access_ptr("rw"),
                    v_tc_smem_0.access_ptr("w"),
                )
            else:
                T.barrier_wait(v_raw_full, step % 2)
                T.call_extern(
                    "handle",
                    v_transform_helper,
                    v_vt_smem_1.access_ptr("rw"),
                    v_tc_smem_1.access_ptr("w"),
                )
            if step % 2 == 0:
                T.barrier_arrive(v_full_0)
            else:
                T.barrier_arrive(v_full_1)

        @T.macro
        def consume(
            wg,
            q,
            k_descale,
            q_descale,
            v_descale,
            sinks,
            output,
            q_shared,
            o_shared,
            ss_shared,
            ls_shared,
            p_regs,
            acc_s,
            acc_o,
            sm,
            smp,
            ss,
            ssum,
            ls,
            k_smem_0,
            k_smem_1,
            v_tc_smem_0,
            v_tc_smem_1,
            k_full,
            k_empty,
            v_full_0,
            v_full_1,
            v_empty_0,
            v_empty_1,
            q_full,
            bx,
        ):
            """Compute warpgroup ``wg``: the 64 query rows ``64 wg`` onward of each tile. With
            ``overlap_softmax_pv`` the two groups pass the turn to issue between them."""
            my_bar = 8 + wg
            nxt_bar = 9 - wg
            row_offset = wg * half_m
            T.inc_max_nreg(240)
            gi_kc = T.alloc_var("int32", init=0)
            gi_vc = T.alloc_var("int32", init=0)
            gi_q = T.alloc_var("int32", init=0)
            if overlap_softmax_pv and wg == 1:
                T.named_barrier_arrive(nxt_bar, 256)
            for tile_b, tile_hkv, tile_m, tile_g in T.Persistent(
                [batch, heads_kv, T.ceildiv(seq_len_q, block_m), groups],
                wave_size=num_sms,
                index=bx,
                group_size=8,
            ):
                tile_h = tile_hkv * groups + tile_g
                head_kv = tile_hkv
                row_base = tile_m * block_m + row_offset
                if is_causal:
                    loop_range = T.ceildiv(
                        T.min(seq_len_kv, causal_offset + tile_m * block_m + block_m), 224
                    )
                else:
                    loop_range = T.ceildiv(seq_len_kv, 224)
                qk_descale = T.alloc_var(
                    accum_dtype,
                    init=q_descale[tile_b, head_kv] * k_descale[tile_b, head_kv],
                )
                value_descale = T.alloc_var(accum_dtype, init=v_descale[tile_b, head_kv])
                T.tma_copy(
                    q[tile_b, row_base : row_base + half_m, tile_h, :],
                    q_shared,
                    barrier=q_full,
                )
                T.barrier_arrive(q_full)
                T.barrier_wait(q_full, gi_q % 2)
                gi_q = gi_q + 1
                T.clear(acc_o)
                T.clear(ls)
                T.fill(sm, -T.infinity(accum_dtype))
                if overlap_softmax_pv:
                    T.sync_threads(my_bar, 256)
                    T.barrier_wait(k_full[gi_kc % k_stages], (gi_kc // k_stages) % 2)
                    issue_qk(q_shared, k_smem_0, k_smem_1, acc_s, gi_kc)
                    T.named_barrier_arrive(nxt_bar, 256)
                    T.wait_wgmma(0)
                    T.warpgroup_fence_operand(acc_s, num_regs=112)
                    T.barrier_arrive(k_empty[gi_kc % k_stages])
                    gi_kc = gi_kc + 1
                    scores(acc_s, sm, smp, ss, ssum, ls, qk_descale, 0, row_base)
                    rescale_output(acc_o, ss, ss_shared, 6 + wg)
                    T.call_extern(
                        "handle",
                        "tileops::fp8_acc_to_fa3_p_regs_64x224_no_cute",
                        acc_s.data,
                        p_regs.data,
                    )
                    for n_idx in T.serial(1, loop_range):
                        T.sync_threads(my_bar, 256)
                        T.barrier_wait(k_full[gi_kc % k_stages], (gi_kc // k_stages) % 2)
                        issue_qk(q_shared, k_smem_0, k_smem_1, acc_s, gi_kc)
                        wait_v_full(v_full_0, v_full_1, gi_vc)
                        issue_pv(p_regs, v_tc_smem_0, v_tc_smem_1, acc_o, gi_vc)
                        T.named_barrier_arrive(nxt_bar, 256)
                        T.wait_wgmma(1)
                        T.warpgroup_fence_operand(acc_s, num_regs=112)
                        T.barrier_arrive(k_empty[gi_kc % k_stages])
                        gi_kc = gi_kc + 1
                        scores(acc_s, sm, smp, ss, ssum, ls, qk_descale, n_idx, row_base)
                        T.wait_wgmma(0)
                        T.warpgroup_fence_operand(acc_o, num_regs=64)
                        T.call_extern("handle", "tileops::fp8_fence_p_regs_64x224", p_regs.data)
                        release_v(v_empty_0, v_empty_1, gi_vc)
                        gi_vc = gi_vc + 1
                        rescale_output(acc_o, ss, ss_shared, 6 + wg)
                        T.call_extern(
                            "handle",
                            "tileops::fp8_acc_to_fa3_p_regs_64x224_no_cute",
                            acc_s.data,
                            p_regs.data,
                        )
                else:
                    for n_idx in T.Pipelined(loop_range, num_stages=0):
                        T.barrier_wait(k_full[gi_kc % k_stages], (gi_kc // k_stages) % 2)
                        issue_qk(q_shared, k_smem_0, k_smem_1, acc_s, gi_kc)
                        if n_idx > 0:
                            T.wait_wgmma(1)
                            T.warpgroup_fence_operand(acc_o, num_regs=64)
                            release_v(v_empty_0, v_empty_1, gi_vc)
                            gi_vc = gi_vc + 1
                        T.wait_wgmma(0)
                        T.warpgroup_fence_operand(acc_s, num_regs=112)
                        T.barrier_arrive(k_empty[gi_kc % k_stages])
                        gi_kc = gi_kc + 1
                        scores(acc_s, sm, smp, ss, ssum, ls, qk_descale, n_idx, row_base)
                        rescale_output(acc_o, ss, ss_shared, 6 + wg)
                        wait_v_full(v_full_0, v_full_1, gi_vc)
                        issue_pv(acc_s, v_tc_smem_0, v_tc_smem_1, acc_o, gi_vc)
                if overlap_softmax_pv:
                    wait_v_full(v_full_0, v_full_1, gi_vc)
                    issue_pv(p_regs, v_tc_smem_0, v_tc_smem_1, acc_o, gi_vc)
                T.wait_wgmma(0)
                if overlap_softmax_pv:
                    T.call_extern("handle", "tileops::fp8_fence_p_regs_64x224", p_regs.data)
                T.warpgroup_fence_operand(acc_o, num_regs=64)
                release_v(v_empty_0, v_empty_1, gi_vc)
                gi_vc = gi_vc + 1
                if defer_row_sum:
                    for i in T.Parallel(half_m):
                        ls[i] = ls[i] + T.shfl_xor(ls[i], 1)
                        ls[i] = ls[i] + T.shfl_xor(ls[i], 2)
                if has_sinks:
                    sink_scale(ls, sm, sinks, ss, tile_h, 0, half_m)
                    rescale_output(acc_o, ss, ss_shared, 3 + wg)
                T.copy(ls, ls_shared)
                T.sync_threads(barrier_id=6 + wg, arrive_count=128)
                T.call_extern(
                    "handle",
                    "tileops::fp8_fa3_raw_acc_finalize_store_smem_cute_64x128",
                    acc_o.data,
                    ls_shared.access_ptr("r"),
                    value_descale,
                    o_shared.access_ptr("w"),
                )
                T.fence_proxy_async()
                T.sync_threads(barrier_id=3 + wg, arrive_count=128)
                store_output_tile(o_shared, output, tile_b, row_base, tile_h)
                if groups == 8 and defer_row_sum:
                    T.sync_threads(barrier_id=5, arrive_count=384)

        @T.prim_func
        def main(
            q: T.Tensor(q_shape, fp8_dtype),
            k: T.Tensor(kv_shape, fp8_dtype),
            v: T.Tensor(kv_shape, fp8_dtype),
            q_descale: T.Tensor(descale_shape, accum_dtype),
            k_descale: T.Tensor(descale_shape, accum_dtype),
            v_descale: T.Tensor(descale_shape, accum_dtype),
            sinks: T.Tensor(
                [heads] if has_sinks else q_shape, "float32" if has_sinks else fp8_dtype
            ),
            output: T.Tensor(q_shape, out_dtype),
        ) -> None:
            with T.Kernel(num_sms, 1, 1, threads=384) as (bx, _by, _bz):
                q_shared_1 = T.alloc_shared([half_m, dim], fp8_dtype)
                q_shared_2 = T.alloc_shared([half_m, dim], fp8_dtype)
                k_smem_0 = T.alloc_shared([224, dim], fp8_dtype)
                k_smem_1 = T.alloc_shared([224, dim], fp8_dtype)
                v_vt_smem_0 = T.alloc_shared([dim, 224], fp8_dtype)
                v_vt_smem_1 = T.alloc_shared([dim, 224], fp8_dtype)
                if use_out_of_place_v:
                    v_tc_smem_0 = T.alloc_shared([dim, 224], fp8_dtype)
                    v_tc_smem_1 = T.alloc_shared([dim, 224], fp8_dtype)
                else:
                    v_tc_smem_0 = v_vt_smem_0
                    v_tc_smem_1 = v_vt_smem_1
                o_shared_1 = T.alloc_shared([half_m, dim], out_dtype)
                o_shared_2 = T.alloc_shared([half_m, dim], out_dtype)
                ss_shared_1 = T.alloc_shared([half_m], accum_dtype)
                ss_shared_2 = T.alloc_shared([half_m], accum_dtype)
                ls_shared_1 = T.alloc_shared([half_m], accum_dtype)
                ls_shared_2 = T.alloc_shared([half_m], accum_dtype)
                p_regs_1 = T.alloc_local([28], "uint32") if overlap_softmax_pv else None
                acc_s_1 = T.alloc_fragment([half_m, 224], accum_dtype)
                acc_o_1 = T.alloc_fragment([half_m, dim], accum_dtype)
                sm_1 = T.alloc_fragment([half_m], accum_dtype)
                smp_1 = T.alloc_fragment([half_m], accum_dtype)
                ss_1 = T.alloc_fragment([half_m], accum_dtype)
                ssum_1 = T.alloc_fragment([half_m], accum_dtype)
                ls_1 = T.alloc_fragment([half_m], accum_dtype)
                p_regs_2 = T.alloc_local([28], "uint32") if overlap_softmax_pv else None
                acc_s_2 = T.alloc_fragment([half_m, 224], accum_dtype)
                acc_o_2 = T.alloc_fragment([half_m, dim], accum_dtype)
                sm_2 = T.alloc_fragment([half_m], accum_dtype)
                smp_2 = T.alloc_fragment([half_m], accum_dtype)
                ss_2 = T.alloc_fragment([half_m], accum_dtype)
                ssum_2 = T.alloc_fragment([half_m], accum_dtype)
                ls_2 = T.alloc_fragment([half_m], accum_dtype)
                k_full = T.alloc_barrier([128] * k_stages)
                k_empty = T.alloc_barrier([256] * k_stages)
                v_raw_full = T.alloc_barrier(arrive_count=128)
                v_full_0 = T.alloc_barrier(arrive_count=128)
                v_full_1 = T.alloc_barrier(arrive_count=128)
                v_empty_0 = T.alloc_barrier(arrive_count=256)
                v_empty_1 = T.alloc_barrier(arrive_count=256)
                q_full_1 = T.alloc_barrier(arrive_count=128)
                q_full_2 = T.alloc_barrier(arrive_count=128)
                T.annotate_layout(
                    {
                        q_shared_1: tilelang.layout.make_swizzled_layout(q_shared_1),
                        q_shared_2: tilelang.layout.make_swizzled_layout(q_shared_2),
                        k_smem_0: tilelang.layout.make_swizzled_layout(k_smem_0),
                        k_smem_1: tilelang.layout.make_swizzled_layout(k_smem_1),
                        acc_s_1: fa3_acc_fragment(224, 128),
                        acc_s_2: fa3_acc_fragment(224, 256),
                        sm_1: fa3_qk_row_fragment(128),
                        smp_1: fa3_qk_row_fragment(128),
                        ss_1: fa3_qk_row_fragment(128),
                        ssum_1: fa3_qk_row_fragment(128),
                        ls_1: fa3_qk_row_fragment(128),
                        sm_2: fa3_qk_row_fragment(256),
                        smp_2: fa3_qk_row_fragment(256),
                        ss_2: fa3_qk_row_fragment(256),
                        ssum_2: fa3_qk_row_fragment(256),
                        ls_2: fa3_qk_row_fragment(256),
                        acc_o_1: fa3_acc_fragment(dim, 128),
                        acc_o_2: fa3_acc_fragment(dim, 256),
                    }
                )
                T.sync_threads()
                tx = T.get_thread_binding()
                if tx < 128:
                    T.dec_max_nreg(24)
                    gi_kp = T.alloc_var("int32", init=0)
                    gi_vp = T.alloc_var("int32", init=0)
                    for tile_b, tile_hkv, tile_m, _tile_g in T.Persistent(
                        [batch, heads_kv, T.ceildiv(seq_len_q, block_m), groups],
                        wave_size=num_sms,
                        index=bx,
                        group_size=8,
                    ):
                        head_kv = tile_hkv
                        if is_causal:
                            loop_range = T.ceildiv(
                                T.min(seq_len_kv, causal_offset + (tile_m + 1) * block_m),
                                224,
                            )
                        else:
                            loop_range = T.ceildiv(seq_len_kv, 224)
                        for n_idx in T.Pipelined(loop_range, num_stages=0):
                            if n_idx > 0:
                                transform_v(
                                    v_vt_smem_0,
                                    v_vt_smem_1,
                                    v_tc_smem_0,
                                    v_tc_smem_1,
                                    v_raw_full,
                                    v_full_0,
                                    v_full_1,
                                    v_empty_0,
                                    v_empty_1,
                                    gi_vp,
                                )
                                gi_vp = gi_vp + 1
                            if overlap_softmax_pv and not use_out_of_place_v:
                                # Aliased V cannot be overwritten until the preceding PV completes.
                                wait_v_empty(v_empty_0, v_empty_1, gi_vp)
                            if tx == 0:
                                T.mbarrier_expect_tx(v_raw_full, dim * 224)
                                v_desc = T.create_tma_descriptor(
                                    TMA_DTYPE_UINT8,
                                    4,
                                    v.data,
                                    dim,
                                    heads_kv,
                                    seq_len_kv,
                                    batch,
                                    1,
                                    dim,
                                    heads_kv * dim,
                                    seq_len_kv * heads_kv * dim,
                                    dim,
                                    1,
                                    224,
                                    1,
                                    1,
                                    1,
                                    1,
                                    1,
                                    TMA_INTERLEAVE_NONE,
                                    TMA_SWIZZLE_128B,
                                    TMA_L2_PROMOTION_128B,
                                    TMA_OOB_FILL_NONE,
                                )
                                if gi_vp % 2 == 0:
                                    T.call_extern(
                                        "handle",
                                        "tileops::fp8_tma_load_4d_ptx",
                                        v_desc,
                                        v_raw_full[0],
                                        T.access_ptr(v_vt_smem_0, "w"),
                                        0,
                                        head_kv,
                                        n_idx * 224,
                                        tile_b,
                                    )
                                else:
                                    T.call_extern(
                                        "handle",
                                        "tileops::fp8_tma_load_4d_ptx",
                                        v_desc,
                                        v_raw_full[0],
                                        T.access_ptr(v_vt_smem_1, "w"),
                                        0,
                                        head_kv,
                                        n_idx * 224,
                                        tile_b,
                                    )
                            T.barrier_arrive(v_raw_full)
                            T.barrier_wait(k_empty[gi_kp % k_stages], (gi_kp // k_stages + 1) % 2)
                            if gi_kp % 2 == 0:
                                T.tma_copy(
                                    k[tile_b, n_idx * 224 : (n_idx + 1) * 224, head_kv, :],
                                    k_smem_0,
                                    barrier=k_full[gi_kp % k_stages],
                                )
                            else:
                                T.tma_copy(
                                    k[tile_b, n_idx * 224 : (n_idx + 1) * 224, head_kv, :],
                                    k_smem_1,
                                    barrier=k_full[gi_kp % k_stages],
                                )
                            T.barrier_arrive(k_full[gi_kp % k_stages])
                            gi_kp = gi_kp + 1
                        transform_v(
                            v_vt_smem_0,
                            v_vt_smem_1,
                            v_tc_smem_0,
                            v_tc_smem_1,
                            v_raw_full,
                            v_full_0,
                            v_full_1,
                            v_empty_0,
                            v_empty_1,
                            gi_vp,
                        )
                        gi_vp = gi_vp + 1
                        if groups == 8 and defer_row_sum:
                            T.sync_threads(barrier_id=5, arrive_count=384)
                elif tx < 256:
                    consume(
                        0,
                        q,
                        k_descale,
                        q_descale,
                        v_descale,
                        sinks,
                        output,
                        q_shared_1,
                        o_shared_1,
                        ss_shared_1,
                        ls_shared_1,
                        p_regs_1,
                        acc_s_1,
                        acc_o_1,
                        sm_1,
                        smp_1,
                        ss_1,
                        ssum_1,
                        ls_1,
                        k_smem_0,
                        k_smem_1,
                        v_tc_smem_0,
                        v_tc_smem_1,
                        k_full,
                        k_empty,
                        v_full_0,
                        v_full_1,
                        v_empty_0,
                        v_empty_1,
                        q_full_1,
                        bx,
                    )
                else:
                    consume(
                        1,
                        q,
                        k_descale,
                        q_descale,
                        v_descale,
                        sinks,
                        output,
                        q_shared_2,
                        o_shared_2,
                        ss_shared_2,
                        ls_shared_2,
                        p_regs_2,
                        acc_s_2,
                        acc_o_2,
                        sm_2,
                        smp_2,
                        ss_2,
                        ssum_2,
                        ls_2,
                        k_smem_0,
                        k_smem_1,
                        v_tc_smem_0,
                        v_tc_smem_1,
                        k_full,
                        k_empty,
                        v_full_0,
                        v_full_1,
                        v_empty_0,
                        v_empty_1,
                        q_full_2,
                        bx,
                    )

        return main

    return func


def validate_fa3_gqa_descales(
    q_descale: torch.Tensor,
    k_descale: torch.Tensor,
    v_descale: torch.Tensor,
    batch: int,
    heads_kv: int,
    device: torch.device,
) -> None:
    """Validate the direct FA3 ``[batch, heads_kv]`` descale contract."""
    expected_shape = (batch, heads_kv)
    for name, descale in (
        ("q_scale", q_descale),
        ("k_scale", k_descale),
        ("v_scale", v_descale),
    ):
        if tuple(descale.shape) != expected_shape:
            raise ValueError(
                f"{name} must have shape {expected_shape}, got {tuple(descale.shape)}."
            )
        if descale.dtype != torch.float32:
            raise ValueError(f"{name} must have dtype torch.float32, got {descale.dtype}.")
        if descale.device != device:
            raise ValueError(f"{name} must be on {device}, got {descale.device}.")
        if not descale.is_contiguous():
            raise ValueError(f"{name} must be contiguous.")


class GQADenseFP8Kernel(Kernel, GQADenseFwdInterface):
    """Native-FP8 Dense GQA main kernel using the BN224 schedule."""

    supported_archs: list[int] = [90]

    @classmethod
    def refusal(cls, call: AttentionCall) -> str | None:
        if call.return_lse:
            return "does not return the log-sum-exp"
        if not call.is_fp8:
            return "does not serve this call"
        return cls._limit_refusal(
            dim=call.dim,
            seq_len_q=call.max_seqlen_q,
            seq_len_kv=call.seqlen_kv,
            is_causal=call.is_causal,
            softcap=call.softcap,
            window=(call.window_size_left, call.window_size_right),
            fuse_rope=call.fuse_rope,
        )

    @staticmethod
    def _limit_refusal(
        *,
        dim: int,
        seq_len_q: int,
        seq_len_kv: int,
        is_causal: bool,
        softcap: float,
        window: tuple[int, int],
        fuse_rope: bool,
    ) -> str | None:
        """Why the program cannot build this shape; read by the region and the constructor,
        which a caller can reach directly."""
        if window != (-1, -1):
            return "does not serve sliding windows"
        if fuse_rope and seq_len_q == 1:
            return "does not serve RoPE with one query position"
        if not is_causal and seq_len_q != seq_len_kv:
            return "non-causal attention requires equal Q and KV lengths"
        if not is_causal and softcap != 0.0:
            return "does not serve a softcap without the causal mask"
        if dim != 128:
            return "requires head dimension 128"
        return None

    @classmethod
    def entry_for(cls, call: AttentionCall) -> Entry:
        """Compiles exact extents, so both sequence lengths are in the identity."""
        args = dict(
            batch=call.batch,
            heads=call.heads,
            heads_kv=call.heads_kv,
            seq_len_q=call.max_seqlen_q,
            seq_len_kv=call.seqlen_kv,
            dim=call.dim,
            is_causal=call.is_causal,
            window_size_left=call.window_size_left,
            window_size_right=call.window_size_right,
            dtype=call.dtype,
            sm_scale=call.sm_scale,
            softcap=call.softcap,
            has_sinks=call.has_sinks,
            **call.rope_args,
            device_index=call.device_index,
        )
        return tuple(args.values()), lambda: cls(**args)

    def __init__(
        self,
        batch: int,
        heads: int,
        heads_kv: int,
        seq_len_q: int,
        seq_len_kv: int,
        dim: int,
        is_causal: bool,
        window_size_left: int,
        window_size_right: int,
        dtype: torch.dtype,
        sm_scale: float | None = None,
        softcap: float = 0.0,
        *,
        fuse_rope: bool = False,
        max_position: int = 1,
        rotary_dim: int = 0,
        rope_layout: str = "neox",
        has_sinks: bool = False,
        device_index: int | None = None,
    ) -> None:
        super().__init__(device_index=device_index)
        self.has_sinks = has_sinks
        self.batch = batch
        self.heads = heads
        self.heads_kv = heads_kv
        self.seq_len_q = seq_len_q
        self.seq_len_kv = seq_len_kv
        self.dim = dim
        self.is_causal = is_causal
        self.window_size_left = window_size_left
        self.window_size_right = window_size_right
        self.dtype = dtype
        self.sm_scale = dim**-0.5 if sm_scale is None else sm_scale
        self.softcap = softcap
        self.fuse_rope = fuse_rope
        self._validate_spec()
        self.sm_count = self.build_target.sm_count
        self.rope = make_dense_qk_rope_preprocessor(
            fuse_rope=fuse_rope,
            batch=batch,
            heads=heads,
            heads_kv=heads_kv,
            seq_len_q=seq_len_q,
            seq_len_kv=seq_len_kv,
            dim=dim,
            max_position=max_position,
            rotary_dim=rotary_dim,
            rope_layout=rope_layout,
            dtype="float8_e4m3fn",
            rope_dtype=self.dtype_str,
        )
        self.init_config()

    def _validate_spec(self) -> None:
        check_head_groups(self.heads, self.heads_kv)
        if self.dtype not in ATTENTION_DTYPES:
            raise ValueError("native-FP8 Dense GQA outputs float16 or bfloat16")
        if self.is_causal and self.seq_len_q > self.seq_len_kv:
            raise ValueError("causal FP8 Dense GQA requires seq_len_q <= seq_len_kv")
        reason = self._limit_refusal(
            dim=self.dim,
            seq_len_q=self.seq_len_q,
            seq_len_kv=self.seq_len_kv,
            is_causal=self.is_causal,
            softcap=self.softcap,
            window=(self.window_size_left, self.window_size_right),
            fuse_rope=self.fuse_rope,
        )
        if reason is not None:
            raise ValueError(f"native-FP8 Dense GQA {reason}")

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        q_scale: torch.Tensor | None = None,
        k_scale: torch.Tensor | None = None,
        v_scale: torch.Tensor | None = None,
        rope_cos: torch.Tensor | None = None,
        rope_sin: torch.Tensor | None = None,
        sinks: torch.Tensor | None = None,
    ) -> torch.Tensor:
        self._require_devices(
            q=q,
            k=k,
            v=v,
            q_scale=q_scale,
            k_scale=k_scale,
            v_scale=v_scale,
            rope_cos=rope_cos,
            rope_sin=rope_sin,
        )
        fp8 = torch.float8_e4m3fn
        if q.dtype != fp8 or k.dtype != fp8 or v.dtype != fp8:
            raise ValueError("GQADenseFP8Kernel requires float8_e4m3fn q, k, and v")
        if q_scale is None or k_scale is None or v_scale is None:
            raise ValueError("GQADenseFP8Kernel requires q_scale, k_scale, and v_scale")
        validate_fa3_gqa_descales(
            q_scale,
            k_scale,
            v_scale,
            self.batch,
            self.heads_kv,
            q.device,
        )

        attention, rope = self.program(self._compile)
        if rope is not None:
            q, k = rope(q, k, rope_cos, rope_sin)
        elif rope_cos is not None or rope_sin is not None:
            raise ValueError("native-FP8 Dense GQA does not accept RoPE tables")
        return attention(q, k, v, q_scale, k_scale, v_scale, sinks if self.has_sinks else q)

    def _compile(self, cfg: dict) -> tuple:
        """The attention program, and the Q/K rotation ahead of it or ``None``."""
        num_tasks = self.batch * self.heads * ((self.seq_len_q + 127) // 128)
        num_waves = (num_tasks + self.sm_count - 1) // self.sm_count
        grid_size = (num_tasks + num_waves - 1) // num_waves
        # Long causal calls amortize the pipeline setup with one task per CTA.
        overlap_softmax_pv = self.is_causal and self.seq_len_kv >= 4096
        if overlap_softmax_pv:
            grid_size = num_tasks
        attention = _gqa_fwd_fp8_bn224_tma_v_kernel(
            self.batch,
            self.heads,
            self.heads_kv,
            self.seq_len_q,
            self.seq_len_kv,
            self.dim,
            self.dtype_str,
            self.is_causal,
            self.sm_scale,
            self.softcap,
            grid_size,
            overlap_softmax_pv,
            self.has_sinks,
        )()
        rope = self.rope.build() if self.rope is not None else None
        return CompiledProgram(attention), rope

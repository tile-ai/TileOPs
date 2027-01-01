"""Warp-specialized batch=1 paged GQA decode kernel (SM90), context-split.

``GQADecodePagedBs1Kernel`` cuts every page table into a power-of-two number of splits of
whole key tiles, at most one per table tile, up to 32.
"""

import tilelang
import tilelang.language as T
import torch

from tileops._kernels.build_target import target_cache
from tileops._kernels.constants import LOG2E
from tileops._kernels.kernel_base import Entry, Kernel
from tileops.contracts.attention import AttentionCall, GQAPagedFwdInterface
from tileops_nvidia_h200.attention._common import (
    batch1_decode,
    check_head_groups,
    nonpositive_scale_refusal,
    paged_decode_refusal,
)
from tileops_nvidia_h200.attention.gqa.decode_common import (
    COMPILE_FLAGS,
    RING_DEPTH,
    allocate_partials,
    make_gqa_decode_bs1_combine,
    make_gqa_decode_bs1_split,
)
from tileops_nvidia_h200.attention.gqa.paged_layout import kv_pool_type, kv_pool_views
from tileops_nvidia_h200.attention.mha.decode_paged import gqa_decode_paged_block_ns

__all__ = ["GQADecodePagedBs1Kernel"]


@target_cache(maxsize=32)
def _gqa_decode_paged_bs1_ctx_kernel(
    batch,
    heads,
    groups,
    seqlen_kv,
    dim,
    page_size,
    max_pages_per_req,
    sm_scale,
    dtype,
    page_rows,
    row_stride,
    head_stride,
):
    scale = sm_scale * LOG2E
    accum_dtype = "float"
    kv_group_num = heads // groups

    @tilelang.jit(
        out_idx=[-1],
        pass_configs={
            tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: True,
        },
        compile_flags=COMPILE_FLAGS,
    )
    def _func(block_M, block_N, ctx_splits, threads):
        shape_q = [batch, heads, dim]
        pool_rows = (seqlen_kv // page_size - 1) * page_rows + page_size
        shape_k = [pool_rows, groups, dim]
        shape_o = [batch, heads, dim]
        part_shape = [batch, heads, ctx_splits, dim]
        lse_shape = [batch, heads, ctx_splits]

        @T.macro
        def load_kv(K, V, block_table, bid, hid, base, k, Ks, Vs, ready):
            logical_block = base // block_N + k
            blocks_per_page = page_size // block_N
            page_idx = logical_block // blocks_per_page
            block_in_page = logical_block % blocks_per_page
            row = block_table[bid, page_idx] * page_rows + block_in_page * block_N
            T.tma_copy(
                K[row : row + block_N, hid, :],
                Ks[k % RING_DEPTH, :, :],
                barrier=ready[k % RING_DEPTH],
            )
            T.tma_copy(
                V[row : row + block_N, hid, :],
                Vs[k % RING_DEPTH, :, :],
                barrier=ready[k % RING_DEPTH],
            )

        split = make_gqa_decode_bs1_split(
            batch,
            groups,
            block_M,
            block_N,
            dim,
            dtype,
            scale,
            kv_group_num,
            ctx_splits,
            threads,
            accum_dtype,
            load_kv,
            paged=True,
        )
        combine = make_gqa_decode_bs1_combine(
            batch,
            heads,
            ctx_splits,
            dim,
            dtype,
            accum_dtype,
        )

        @T.prim_func
        def gqa_decode_paged_bs1_ctx(
            Q: T.Tensor(shape_q, dtype),
            K: kv_pool_type(shape_k, dtype, row_stride, head_stride),
            V: kv_pool_type(shape_k, dtype, row_stride, head_stride),
            real_seqlen_kv: T.Tensor([batch], T.int32),
            block_table: T.Tensor([batch, max_pages_per_req], T.int32),
            glse: T.Tensor(lse_shape, accum_dtype),
            Output_partial: T.Tensor(part_shape, accum_dtype),
            Output: T.Tensor(shape_o, dtype),
        ):
            split(Q, K, V, block_table, real_seqlen_kv, Q, Q, glse, Output_partial)
            combine(glse, Output_partial, Output)

        return gqa_decode_paged_bs1_ctx

    return _func


class GQADecodePagedBs1Kernel(Kernel, GQAPagedFwdInterface):
    """SM90 warp-specialized batch=1 paged GQA decode kernel.

    ``forward`` specializes from the static page-table capacity; the kernels consume
    live cache lengths on the device, including during CUDA Graph replay.
    """

    supported_archs: list[int] = [90]
    # The batch-1 shape, inside what the packed kernel also serves.
    preferred_over = frozenset({"gqa_paged_varlen_kernel"})

    @classmethod
    def refusal(cls, call) -> str | None:
        if call.max_seqlen_q != 1:
            return f"serves one query position, got {call.max_seqlen_q}"
        if (reason := paged_decode_refusal(call)) is not None:
            return reason
        if not batch1_decode(call, (torch.float16, torch.bfloat16), (128, 256)):
            return "serves the batch-1 decode region only"
        # The warp-specialized softmax reduces raw QK before applying the scale.
        # Zero needs scores cleared before masking; the general paged path does this.
        if (reason := nonpositive_scale_refusal(call)) is not None:
            return reason
        if cls.block_n_for_page_size(call.page_size, call.dim) is None:
            return f"no key tile covers page size {call.page_size}"
        return super().refusal(call)

    @staticmethod
    def block_n_for_page_size(page_size: int, dim: int) -> int | None:
        """Return a page-contained WGMMA N tile, or None when the fast path is unsafe.

        Past head dimension 128 the tile is 64 rows, which keeps the K and V rings in shared
        memory, so a page must hold whole 64-row tiles.
        """
        if dim > 128:
            return 64 if page_size % 64 == 0 else None
        try:
            block_n = gqa_decode_paged_block_ns(page_size)[0]
        except ValueError:
            return None
        if page_size == 64 or block_n == 128:
            return block_n
        return None

    @classmethod
    def entry_for(cls, call: AttentionCall) -> Entry:
        # The device index is in the identity: the kernel is compiled for its architecture.
        index = call.device_index
        args = (
            call.batch,
            call.heads,
            call.heads_kv,
            call.seqlen_kv,
            call.dim,
            call.page_size,
            call.max_pages_per_req,
            call.dtype,
        )
        return (*args, call.sm_scale, index), lambda: cls(
            *args, sm_scale=call.sm_scale, device_index=index
        )

    def __init__(
        self,
        batch,
        heads,
        heads_kv,
        seqlen_kv,
        dim,
        page_size,
        max_pages_per_req,
        dtype="float16",
        sm_scale: float | None = None,
        device_index: int | None = None,
    ):
        super().__init__(device_index=device_index)
        self.batch = batch
        self.heads = heads
        self.heads_kv = heads_kv
        self.seqlen_kv = seqlen_kv
        self.dim = dim
        self.page_size = page_size
        self.max_pages_per_req = max_pages_per_req
        self.dtype = dtype
        self.sm_scale = dim**-0.5 if sm_scale is None else sm_scale
        check_head_groups(self.heads, self.heads_kv)
        if self.seqlen_kv <= 0:
            raise ValueError("seqlen_kv must be positive")
        if self.page_size <= 0 or self.seqlen_kv % self.page_size != 0:
            raise ValueError("page_size must be positive and divide seqlen_kv")
        if self.max_pages_per_req <= 0:
            raise ValueError("max_pages_per_req must be positive")
        self.init_config()

    @property
    def default_config(self) -> dict:
        block_n = self.block_n_for_page_size(self.page_size, self.dim)
        if block_n is None:
            raise ValueError(
                f"no key tile covers page size {self.page_size} at head dim {self.dim}"
            )
        return {"block_M": 64, "block_N": block_n, "threads": 160}

    def _ctx_splits_for(self, capacity: int) -> int:
        """The most splits up to 32, a power of two as the combine's reductions take, that
        still give each split a key tile of a table of *capacity* keys. A call's live keys
        are shared out among the splits by whole tiles, so a split streams fewer tiles as the
        live length falls, and the splits a short call leaves empty only launch."""
        tiles = capacity // self.config["block_N"]
        return min(32, 1 << (tiles.bit_length() - 1))

    def forward(
        self,
        Q: torch.Tensor,
        K: torch.Tensor,
        V: torch.Tensor,
        real_seqlen_kv: torch.Tensor,
        block_table: torch.Tensor,
        cu_seqlens_q: torch.Tensor | None = None,
        q_scale: torch.Tensor | None = None,
        k_scale: torch.Tensor | None = None,
        v_scale: torch.Tensor | None = None,
        rope_cos: torch.Tensor | None = None,
        rope_sin: torch.Tensor | None = None,
        sinks: torch.Tensor | None = None,
    ):
        """``cu_seqlens_q`` is unread: every request of this region carries one query token."""
        Q = Q.contiguous()
        ctx_splits = self._ctx_splits_for(self.max_pages_per_req * self.page_size)
        glse, Output_partial = allocate_partials(Q, self.batch, self.heads, self.dim, ctx_splits)
        K, V, layout = kv_pool_views(K, V)
        program = self.program(self._compile, ctx_splits, *layout)
        return program(Q, K, V, real_seqlen_kv, block_table, glse, Output_partial)

    def _compile(
        self, cfg: dict, ctx_splits: int, page_rows: int, row_stride: int, head_stride: int
    ):
        """The context split for *cfg* over *ctx_splits* splits."""
        return _gqa_decode_paged_bs1_ctx_kernel(
            self.batch,
            self.heads,
            self.heads_kv,
            self.seqlen_kv,
            self.dim,
            self.page_size,
            self.max_pages_per_req,
            self.sm_scale,
            self.dtype_str,
            page_rows,
            row_stride,
            head_stride,
        )(cfg["block_M"], cfg["block_N"], ctx_splits, cfg["threads"])

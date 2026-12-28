"""The attention call specs and kernel interfaces.

``AttentionCall``'s properties are the region predicates more than one kernel class
reads. See docs/design/ops-design.md § Kernel selection.
"""

import dataclasses
from abc import abstractmethod
from typing import ClassVar

import torch

from tileops._kernels.call_spec import CallSpec
from tileops._kernels.kernel_base import KernelInterface

__all__ = [
    "ATTENTION_DTYPES",
    "AttentionCall",
    "BlockIndexPrepareCall",
    "BlockIndexPrepareFwdInterface",
    "DSADecodeCall",
    "DSAPagedCall",
    "DSAPagedFwdInterface",
    "FP8LightningIndexQueryCall",
    "FP8LightningIndexQueryFwdInterface",
    "FP8LightningIndexerCall",
    "FP8LightningIndexerFwdInterface",
    "GQABwdInterface",
    "GQADenseFwdInterface",
    "GQAPagedFwdInterface",
    "GQAPreprocessBwdInterface",
    "GQAVarlenFwdInterface",
    "GatedPoolCompressCall",
    "GatedPoolCompressFwdInterface",
    "MHAPagedDecodeFwdInterface",
    "MLABwdCall",
    "MLADecodeCall",
    "MLADecodeFwdInterface",
    "MLADenseBwdInterface",
    "MLAKVCacheWriteCall",
    "MLAKVCacheWriteFwdInterface",
    "MLAPagedCall",
    "MLAPagedFwdInterface",
    "MLAVarlenBwdInterface",
    "MLAVarlenCall",
    "MLAVarlenFwdInterface",
    "MergeAttentionStatesCall",
    "MergeAttentionStatesFwdInterface",
    "NSACall",
    "NSACompressedFwdInterface",
    "NSAFwdInterface",
    "NSATopKFwdInterface",
    "PagedKVCacheGatherCall",
    "PagedKVCacheGatherFwdInterface",
    "PagedKVCacheWriteCall",
    "PagedKVCacheWriteFwdInterface",
    "ReLUIndexScoresCall",
    "ReLUIndexScoresFwdInterface",
    "SparseMLADecodeFwdInterface",
    "TopKSelectCall",
    "TopKSelectFwdInterface",
    "check_head_groups",
]

ATTENTION_DTYPES = (torch.float16, torch.bfloat16)


def check_head_groups(heads: int, heads_kv: int) -> None:
    """Raise ``ValueError`` unless *heads* is a positive multiple of *heads_kv*."""
    if heads_kv <= 0 or heads % heads_kv != 0:
        raise ValueError(f"heads ({heads}) must be a positive multiple of heads_kv ({heads_kv})")


@dataclasses.dataclass(frozen=True)
class AttentionCall(CallSpec):
    """What one attention call is, as the op knows it.

    Assembled in ``forward`` from op state plus what only the call knows: the
    element type, whether packed ranges are provably uniform, whether the inputs are
    FP8. Mutable device metadata is read by kernels, never by this spec.
    """

    dtype: torch.dtype | None = None
    batch: int = 0
    heads: int = 0
    heads_kv: int = 0
    dim: int = 0
    max_seqlen_q: int = 0
    seqlen_kv: int = 0
    page_size: int = 0
    max_pages_per_req: int = 0
    is_causal: bool = False
    sm_scale: float | None = None
    softcap: float = 0.0
    window_size_left: int = -1
    window_size_right: int = -1
    is_fp8: bool = False
    is_uniform: bool = True
    # Every packed KV range is empty, so a TMA descriptor over K/V has no extent.
    empty_kv: bool = False
    has_sinks: bool = False
    cache_dtype: torch.dtype | None = None
    # The query's element type: ``dtype``, or FP8 for a query computed in a 16-bit ``dtype``.
    query_dtype: torch.dtype | None = None
    # An FP8 cache's scales are per request and KV head rather than one per tensor.
    per_request_kv_scale: bool = False
    fuse_rope: bool = False
    max_position: int | None = None
    rotary_dim: int | None = None
    rope_layout: str = "neox"
    # The call also returns each query row's natural-log log-sum-exp.
    return_lse: bool = False

    @property
    def rope_args(self) -> dict:
        """The fused-RoPE construction arguments the contiguous kernels take."""
        return {
            "fuse_rope": self.fuse_rope,
            "max_position": self.max_position if self.max_position is not None else 1,
            "rotary_dim": self.rotary_dim if self.rotary_dim is not None else 0,
            "rope_layout": self.rope_layout,
        }

    @property
    def contiguous_args(self) -> dict:
        """The construction arguments every contiguous kernel takes, its device included."""
        return {
            "batch": self.batch,
            "heads": self.heads,
            "heads_kv": self.heads_kv,
            "dim": self.dim,
            "dtype": self.dtype,
            "sm_scale": self.sm_scale,
            "softcap": self.softcap,
            "has_sinks": self.has_sinks,
            "device_index": self.device_index,
        }

    @property
    def paged_args(self) -> dict:
        """The construction arguments every paged GQA kernel takes, its device excluded."""
        return {
            "batch": self.batch,
            "heads": self.heads,
            "heads_kv": self.heads_kv,
            "dim": self.dim,
            "page_size": self.page_size,
            "max_pages_per_req": self.max_pages_per_req,
            "is_causal": self.is_causal,
            "dtype": self.dtype,
            "query_dtype": self.query_dtype or self.dtype,
            "per_request_kv_scale": self.per_request_kv_scale,
            "sm_scale": self.sm_scale,
            "softcap": self.softcap,
        }

    @property
    def whole_head_groups(self) -> bool:
        """Whether every KV head serves the same positive number of query heads."""
        return self.heads_kv > 0 and self.heads % self.heads_kv == 0

    @property
    def uses_sliding_window(self) -> bool:
        """Whether either window bound is set, which restricts what may serve the call."""
        return self.window_size_left != -1 or self.window_size_right != -1

    @property
    def dense_decode_region(self) -> bool:
        """The contiguous decode region: one query position, no window, not FP8."""
        return not self.is_fp8 and self.max_seqlen_q == 1 and not self.uses_sliding_window

    @property
    def dense_decode_program(self) -> str | None:
        """The SM90 decode program that serves this contiguous call: ``"split"`` (keys in
        32 parts), ``"batch1"`` or ``"ws"`` (warp-specialized); ``None`` where a prefill or the
        general decode program serves it.

        For one position, each program serves where its CTAs fill the SMs best; a unit is one
        batch entry, KV head and 64-row block of its group. ``"ws"`` does not fuse RoPE.
        """
        if self.is_fp8 or self.uses_sliding_window or self.arch != 90:
            return None
        if self.max_seqlen_q > 1:
            return "ws" if self.max_seqlen_q <= 64 and not self.fuse_rope else None
        if self.fuse_rope:
            if self.batch1_decode((torch.float16,), (128,)):
                return "batch1"
            return "split" if self.dim == 128 else None
        # The kernel module imports this one, so the split program's constants are read here.
        from tileops._kernels.attention.gqa.decode import GQADecodeSplitKernel

        head_block = GQADecodeSplitKernel.HEAD_BLOCK
        parts = GQADecodeSplitKernel.PARTS
        units = self.batch * self.heads_kv * -(-(self.heads // self.heads_kv) // head_block)
        tiles = -(-self.seqlen_kv // GQADecodeSplitKernel.KEY_TILE)
        if units * tiles <= self.sm_count and self.dim in (64, 128, 256):
            return "split"
        if self.dim == 128 and self.sm_count < 2 * units * parts <= 2 * self.sm_count:
            return "split"
        if self.batch == 1 and 2 * units * parts <= self.sm_count:
            return "batch1"
        return "ws"

    def batch1_decode(self, dtypes: tuple[torch.dtype, ...], dims: tuple[int, ...]) -> bool:
        """Whether this is a batch-1 call in one of *dtypes* at one of *dims*, unsoftcapped,
        with up to 64 query heads a KV head: the batch-1 kernels' shape at their dtypes and
        head dimensions."""
        if not (
            self.batch == 1 and self.dtype in dtypes and self.dim in dims and self.softcap == 0.0
        ):
            return False
        return self.whole_head_groups and 1 <= self.heads // self.heads_kv <= 64

    @property
    def paged_decode_refusal(self) -> str | None:
        """Why the paged-decode kernels cannot serve this call, or ``None`` when they can.

        They serve one query length shared by every request against a 16-bit cache of
        the query's dtype, with no window, RoPE or FP8.
        """
        if self.max_seqlen_q < 1 or not self.is_uniform:
            return "requires the same query length for every request"
        if self.dtype not in ATTENTION_DTYPES:
            return "requires float16 or bfloat16 Q"
        if self.cache_dtype != self.dtype:
            return "requires Q and KV to share a dtype"
        if self.is_fp8:
            return "does not serve FP8"
        if self.uses_sliding_window:
            return "does not serve sliding windows"
        if self.has_sinks:
            return "does not serve attention sinks"
        if self.fuse_rope:
            return "does not serve RoPE"
        return None

    @property
    def tensor_core_dim_refusal(self) -> str | None:
        """The contiguous prefill and windowed kernels step the head dimension by one MMA
        k-slice."""
        return None if self.dim % 16 == 0 else "requires head dimension a multiple of 16"

    @property
    def nonpositive_scale_refusal(self) -> str | None:
        """Why a kernel that needs a positive score scale cannot serve this call, or ``None``."""
        if self.sm_scale is not None and self.sm_scale <= 0.0:
            return f"requires a positive sm_scale, got {self.sm_scale}"
        return None


@dataclasses.dataclass(frozen=True)
class MLADecodeCall(CallSpec):
    """One Multi-Head Latent Attention (MLA) decode call: shapes and element type."""

    batch: int = 0
    heads: int = 0
    heads_kv: int = 0
    seqlen_kv: int = 0
    dim: int = 0
    pe_dim: int = 0
    dtype: torch.dtype | None = None


@dataclasses.dataclass(frozen=True)
class MLAPagedCall(CallSpec):
    """One paged Multi-Head Latent Attention (MLA) decode call, as the op knows it.

    The batch, the page pool and the block table's width are absent: a serving step changes
    them, so the kernel reads them from the tensors it is handed and one build serves every
    step of one model.
    """

    s_q: int = 0
    heads: int = 0
    dim: int = 0
    dim_v: int = 0
    page_size: int = 0
    is_causal: bool = True
    sm_scale: float | None = None
    dtype: torch.dtype | None = None
    cache_dtype: torch.dtype | None = None

    @property
    def rows(self) -> int:
        """Query rows of one request: ``s_q * heads``, row ``s * heads + h``."""
        return self.s_q * self.heads

    @property
    def quantized(self) -> bool:
        """Whether the cache stores FP8 E4M3 and the call passes its scale."""
        return self.cache_dtype == torch.float8_e4m3fn


@dataclasses.dataclass(frozen=True)
class DSADecodeCall(CallSpec):
    """One sparse MLA decode call: shapes, element type and the op's fixed params."""

    batch: int = 0
    seq_len: int = 0
    seq_len_kv: int = 0
    heads: int = 0
    dim: int = 0
    tail_dim: int = 0
    dtype: torch.dtype | None = None
    topk: int = 0
    kv_stride: int = 0
    q_start_index_s: int = 0
    kv_group: int = 1
    sm_scale: float | None = None
    is_causal: bool = True
    has_attn_sink: bool = False


@dataclasses.dataclass(frozen=True)
class DSAPagedCall(CallSpec):
    """One sparse Multi-head Latent Attention (MLA) decode call over a paged cache.

    ``cache_dtype`` ``uint8`` is the FP8 656-byte row; ``bfloat16`` rows hold ``dim`` value
    columns and ``dim_tail`` more key columns. The cache contents, the block table and the
    selected positions stay device data.
    """

    batch: int = 0
    seq_len: int = 0
    heads: int = 0
    topk: int = 0
    page_size: int = 0
    sm_scale: float | None = None
    dim: int = 512
    dim_tail: int = 64
    cache_dtype: torch.dtype | None = None
    has_attn_sink: bool = False


@dataclasses.dataclass(frozen=True)
class NSACall(CallSpec):
    """One Native Sparse Attention (NSA) call over a packed batch.

    ``batch`` requests hold ``c_seq_len`` tokens in all; ``chunk_num`` counts the compressed
    chunks and ``selected_blocks`` the blocks each token keeps. ``block_size``, ``scale`` and
    ``is_causal`` are the op's fixed params. Each NSA interface reads the fields it needs.
    """

    batch: int = 0
    c_seq_len: int = 0
    heads: int = 0
    heads_kv: int = 0
    dim: int = 0
    dim_v: int = 0
    chunk_num: int = 0
    selected_blocks: int = 0
    block_size: int = 0
    scale: float = 1.0
    is_causal: bool = True
    dtype: torch.dtype | None = None
    separate_keys: bool = False
    equal_qk_rows: bool = False


@dataclasses.dataclass(frozen=True)
class MLAVarlenCall(CallSpec):
    """What one packed-varlen MLA prefill call is, as the op knows it.

    Packed totals are absent: the kernel reads them from the tensors it is
    handed, so one built kernel serves every packing of these head shapes.
    """

    batch: int = 0
    heads: int = 0
    dim_nope: int = 0
    dim_pe: int = 0
    dim_v: int = 0
    is_causal: bool = True
    sm_scale: float | None = None
    dtype: torch.dtype | None = None


@dataclasses.dataclass(frozen=True)
class MLABwdCall(CallSpec):
    """What one MLA prefill backward call is, as the op knows it.

    The latent is decompressed: every head has its own ``dim_qk``-wide query and key and its
    own ``dim_v``-wide value. ``seqlen_q`` and ``seqlen_kv`` are the lengths of a fixed-length
    call; a packed-varlen call leaves them ``0``, and the kernel reads the packing from the
    tensors it is handed, so one built kernel serves every packing of these head shapes.
    """

    batch: int = 0
    heads: int = 0
    dim_qk: int = 0
    dim_v: int = 0
    seqlen_q: int = 0
    seqlen_kv: int = 0
    is_causal: bool = True
    sm_scale: float | None = None
    dtype: torch.dtype | None = None


class GQADenseFwdInterface(KernelInterface):
    """Grouped-Query Attention (GQA) over dense Q, K and V."""

    request = AttentionCall

    @abstractmethod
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
        """Attend each query row to the keys the call's mask and window admit.

        Every tensor is contiguous on ``call.device``, and nothing is written in place.
        Q, K and V are in ``call.dtype``, or ``float8_e4m3fn`` when ``call.is_fp8``.

        Args:
            q: ``(batch, max_seqlen_q, heads, dim)``.
            k: ``(batch, seqlen_kv, heads_kv, dim)``.
            v: ``(batch, seqlen_kv, heads_kv, dim)``.
            q_scale: ``float32`` ``(batch, heads_kv)``, passed exactly when ``call.is_fp8``.
            k_scale: The same, for ``k``.
            v_scale: The same, for ``v``.
            rope_cos: ``(max_position, rotary_dim / 2)`` in ``call.dtype``, passed exactly
                when ``call.fuse_rope``.
            rope_sin: The same layout, passed exactly when ``rope_cos`` is.
            sinks: Optional ``float32`` ``(heads,)`` zero-value logits.

        Returns:
            A new ``(batch, max_seqlen_q, heads, dim)`` output in ``call.dtype``; with
            ``call.return_lse``, the pair of it and its ``float32``
            ``(batch, heads, max_seqlen_q)`` natural-log log-sum-exp, ``-inf`` for a row
            that sees no key.
        """


class GQAVarlenFwdInterface(KernelInterface):
    """Grouped-Query Attention (GQA) over packed variable-length requests."""

    request = AttentionCall

    @abstractmethod
    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        cu_seqlens_q: torch.Tensor,
        cu_seqlens_kv: torch.Tensor,
        q_scale: torch.Tensor | None = None,
        k_scale: torch.Tensor | None = None,
        v_scale: torch.Tensor | None = None,
        rope_cos: torch.Tensor | None = None,
        rope_sin: torch.Tensor | None = None,
        sinks: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Attend each request's queries to its own keys; nothing is written in place.

        Every tensor is contiguous on ``call.device``; Q, K and V are in ``call.dtype``.

        Args:
            q: ``(total_q, heads, dim)``, requests back to back.
            k: ``(total_kv, heads_kv, dim)``.
            v: ``(total_kv, heads_kv, dim)``.
            cu_seqlens_q: ``int32`` ``(batch + 1,)`` request boundaries in ``q``.
            cu_seqlens_kv: ``int32`` ``(batch + 1,)`` request boundaries in ``k`` and ``v``.
            q_scale: FP8 scale, passed exactly when ``call.is_fp8``; so are the other two.
            k_scale: The same, for ``k``.
            v_scale: The same, for ``v``.
            rope_cos: RoPE table, passed exactly when ``call.fuse_rope``.
            rope_sin: The same, passed exactly when ``rope_cos`` is.
            sinks: Optional float32 ``(heads,)`` logits adding denominator-only mass.

        Returns:
            A new ``(total_q, heads, dim)`` output in ``call.dtype``.
        """


class GQAPagedFwdInterface(KernelInterface):
    """Grouped-Query Attention (GQA) of packed queries over a paged KV pool it only reads."""

    request = AttentionCall

    @abstractmethod
    def forward(
        self,
        q: torch.Tensor,
        k_pool: torch.Tensor,
        v_pool: torch.Tensor,
        cache_seqlens: torch.Tensor,
        page_table: torch.Tensor,
        cu_seqlens_q: torch.Tensor | None = None,
        q_scale: torch.Tensor | None = None,
        k_scale: torch.Tensor | None = None,
        v_scale: torch.Tensor | None = None,
        rope_cos: torch.Tensor | None = None,
        rope_sin: torch.Tensor | None = None,
        sinks: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Attend each request's queries, aligned to the end of its cache.

        All tensors are read-only and on ``call.device``. The query and both cache
        tensors retain the caller's layout. All other inputs are contiguous.

        Args:
            q: ``(total_q, heads, dim)`` in ``call.query_dtype``, requests back to back.
            k_pool: ``(num_pages, page_size, heads_kv, dim)`` in ``call.cache_dtype``,
                where ``num_pages * page_size == call.seqlen_kv``.
            v_pool: The same shape and dtype, for the values.
            cache_seqlens: ``int32`` ``(batch,)``, each cache's length, its queries included.
            page_table: ``int32`` ``(batch, max_pages_per_req)`` pool page of each logical page.
            cu_seqlens_q: ``int32`` ``(batch + 1,)`` request boundaries in *q*. An
                implementation serving ``call.is_uniform`` only reads the lengths from
                ``call.max_seqlen_q`` instead.
            q_scale: float32 ``(batch, heads_kv)`` dequantization scale of an FP8 query,
                present exactly when the query is FP8.
            k_scale: float32 dequantization scale of an FP8 cache, ``(1,)`` per tensor or
                ``(batch, heads_kv)`` per request and KV head; present exactly when the cache
                is FP8.
            v_scale: The same, for the values.
            rope_cos: ``(max_position, rotary_dim / 2)`` in ``call.dtype``, present
                exactly when ``call.fuse_rope``. Query positions are cache length minus
                query length plus the query index; key positions are logical cache indices.
                RoPE rotates the dequantized query and keys.
            rope_sin: The same layout as *rope_cos*. Cached keys are never rewritten.
            sinks: Optional float32 ``(heads,)`` logits contributing only to the denominator.

        Returns:
            A new output shaped like *q*, in ``call.dtype``.
        """


class MHAPagedDecodeFwdInterface(KernelInterface):
    """Multi-Head Attention (MHA) of BSHD queries over a paged KV pool it only reads."""

    request = AttentionCall

    @abstractmethod
    def forward(
        self,
        q: torch.Tensor,
        k_pool: torch.Tensor,
        v_pool: torch.Tensor,
        real_seqlen_kv: torch.Tensor,
        block_table: torch.Tensor,
    ) -> torch.Tensor:
        """Attend each request's queries, aligned to the end of its cache.

        Every tensor is contiguous on ``call.device``, and nothing is written in place.

        Args:
            q: ``(batch, max_seqlen_q, heads, dim)`` in ``call.dtype``.
            k_pool: ``(seqlen_kv, heads, dim)`` in ``call.cache_dtype``, ``page_size`` rows a
                page.
            v_pool: The same layout, for the values.
            real_seqlen_kv: ``int32`` ``(batch,)``, each cache's length.
            block_table: ``int32`` ``(batch, max_pages_per_req)`` pool page of each logical page.

        Returns:
            A new output shaped like *q*, in ``call.dtype``.
        """


class GQAPreprocessBwdInterface(KernelInterface):
    """The row statistics a grouped-query attention backward consumes."""

    request = AttentionCall

    @abstractmethod
    def forward(
        self,
        o: torch.Tensor,
        do: torch.Tensor,
        lse: torch.Tensor,
        with_dq_accum: bool = True,
        launch_dependents: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """Return ``delta = rowsum(o * do) * sm_scale``, the base-2 ``lse`` and a zeroed
        ``dq`` accumulator.

        *o* and *do* are ``(batch, max_seqlen_q, heads, dim)``, contiguous in ``call.dtype`` on
        ``call.device``; nothing is written in place. ``sm_scale`` is ``call.sm_scale``, or
        ``dim ** -0.5`` when it is ``None``.

        Args:
            o: The forward output.
            do: Its gradient.
            lse: ``float32`` ``(batch, heads, max_seqlen_q)``, the forward's natural-log
                log-sum-exp; ``-inf`` marks a row that saw no key.
            with_dq_accum: Whether to return the accumulator; the op passes the backward's
                ``not owns_dq_accum``.
            launch_dependents: Whether a backward launched as a programmatic dependent may
                start before this kernel finishes; the op passes the backward's
                ``waits_for_preprocess``.

        Returns:
            New ``float32`` ``(delta, lse_log2, dq_accum)``. ``delta`` and ``lse_log2`` are
            ``(batch, heads, max_seqlen_q)``; ``lse_log2`` is ``lse * log2(e)``, ``+inf`` where
            ``lse`` is ``-inf``. ``dq_accum`` is zero-filled with as many elements as *o*, or
            ``None`` without ``with_dq_accum``.
        """


class GQABwdInterface(KernelInterface):
    """Grouped-Query Attention (GQA) backward from the saved log-sum-exp."""

    request = AttentionCall
    # The implementation adds dQ into a zeroed accumulator of its own, so the op passes
    # ``dq_accum=None``.
    owns_dq_accum: ClassVar[bool] = False
    # The implementation launches as a programmatic dependent of the preprocess and waits
    # for it on the device before reading ``delta``.
    waits_for_preprocess: ClassVar[bool] = False

    @abstractmethod
    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        do: torch.Tensor,
        lse: torch.Tensor,
        delta: torch.Tensor,
        dq_accum: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return the gradients of *q*, *k* and *v*; ``dq_accum`` is written in place.

        Every tensor is on ``call.device``, and ``do`` is contiguous.

        Args:
            q: ``(batch, max_seqlen_q, heads, dim)`` in ``call.dtype``.
            k: ``(batch, max_seqlen_q, heads_kv, dim)`` in ``call.dtype``.
            v: The same, for the values.
            do: Shaped like *q*.
            lse: ``float32`` ``(batch, heads, max_seqlen_q)``, the base-2 log-sum-exp
                ``GQAPreprocessBwdInterface`` returned second.
            delta: What ``GQAPreprocessBwdInterface`` returned first.
            dq_accum: What it returned third; this call accumulates into it, in its own order.
                ``None`` when ``owns_dq_accum``.

        Returns:
            New ``(dq, dk, dv)`` shaped like *q*, *k* and *v*, in ``call.dtype``.
        """


class MLAPagedFwdInterface(KernelInterface):
    """Multi-Head Latent Attention (MLA) decode over a paged latent cache, absorbed form."""

    request = MLAPagedCall

    @abstractmethod
    def forward(
        self,
        q: torch.Tensor,
        kv_cache: torch.Tensor,
        block_table: torch.Tensor,
        cache_seqlens: torch.Tensor,
        kv_scale: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Attend each request's query rows to its cache; nothing is written in place.

        Row ``s * call.heads + h`` of request ``b`` is query token ``s`` of head ``h``,
        at position ``cache_seqlens[b] - call.s_q + s``. Its keys are the request's first
        ``cache_seqlens[b]`` cache rows, whole (``call.dim`` wide), and its values their
        first ``call.dim_v`` columns. With ``call.is_causal`` a row sees the keys at or
        before its position; otherwise every key of its request. A cache row past
        ``cache_seqlens[b]`` is never read into a result, whatever it holds.

        Args:
            q: ``(batch, call.s_q, call.heads, call.dim)`` in ``call.dtype``, contiguous.
            kv_cache: ``(pages, call.page_size, call.dim)`` in ``call.cache_dtype``,
                contiguous; key ``n`` of request ``b`` is row
                ``n % call.page_size`` of page ``block_table[b, n // call.page_size]``.
            block_table: ``int32`` ``(batch, width)``, contiguous.
            cache_seqlens: ``int32`` ``(batch,)``, each in ``[call.s_q, width *
                call.page_size]``.
            kv_scale: ``float32`` ``(1,)``, the cache's dequantization scale, present
                exactly when ``call.quantized``.

        Returns:
            ``o`` ``(batch, call.s_q, call.heads, call.dim_v)`` in ``call.dtype`` and
            ``lse`` ``(batch, call.heads, call.s_q)`` float32, the natural-log
            log-sum-exp of each row's scaled scores.
        """


class MLADecodeFwdInterface(KernelInterface):
    """Multi-Head Latent Attention (MLA) decode of one query position against a cache."""

    request = MLADecodeCall

    @abstractmethod
    def forward(
        self, q: torch.Tensor, q_pe: torch.Tensor, k: torch.Tensor, k_pe: torch.Tensor
    ) -> torch.Tensor:
        """Attend each query head to the cache; nothing is written in place.

        Every tensor is contiguous in ``call.dtype`` on ``call.device``.

        Args:
            q: ``(batch, heads, dim)``.
            q_pe: ``(batch, heads, pe_dim)`` positional part.
            k: ``(batch, seqlen_kv, heads_kv, dim)``, also the values.
            k_pe: ``(batch, seqlen_kv, heads_kv, pe_dim)``.

        Returns:
            A new ``(batch, heads, dim)`` output.
        """


class MLAVarlenFwdInterface(KernelInterface):
    """MLA prefill over packed requests, after the latent is decompressed."""

    request = MLAVarlenCall

    @abstractmethod
    def forward(
        self,
        q: torch.Tensor,
        k_nope: torch.Tensor,
        k_pe: torch.Tensor,
        v: torch.Tensor,
        cu_seqlens: torch.Tensor,
    ) -> "tuple[torch.Tensor, torch.Tensor]":
        """Attend each query row to the keys its own request's mask admits.

        The key of head ``h`` is ``k_nope[:, h]`` followed by ``k_pe``, which is
        one row per token and shared by every head. Queries and keys are the
        same tokens, so ``cu_seqlens`` describes both and the causal mask sits
        on the diagonal.

        Every tensor is contiguous on ``call.device``, and nothing is written in
        place.

        Args:
            q: ``(total_tokens, heads, dim_nope + dim_pe)``.
            k_nope: ``(total_tokens, heads, dim_nope)``.
            k_pe: ``(total_tokens, dim_pe)``.
            v: ``(total_tokens, heads, dim_v)``.
            cu_seqlens: ``(batch + 1)`` packed request offsets.

        Returns:
            A new ``(total_tokens, heads, dim_v)`` output in ``call.dtype``, and
            its float32 ``(heads, total_tokens)`` natural-log log-sum-exp, ``-inf`` for
            a row that sees no key.
        """


class MLADenseBwdInterface(KernelInterface):
    """MLA prefill backward over fixed-length requests, from the saved log-sum-exp."""

    request = MLABwdCall

    @abstractmethod
    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        o: torch.Tensor,
        do: torch.Tensor,
        lse: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return the gradients of *q*, *k* and *v*; nothing is written in place.

        Query ``i`` sits at key position ``i + seqlen_kv - seqlen_q``; with
        ``call.is_causal`` it sees the keys at or before that position, otherwise every key.
        A query that sees no key has ``lse`` ``-inf`` and a zero gradient. The scores are
        scaled by ``call.sm_scale``, or ``dim_qk ** -0.5`` when it is ``None``.

        Every tensor is contiguous on ``call.device``; all but *lse* are in ``call.dtype``.

        Args:
            q: ``(batch, seqlen_q, heads, dim_qk)``.
            k: ``(batch, seqlen_kv, heads, dim_qk)``.
            v: ``(batch, seqlen_kv, heads, dim_v)``.
            o: ``(batch, seqlen_q, heads, dim_v)``, the forward output.
            do: Shaped like *o*, the gradient of the loss with respect to *o*.
            lse: ``float32`` ``(batch, heads, seqlen_q)``, the forward's natural-log
                log-sum-exp of each query row's scaled scores.

        Returns:
            New ``(dq, dk, dv)`` shaped like *q*, *k* and *v*, in ``call.dtype``.
        """


class MLAVarlenBwdInterface(KernelInterface):
    """MLA prefill backward over packed requests, from the saved log-sum-exp."""

    request = MLABwdCall

    @abstractmethod
    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        o: torch.Tensor,
        do: torch.Tensor,
        lse: torch.Tensor,
        cu_seqlens_q: torch.Tensor,
        cu_seqlens_kv: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return the gradients of *q*, *k* and *v*; nothing is written in place.

        Each request attends only to its own keys. Its query ``i`` sits at key position
        ``i + kv_len - q_len``; with ``call.is_causal`` it sees the keys at or before that
        position, otherwise every key of its request. A query that sees no key has ``lse``
        ``-inf`` and a zero gradient, and a key that no query sees has a zero gradient. The
        scores are scaled by ``call.sm_scale``, or ``dim_qk ** -0.5`` when it is ``None``.

        Every tensor is contiguous on ``call.device``; *q*, *k*, *v*, *o* and *do* are in
        ``call.dtype``.

        Args:
            q: ``(total_q, heads, dim_qk)``, requests back to back.
            k: ``(total_kv, heads, dim_qk)``.
            v: ``(total_kv, heads, dim_v)``.
            o: ``(total_q, heads, dim_v)``, the forward output.
            do: Shaped like *o*, the gradient of the loss with respect to *o*.
            lse: ``float32`` ``(heads, total_q)``, the forward's natural-log log-sum-exp of
                each query row's scaled scores.
            cu_seqlens_q: ``int32`` ``(batch + 1,)`` request boundaries in *q*.
            cu_seqlens_kv: ``int32`` ``(batch + 1,)`` request boundaries in *k* and *v*.

        Returns:
            New ``(dq, dk, dv)`` shaped like *q*, *k* and *v*, in ``call.dtype``.
        """


class SparseMLADecodeFwdInterface(KernelInterface):
    """Sparse MLA decode: each query attends to the ``call.topk`` cache rows it indexes."""

    request = DSADecodeCall

    @abstractmethod
    def forward(
        self,
        q: torch.Tensor,
        kv: torch.Tensor,
        indices: torch.Tensor,
        attn_sink: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Attend each query row to its selected rows; nothing is written in place.

        Every tensor is contiguous on ``call.device``; *q* and *kv* are in ``call.dtype``.

        Args:
            q: ``(batch, seq_len, heads, dim + tail_dim)``.
            kv: ``(batch, seq_len_kv, kv_group, dim + tail_dim)``, the first ``dim`` columns
                also the values.
            indices: ``int32`` ``(batch, seq_len, kv_group, topk)``; ``seq_len_kv`` pads, and
                -1 when ``call.is_causal`` is false.
            attn_sink: ``float32`` ``(heads,)`` logits that join each head's softmax
                denominator, passed exactly when ``call.has_attn_sink``.

        Returns:
            A new ``(batch, seq_len, heads, dim)`` output.
        """


class DSAPagedFwdInterface(KernelInterface):
    """Sparse MLA decode: each query row attends to the cache rows its positions resolve to."""

    request = DSAPagedCall

    @abstractmethod
    def forward(
        self,
        q: torch.Tensor,
        kv_cache: torch.Tensor,
        block_table: torch.Tensor,
        cache_seqlens: torch.Tensor,
        indices: torch.Tensor,
        attn_sink: torch.Tensor | None = None,
    ) -> "tuple[torch.Tensor, torch.Tensor]":
        """Attend each query row to its selected positions; nothing is written in place.

        Every tensor is contiguous on ``call.device``.

        Args:
            q: ``bfloat16`` ``(batch, seq_len, heads, dim + dim_tail)``.
            kv_cache: ``(num_pages, page_size, 656)`` ``uint8`` FP8 latent rows, or
                ``(num_pages, page_size, dim + dim_tail)`` ``bfloat16`` rows.
            block_table: ``int32`` ``(batch, table_width)`` physical page of each page slot.
            cache_seqlens: ``int32`` ``(batch,)``; a position at or past it is dead.
            indices: ``int32`` ``(batch, seq_len, topk)`` positions; -1 is dead.
            attn_sink: ``float32`` ``(heads,)`` logits that join each head's softmax
                denominator, passed exactly when ``call.has_attn_sink``.

        Returns:
            A new ``(batch, seq_len, heads, dim)`` output and its float32
            ``(batch, heads, seq_len)`` natural-log sum of exponentials.
        """


class NSATopKFwdInterface(KernelInterface):
    """Native Sparse Attention (NSA) block selection with FLA's importance scores."""

    request = NSACall

    @abstractmethod
    def forward(
        self,
        q: torch.Tensor,
        k_cmp: torch.Tensor,
        offsets: torch.Tensor,
        chunk_offsets: torch.Tensor,
        token_indices: torch.Tensor,
    ) -> torch.Tensor:
        """Pick the blocks each token attends to; nothing is written in place.

        Every tensor is on ``call.device``; integer inputs are ``int32``.

        Args:
            q: ``(c_seq_len, heads, dim)`` in ``call.dtype``.
            k_cmp: ``(chunk_num, heads_kv, dim)`` compressed keys.
            offsets: ``(batch + 1,)`` request boundaries.
            chunk_offsets: ``(batch + 1,)`` each request's first chunk.
            token_indices: ``(c_seq_len, 2)`` request id and in-request position.

        Returns:
            New ``int32`` ``(c_seq_len, heads_kv, selected_blocks)`` block ids.
        """


class NSAFwdInterface(KernelInterface):
    """NSA attention of each token to the blocks selected for it."""

    request = NSACall

    @abstractmethod
    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        block_indices: torch.Tensor,
        block_counts: torch.Tensor,
        offsets: torch.Tensor,
        token_indices: torch.Tensor,
        offsets_k: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Attend each token to its selected blocks; nothing is written in place.

        Every tensor is contiguous on ``call.device``; integer inputs are ``int32``.

        Args:
            q: ``(c_seq_len, heads, dim)`` in ``call.dtype``.
            k: ``(c_seq_len, heads_kv, dim)``, or one row per key with ``offsets_k``.
            v: The same, for the values.
            block_indices: ``(c_seq_len, heads_kv, selected_blocks)``.
            block_counts: ``(c_seq_len, heads_kv)`` valid entries of ``block_indices``.
            offsets: ``(batch + 1,)`` request boundaries.
            token_indices: ``(c_seq_len, 2)`` request id and in-request position.
            offsets_k: ``(batch + 1,)`` key boundaries, passed exactly when
                ``call.separate_keys``; each request's queries are its last keys.

        Returns:
            A new ``(c_seq_len, heads, dim)`` output in ``call.dtype``.
        """


class NSACompressedFwdInterface(KernelInterface):
    """NSA attention of each token to its request's compressed chunks."""

    request = NSACall

    @abstractmethod
    def forward(
        self,
        q: torch.Tensor,
        k_cmp: torch.Tensor,
        v_cmp: torch.Tensor,
        offsets: torch.Tensor,
        chunk_offsets: torch.Tensor,
        token_indices: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Attend each token to the closed chunks before it; nothing is written in place.

        Every tensor is on ``call.device``; integer inputs are ``int32``.

        Args:
            q: ``(c_seq_len, heads, dim)`` in ``call.dtype``.
            k_cmp: ``(chunk_num, heads_kv, dim)``.
            v_cmp: ``(chunk_num, heads_kv, dim_v)``.
            offsets: ``(batch + 1,)`` request boundaries.
            chunk_offsets: ``(batch + 1,)`` each request's first chunk.
            token_indices: ``(c_seq_len, 2)`` request id and in-request position.

        Returns:
            New ``o`` ``(c_seq_len, heads, dim_v)`` in ``call.dtype`` and ``lse``
            ``(heads, c_seq_len)`` float32, the natural-log log-sum-exp of the scaled scores;
            a token with no closed chunk has a zero ``o`` and ``lse`` ``-inf``.
        """


@dataclasses.dataclass(frozen=True)
class MergeAttentionStatesCall(CallSpec):
    """Value width, dtype and LSE base; the flattened token/head count stays dynamic."""

    dim: int = 0
    dtype: torch.dtype | None = None
    lse_base: str = "e"


class MergeAttentionStatesFwdInterface(KernelInterface):
    """Merge two read-only states over disjoint key sets using LSE in base call.lse_base."""

    request = MergeAttentionStatesCall

    @abstractmethod
    def forward(self, v_a, s_a, v_b, s_b) -> tuple[torch.Tensor, torch.Tensor]:
        """Merge tensors on call.device, without modifying inputs.

        Args:
            v_a: First normalized values [tokens, heads, dim], call.dtype.
            s_a: First LSE in base call.lse_base [tokens, heads], float32; -inf means empty.
            v_b: Second normalized values, same layout and dtype as v_a.
            s_b: Second LSE, same layout, dtype and base as s_a.

        Returns:
            New (v [tokens, heads, dim], s [tokens, heads]) in the input dtypes. Both
            empty yields v=0, s=-inf; an empty state's values are ignored.
        """


@dataclasses.dataclass(frozen=True)
class PagedKVCacheWriteCall(CallSpec):
    """The cache geometry and dtypes of one write.

    The token count is a dynamic extent of the tensors, so one build serves every decode step.
    """

    heads_kv: int = 0
    dim: int = 0
    num_pages: int = 0
    page_size: int = 0
    dtype: torch.dtype | None = None
    cache_dtype: torch.dtype | None = None

    @property
    def row_width(self) -> int:
        """Elements in one token's K or V row: ``heads_kv * dim``."""
        return self.heads_kv * self.dim

    @property
    def physical_tokens(self) -> int:
        """Rows in the page pool: ``num_pages * page_size``."""
        return self.num_pages * self.page_size

    @property
    def quantized(self) -> bool:
        """Whether the cache stores FP8 E4M3 and the call passes the scales."""
        return self.cache_dtype == torch.float8_e4m3fn


class PagedKVCacheWriteFwdInterface(KernelInterface):
    """Scatter each token's K and V rows into the page-pool row its slot names."""

    request = PagedKVCacheWriteCall

    @abstractmethod
    def forward(
        self,
        k: torch.Tensor,
        v: torch.Tensor,
        k_pages: torch.Tensor,
        v_pages: torch.Tensor,
        slot_mapping: torch.Tensor,
        k_scale: torch.Tensor | None = None,
        v_scale: torch.Tensor | None = None,
    ) -> None:
        """Write the rows of the tokens whose slot is not ``-1``; returns no tensor.

        ``slot_mapping[n]`` is ``page * call.page_size + offset``, an index into the page
        pool flattened to ``call.physical_tokens`` rows; a negative slot skips that token.
        The caller owes distinct non-negative slots. A slot at or past
        ``call.physical_tokens`` writes nothing. Every row the call names is written in
        place and nothing else is: a row no token names keeps whatever it held.

        Args:
            k: ``(tokens, call.heads_kv, call.dim)`` in ``call.dtype`` on ``call.device``,
                of any layout. The row count is dynamic; a call of no tokens writes nothing.
            v: The same rows of values.
            k_pages: ``(call.num_pages, call.page_size, call.heads_kv, call.dim)`` in
                ``call.cache_dtype``, contiguous, written in place. Of the tokens with a
                slot, it stores ``k / k_scale`` rounded to nearest, ties to even, with saturation
                when ``call.quantized``, and ``k`` unchanged otherwise.
            v_pages: The same page pool, holding ``v`` under ``v_scale``.
            slot_mapping: ``int64`` ``(tokens,)``, the flattened row each token writes.
            k_scale: ``float32`` ``(1,)`` divisor of the stored keys, present exactly when
                ``call.quantized``. A non-positive value is the caller's error.
            v_scale: The same divisor for the stored values.

        Returns:
            ``None``; the two page pools are mutated and no other tensor is touched.
        """


@dataclasses.dataclass(frozen=True)
class MLAKVCacheWriteCall(CallSpec):
    """The latent cache geometry, dtypes and RoPE form of one write.

    The token count is a dynamic extent of the tensors, so one build serves every decode step.
    """

    latent_dim: int = 0
    rope_dim: int = 0
    num_pages: int = 0
    page_size: int = 0
    dtype: torch.dtype | None = None
    cache_dtype: torch.dtype | None = None
    fuse_rope: bool = False
    rope_layout: str = "neox"
    cos_sin_dtype: torch.dtype | None = None
    max_position: int = 0

    @property
    def row_width(self) -> int:
        """Elements in one cache row: ``latent_dim + rope_dim``."""
        return self.latent_dim + self.rope_dim

    @property
    def physical_tokens(self) -> int:
        """Rows in the cache: ``num_pages * page_size``."""
        return self.num_pages * self.page_size

    @property
    def quantized(self) -> bool:
        """Whether the cache stores FP8 E4M3 and the call passes the scale."""
        return self.cache_dtype == torch.float8_e4m3fn


class MLAKVCacheWriteFwdInterface(KernelInterface):
    """Write each token's ``kv_c`` concatenated with its ``k_pe`` into the cache row its slot names."""

    request = MLAKVCacheWriteCall

    @abstractmethod
    def forward(
        self,
        kv_c: torch.Tensor,
        k_pe: torch.Tensor,
        kv_cache: torch.Tensor,
        slot_mapping: torch.Tensor,
        scale: torch.Tensor | None = None,
        positions: torch.Tensor | None = None,
        cos_sin_cache: torch.Tensor | None = None,
    ) -> None:
        """Write the rows of the tokens whose slot is not ``-1``; returns no tensor.

        ``slot_mapping[n]`` is ``page * call.page_size + offset``, an index into the cache
        flattened to ``call.physical_tokens`` rows; a negative slot skips that token. The
        caller owes distinct non-negative slots inside the cache; the op does not check them.
        Every row the call names is written in place and nothing else is.

        Args:
            kv_c: ``(tokens, call.latent_dim)`` in ``call.dtype`` on ``call.device``,
                contiguous. The row count is dynamic; a call of no tokens writes nothing.
            k_pe: ``(tokens, call.rope_dim)`` in ``call.dtype``, contiguous, never modified.
            kv_cache: ``(call.num_pages, call.page_size, call.row_width)`` in
                ``call.cache_dtype``, contiguous, written in place. A named row holds
                ``kv_c`` followed by ``k_pe``, the latter rotated when ``call.fuse_rope``:
                each pair is rotated in float32 and rounded once to ``call.dtype``. With
                ``call.quantized`` every value is then divided by ``scale`` and cast to
                E4M3FN, rounding to nearest even and saturating finite overflow and
                infinities; NaN stays NaN.
            slot_mapping: ``int64`` ``(tokens,)``, the flattened row each token writes.
            scale: ``float32`` ``(1,)`` divisor of the stored values, present exactly when
                ``call.quantized``. A value that is not a positive normal float is the
                caller's error.
            positions: ``int64`` ``(tokens,)``, the ``cos_sin_cache`` row each token's
                ``k_pe`` rotates by, present exactly when ``call.fuse_rope``.
            cos_sin_cache: ``(call.max_position, call.rope_dim)`` in ``call.cos_sin_dtype``:
                the cosines of a row's ``rope_dim / 2`` angles, then their sines. Pair ``i``
                is ``(k_pe[i], k_pe[i + rope_dim / 2])`` for ``call.rope_layout == "neox"``
                and ``(k_pe[2i], k_pe[2i + 1])`` for ``"interleaved"``.

        Returns:
            ``None``; the cache is mutated and no other tensor is touched.
        """


@dataclasses.dataclass(frozen=True)
class ReLUIndexScoresCall(CallSpec):
    """Unquantized rectified head scores over one key head."""

    batch: int = 0
    queries: int = 0
    heads: int = 0
    dim: int = 0
    keys: int = 0
    weighted: bool = False


class ReLUIndexScoresFwdInterface(KernelInterface):
    """BF16 dot products accumulated in FP32, rectified and summed across heads."""

    request = ReLUIndexScoresCall

    @abstractmethod
    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        starts: torch.Tensor,
        ends: torch.Tensor,
        head_weights: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Return fresh FP32 [B, S, N] scores; inputs are read-only and contiguous.

        All tensors are on call.device. q is BF16 [B, S, H, D], k BF16 [B, N, D],
        starts/ends int32 [B, S]. For each key inside [starts[b,s], ends[b,s]),
        sum relu(dot(q[b,s,h], k[b,n])) over h, each term times head_weights[b,s,h],
        FP32 [B, S, H], exactly when call.weighted. Every other slot is -inf, including
        all slots of an empty or inverted window. B/S/H/D/N are respectively the
        call's batch/queries/heads/dim/keys. No input is mutated or aliased.
        """


@dataclasses.dataclass(frozen=True)
class FP8LightningIndexerCall(CallSpec):
    """One lightning-indexer call over FP8 index keys."""

    batch: int = 0
    seq_len: int = 0
    heads: int = 0
    index_dim: int = 0
    seq_len_kv: int = 0
    kv_group: int = 0
    clean_logits: bool = True
    check_scale_sign: bool = True


class FP8LightningIndexerFwdInterface(KernelInterface):
    """Lightning-indexer logits over FP8 index keys."""

    request = FP8LightningIndexerCall

    @abstractmethod
    def forward(
        self,
        IndexQ: torch.Tensor,
        IndexK: torch.Tensor,
        IndexKScale: torch.Tensor,
        Weights: torch.Tensor,
        CuSeqLenKS: torch.Tensor,
        CuSeqLenKE: torch.Tensor,
    ) -> torch.Tensor:
        """Score each key inside its query's window; nothing is written in place.

        The logit of query ``s`` and key ``t`` of group ``g`` sums ``Weights[s, h]`` times
        ``relu((IndexQ[s, h] . IndexK[t, g]) * IndexKScale[t, g])`` over the heads of group
        ``g``. Where ``call.clean_logits``, a key outside ``[CuSeqLenKS[s], CuSeqLenKE[s])``
        is set to negative infinity; otherwise its slot holds whatever the scan left.
        Nothing is written in place, and the output aliases no input.

        Every tensor is on ``call.device``, contiguous and row-major in the axis order
        given.

        Args:
            IndexQ: ``float8_e4m3fn``
                ``(call.batch, call.seq_len, call.heads, call.index_dim)``.
            IndexK: ``float8_e4m3fn``
                ``(call.batch, call.seq_len_kv, call.kv_group, call.index_dim)``.
            IndexKScale: ``float32`` ``(call.batch, call.seq_len_kv, call.kv_group)``.
            Weights: ``float32`` ``(call.seq_len, call.heads)``.
            CuSeqLenKS: ``int32`` ``(call.seq_len,)``, the first key of each window.
            CuSeqLenKE: ``int32`` ``(call.seq_len,)``, one past the last key.

        Returns:
            A new contiguous ``float32``
            ``(call.batch, call.seq_len, call.seq_len_kv, call.kv_group)`` logit tensor.
        """


@dataclasses.dataclass(frozen=True)
class FP8LightningIndexQueryCall(CallSpec):
    """Heads, head width, rotary half width, the weights' dtype and whether the table offset
    is a tensor; the token count and the table's rows are dynamic in every kernel."""

    heads: int = 0
    head_dim: int = 0
    rotary_half: int = 0
    weights_dtype: torch.dtype = torch.bfloat16
    offset_tensor: bool = False


class FP8LightningIndexQueryFwdInterface(KernelInterface):
    """The FP8 queries and folded head weights of the lightning indexer."""

    request = FP8LightningIndexQueryCall

    @abstractmethod
    def forward(
        self,
        q: torch.Tensor,
        weights: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        seqlen_offsets: int | torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Quantize each head row of *q*; nothing is written in place.

        Token ``s`` reads table row ``s + seqlen_offsets``. A head row rotates its trailing
        ``2 * call.rotary_half`` columns by adjacent pairs, takes the Hadamard transform scaled
        by ``1 / sqrt(call.head_dim)``, is fake-quantized to e2m1 per 32 columns under
        power-of-two scales, and is quantized to e4m3 under its power-of-two scale, whose
        product with the row's weight is its folded weight.

        Args:
            q: bfloat16 ``(S, call.heads, call.head_dim)``, contiguous.
            weights: ``call.weights_dtype`` ``(S, call.heads)``, contiguous.
            cos: float32 ``(P, call.rotary_half)``, contiguous.
            sin: float32 ``(P, call.rotary_half)``, contiguous.
            seqlen_offsets: An int from 0 to ``P - S``, or int32 ``(1,)`` where
                ``call.offset_tensor``, a token whose row falls outside the tables reading
                its nearest row.

        Returns:
            New contiguous ``(index_q, index_weights)``: float8_e4m3fn shaped as *q* and
            float32 shaped as *weights*.
        """


@dataclasses.dataclass(frozen=True)
class PagedKVCacheGatherCall(CallSpec):
    """The cache layout and optional metadata of one gather; lengths remain device data."""

    batch: int = 0
    num_pages: int = 0
    page_size: int = 0
    table_width: int = 0
    row_width: int = 0
    dtype: torch.dtype | None = None
    out_dtype: torch.dtype | None = None
    has_starts: bool = False
    total_tokens: int = 0


class PagedKVCacheGatherFwdInterface(KernelInterface):
    """Write contiguous packed rows from the logical ranges named by the page table."""

    request = PagedKVCacheGatherCall

    @abstractmethod
    def forward(self, dst, cache, block_table, cu_seq_lens, seq_starts=None, scale=None) -> None:
        """Gather on call.device; all tensors are contiguous.

        Args:
            dst: Write-only [total_tokens, *row_shape] in call.out_dtype; returns no tensor.
            cache: Read-only [num_pages, page_size, *row_shape] in call.dtype.
            block_table: Physical page ids, int32 [batch, table_width].
            cu_seq_lens: Packed row offsets, int32 [batch + 1], ending at total_tokens.
            seq_starts: Optional int32 [batch] logical start positions; absent means zero.
            scale: FP32 [1] multiplier, present exactly when call.dtype is FP8 E4M3.
        """


@dataclasses.dataclass(frozen=True)
class GatedPoolCompressCall(CallSpec):
    """One gated pooling of packed tokens into an entry every ``ratio`` positions."""

    ratio: int = 0
    overlap: bool = False
    dim: int = 0
    dtype: torch.dtype | None = None


class GatedPoolCompressFwdInterface(KernelInterface):
    """The softmax-gated sum of every window of ``ratio`` positions, and the state it leaves."""

    request = GatedPoolCompressCall

    @abstractmethod
    def forward(
        self,
        kv: torch.Tensor,
        score: torch.Tensor,
        ape: torch.Tensor,
        kv_state: torch.Tensor,
        score_state: torch.Tensor,
        cu_seqlens: torch.Tensor,
        start_pos: torch.Tensor,
        state_slots: torch.Tensor,
    ) -> "tuple[torch.Tensor, torch.Tensor]":
        """Pool the windows the packed tokens close and write their state rows in place.

        Request ``i`` holds tokens ``cu_seqlens[i]:cu_seqlens[i + 1]`` at positions from
        ``start_pos[i]``. The token at position ``p`` with ``(p + 1) % call.ratio == 0``
        closes a window: per channel, the softmax over the window's positions of
        ``score + ape`` in float32, the weights and their products with ``kv`` rounded to
        ``call.dtype``, summed in float32 and rounded to bfloat16. With ``call.overlap`` the
        window also takes the first ``call.dim`` channels of the previous window's
        positions, its own giving the last ``call.dim``. Positions before ``start_pos[i]``
        come from the ring of slot ``state_slots[i]``, row ``p % (c * ratio)``; the call
        writes the rows of the request's last ``c * ratio`` positions.

        Args:
            kv: ``(T_q, c * call.dim)`` in ``call.dtype``, its channels contiguous and its
                rows any stride apart.
            score: As ``kv``.
            ape: ``(call.ratio, c * call.dim)`` in ``call.dtype``, contiguous.
            kv_state: ``(NS, c * call.ratio, c * call.dim)`` float32, contiguous; written.
            score_state: As ``kv_state``, holding ``score + ape``; written.
            cu_seqlens: ``(N + 1,)`` int32 packed offsets.
            start_pos: ``(N,)`` int32 first position of each request.
            state_slots: ``(N,)`` int32 state slot of each request.

        Returns:
            ``entries`` ``(T_q, call.dim)`` bfloat16, defined at the closing tokens, and
            ``valid`` ``(T_q,)`` bool, true at them.
        """


@dataclasses.dataclass(frozen=True)
class TopKSelectCall(CallSpec):
    """One windowed top-k selection over a $[B \\times S \\times S\\_kv \\times G]$ score tensor."""

    batch: int = 0
    seq_len: int = 0
    seq_len_kv: int = 0
    kv_group: int = 0
    topk: int = 0
    fill_value: int | None = None
    offset_tensor: bool = False
    tail_len: int = 0
    dtype: torch.dtype | None = None
    out_dtype: torch.dtype | None = None
    pool_size: int = 1
    tail_align: int | None = None


class TopKSelectFwdInterface(KernelInterface):
    """The highest-scoring key positions of each query row's own window."""

    request = TopKSelectCall

    @abstractmethod
    def forward(
        self,
        index_score: torch.Tensor,
        starts: torch.Tensor,
        ends: torch.Tensor,
        offset: int | torch.Tensor = 0,
        tail: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Select each row's top ``call.topk`` keys; nothing is written in place.

        Row ``(b, s, g)`` selects from ``index_score[b, s, starts[b, s]:ends[b, s], g]``. The
        positions come back in no particular order along the ``topk`` axis, and a window
        holding fewer than ``call.topk`` positions fills the rest with ``call.fill_value``,
        ``call.seq_len_kv`` when that is ``None``. Each selected position comes back plus
        ``offset``, a filled slot does not. ``call.topk`` may exceed ``call.seq_len_kv``.
        A ``call.pool_size`` above 1 replaces selected key ``p`` by the adjacent positions
        ``p * call.pool_size + c``, plus ``offset``, for ``c`` from 0 to ``call.pool_size - 1``,
        and a filled slot by as many fills, ``call.seq_len_kv * call.pool_size`` by default.
        Nothing is written in place, and the output aliases no input.

        Args:
            index_score: The scores,
                ``(call.batch, call.seq_len, call.seq_len_kv, call.kv_group)`` in
                ``call.dtype`` on ``call.device``, contiguous in that axis order.
            starts: The first key of each window, ``int32``
                ``(call.batch, call.seq_len)`` on ``call.device``, contiguous.
            ends: One past the last key of each window, in the same shape, dtype, device
                and layout.
            offset: Added to each selected position: an ``int``, or, when
                ``call.offset_tensor``, an ``int32`` ``(call.batch,)`` tensor on
                ``call.device`` holding each batch row's.
            tail: When ``call.tail_len`` is above 0, contiguous int32 on ``call.device``
                holding ``call.tail_len`` entries for each ``(call.batch, call.seq_len)`` row.
                Appended unchanged after each group's selected keys, without ranking or offset.
                With ``call.tail_align`` it is written instead from
                ``min(roundup(n * call.pool_size, call.tail_align), call.topk * call.pool_size)``
                for a group's ``n`` selected keys, the entries from there moved past it.

        Returns:
            A new contiguous ``(call.batch, call.seq_len, call.kv_group,
            call.topk * call.pool_size + call.tail_len)`` tensor in ``call.out_dtype`` on
            ``call.device``.
        """


@dataclasses.dataclass(frozen=True)
class BlockIndexPrepareCall(CallSpec):
    """Static head geometry; batch, cache capacity and device positions remain dynamic."""

    heads: int = 4
    dim: int = 128
    ratio: int = 4
    table_dtype: torch.dtype = torch.float32
    rotary_dim: int = 64
    eps: float = 1e-6


class BlockIndexPrepareFwdInterface(KernelInterface):
    """Prepare queries and completed block keys in place, with fixed-shape device bounds."""

    request = BlockIndexPrepareCall

    @abstractmethod
    def forward(self, q, raw_key, q_weight, k_weight, positions, cos_sin, raw_ring, block_keys):
        """All inputs are contiguous on call.device. BF16 q [B,H,D], raw_key [B,D],
        weights [D], raw_ring [B,C,D], block_keys [B,N,D]; int64 positions [B] and
        cos_sin [P,R] in call.table_dtype. Mutate only raw_ring and block_keys. Return BF16 q [B,H,D]
        and int32 starts, ends, tail, each [B,1], with the public op's rounding contract.
        """

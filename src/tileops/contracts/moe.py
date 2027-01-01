"""The facts of one Mixture-of-Experts call that its in-tree kernels select and build on, and
the kernel interfaces their implementations inherit.
"""

import dataclasses
from abc import abstractmethod
from typing import TYPE_CHECKING

import torch

from tileops._kernels.call_spec import CallSpec
from tileops._kernels.kernel_base import KernelInterface

if TYPE_CHECKING:
    from tileops._ops.moe.contracts import (
        MGroupedLayoutSpec,
        RoutingEpilogueSpec,
    )

__all__ = [
    "FP8_DECODE_ROWS",
    "FusedTopKCall",
    "FusedTopKFwdInterface",
    "IndexedExpertCall",
    "IndexedExpertDownFP8FwdInterface",
    "IndexedExpertDownFwdInterface",
    "IndexedExpertFP8Call",
    "IndexedExpertGateUpFP8FwdInterface",
    "IndexedExpertGateUpFwdInterface",
    "IndexedRouteStatsFwdInterface",
    "IndexedWeightedReduceFwdInterface",
    "MGroupedGEMMCall",
    "MGroupedGEMMFP8Call",
    "MGroupedGEMMFP8FwdInterface",
    "MGroupedGEMMFwdInterface",
    "MGroupedGEMMMXFP4Call",
    "MGroupedGEMMMXFP4FwdInterface",
    "MGroupedGateUpFP8Call",
    "MGroupedGateUpFP8FwdInterface",
    "PermuteAlignCall",
    "PermuteAlignFwdInterface",
    "PostPermuteCall",
    "PostPermuteFwdInterface",
    "PrePermuteCall",
    "PrePermuteFwdInterface",
    "SharedExpertMLPCall",
    "SharedExpertMLPFwdInterface",
    "route_metadata_size",
]

# The most rows in all the FP8 grouped decode kernel serves; past it, the general kernel's
# 64-row tiles no longer hold mostly rows no expert of theirs owns.
FP8_DECODE_ROWS = 64


def route_metadata_size(num_experts: int, num_tokens: int, top_k: int) -> int:
    """``int32`` elements of the indexed route metadata: per-expert route counts, each route's
    rank within its expert, then up to ``num_tokens`` routes listed per expert.
    """
    return num_experts + num_tokens * top_k + num_experts * num_tokens


@dataclasses.dataclass(frozen=True)
class FusedTopKCall(CallSpec):
    """One top-k routing call, with the scoring and grouping the op fixed at construction."""

    num_tokens: int = 0
    num_experts: int = 0
    top_k: int = 0
    scoring_func: str = "softmax"
    renormalize: bool = False
    with_correction_bias: bool = False
    # Whether the caller passes each token's experts, so that nothing is selected.
    with_expert_ids: bool = False
    num_expert_group: int = 1
    topk_group: int = 1
    routed_scaling_factor: float = 1.0
    dtype: torch.dtype | None = None


@dataclasses.dataclass(frozen=True)
class PermuteAlignCall(CallSpec):
    """One permute-align call; ``num_routes`` is ``T * K``, the routed assignment count."""

    num_routes: int = 0
    num_experts: int = 0
    block_size: int = 0


@dataclasses.dataclass(frozen=True)
class SharedExpertMLPCall(CallSpec):
    """One dense shared-expert call, as the op knows it after reading its inputs."""

    num_tokens: int = 0
    hidden_size: int = 0
    ffn_size: int = 0
    dtype: torch.dtype | None = None


@dataclasses.dataclass(frozen=True)
class IndexedExpertCall(CallSpec):
    """One route-major expert MLP call, shared by its four kernel interfaces."""

    num_tokens: int = 0
    top_k: int = 0
    num_experts: int = 0
    hidden_size: int = 0
    ffn_size: int = 0
    dtype: torch.dtype | None = None
    routed_scaling_factor: float = 1.0
    # Whether the reduction adds a row per token to its scaled sum.
    has_residual: bool = False

    @property
    def grouped_dispatch(self) -> bool:
        """Whether routes that share an expert are computed as one group.

        True for several tokens: the route-statistics pass runs and both GEMMs read its
        metadata. One token has at most one route per expert, so no metadata is produced.
        """
        return self.num_tokens > 1


@dataclasses.dataclass(frozen=True)
class IndexedExpertFP8Call(CallSpec):
    """One route-major projection of a block-scaled FP8 expert MLP. ``swiglu_limit`` and
    ``quant_eps`` are read by the gate/up projection only.
    """

    num_tokens: int = 0
    top_k: int = 0
    num_experts: int = 0
    hidden_size: int = 0
    ffn_size: int = 0
    swiglu_limit: float = 0.0
    quant_eps: float = 0.0


@dataclasses.dataclass(frozen=True)
class PrePermuteCall(CallSpec):
    """Complete selection facts for one pre-permute invocation.

    ``scale_groups`` scales of ``scale_dtype`` per token travel with its rows, none when it is
    0; with ``has_weights`` each route's weight is written at its row.
    """

    layout: "MGroupedLayoutSpec | None" = None
    input_dtype: torch.dtype | None = None
    num_experts: int = 0
    num_tokens: int = 0
    hidden_size: int = 0
    top_k: int = 0
    scale_dtype: torch.dtype | None = None
    scale_groups: int = 0
    has_weights: bool = False


@dataclasses.dataclass(frozen=True)
class _MGroupedLayoutCall(CallSpec):
    """The expert layout of an M-grouped GEMM call, the first fields of each call record."""

    kind: str = ""  # "contiguous" | "masked"
    packing: str | None = None  # "tight" | "aligned"; None for masked
    metadata_kind: str | None = None  # "physical_psum" | "per_row"; None for masked
    alignment: int = 1  # 1 unless packing == "aligned"
    max_m: int | None = None  # masked only


@dataclasses.dataclass(frozen=True)
class MGroupedGEMMCall(_MGroupedLayoutCall):
    """Complete selection facts for one M-grouped GEMM invocation.

    ``m`` is the materialized row count (``num_groups * max_m`` for masked layouts). It is a
    fact of the call and not of the built kernel, so it is excluded from this record's
    equality.
    """

    # Gated activation fused into the epilogue ("silu_and_mul", ...); None for a
    # plain GEMM. With one, ``n`` is B's gate and up width together and C has n / 2.
    activation: str | None = None
    # Whether a per-expert bias in B's row order is passed; it changes the kernel built.
    has_bias: bool = False
    ab_dtype: torch.dtype | None = None
    cd_dtype: torch.dtype | None = None
    num_groups: int = 0
    m: int = dataclasses.field(default=0, compare=False)
    n: int = 0
    k: int = 0


@dataclasses.dataclass(frozen=True)
class MGroupedGEMMFP8Call(_MGroupedLayoutCall):
    """Complete selection facts for one block-scaled FP8 M-grouped GEMM invocation.

    The scale shapes are carried whole so an implementation can refuse a scale grid other than
    the 1x128 (``a``) and 128x128 (``b``) blocks it reads. ``m``, the materialized row count,
    takes part in this record's equality, as a kernel may serve only few rows; a kernel built
    for every row count keys its entry on the call with ``m`` zero. ``a_scale_shape``, which
    follows ``m``, is excluded from it.
    """

    ab_dtype: torch.dtype | None = None
    num_groups: int = 0
    m: int = 0
    n: int = 0
    k: int = 0
    a_scale_shape: tuple[int, ...] = dataclasses.field(default=(), compare=False)
    b_scale_shape: tuple[int, ...] = ()


@dataclasses.dataclass(frozen=True)
class MGroupedGateUpFP8Call(MGroupedGEMMFP8Call):
    """An ``MGroupedGEMMFP8Call`` whose ``n`` B rows are gate rows then up rows, with the clamp
    of the SwiGLU between them and the floor of the group maximum its quantization takes.
    """

    swiglu_limit: float = 0.0
    quant_eps: float = 0.0


@dataclasses.dataclass(frozen=True)
class MGroupedGEMMMXFP4Call(_MGroupedLayoutCall):
    """Complete selection facts for one MXFP4 M-grouped GEMM invocation.

    ``scale_dtype`` is the dtype of both
    scale tensors, ``float8_e8m0fnu`` or ``float32``. ``m``, the materialized row count, takes
    part in this record's equality, as a kernel may serve only few rows; a kernel built for every
    row count keys its entry on the call with ``m`` zero.
    """

    scale_dtype: torch.dtype | None = None
    num_groups: int = 0
    m: int = 0
    n: int = 0
    k: int = 0


@dataclasses.dataclass(frozen=True)
class PostPermuteCall(CallSpec):
    """Complete selection facts for one post-permute invocation."""

    layout_key: str = ""
    max_m: int | None = None
    epilogue: "RoutingEpilogueSpec | None" = None
    input_dtype: torch.dtype | None = None
    output_dtype: torch.dtype | None = None
    num_experts: int = 0
    materialized_rows: int = 0
    num_tokens: int = 0
    hidden_size: int = 0
    top_k: int = 0
    # Whether a residual is added to the reduction before the cast.
    has_residual: bool = False


class FusedTopKFwdInterface(KernelInterface):
    """The ``call.top_k`` experts each token routes to, and the weight of each."""

    request = FusedTopKCall

    @abstractmethod
    def forward(
        self,
        gating_output: torch.Tensor,
        correction_bias: torch.Tensor | None = None,
        expert_ids: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Score the router logits, then select each token's ``call.top_k`` experts.

        Scoring is ``call.scoring_func`` over each row, in float32 whatever ``call.dtype`` is.
        With ``call.num_expert_group > 1`` the experts split into that many groups of
        consecutive experts, each scored by the sum of its two best selection scores when a
        bias is passed and by its best one otherwise, and the experts are selected only
        inside the ``call.topk_group`` best groups. Ties break towards the lower expert
        index, and among groups towards the lower group index. Nothing is written in place.

        Args:
            gating_output: Contiguous ``(call.num_tokens, call.num_experts)`` in
                ``call.dtype`` on ``call.device``.
            correction_bias: Contiguous ``float32`` ``(call.num_experts,)``, passed exactly
                when ``call.with_correction_bias``. It is added to the scores for the
                selection only; the returned weights stay the unbiased scores.
            expert_ids: Contiguous ``int32`` ``(call.num_tokens, call.top_k)`` in
                ``[0, call.num_experts)``, passed exactly when ``call.with_expert_ids``. They
                replace the selection: ``topk_ids`` holds them, and the weights are their
                scores.

        Returns:
            New ``(topk_weights, topk_ids)``: ``float32`` and ``int32``, both
            ``(call.num_tokens, call.top_k)``. The weights are the selected experts' scores,
            divided by their own sum when ``call.renormalize``, then multiplied by
            ``call.routed_scaling_factor``.
        """


class PermuteAlignFwdInterface(KernelInterface):
    """The index arrays a block-aligned MoE grouped GEMM reads, built from the routing ids."""

    request = PermuteAlignCall

    @abstractmethod
    def forward(self, topk_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Sort the routes by expert and pad each expert's run to ``call.block_size``.

        Nothing is written in place. A padding slot holds ``call.num_routes`` in
        *sorted_token_ids*, an index no route has, and a block past the padded length names no
        expert in *expert_ids*: it holds a value outside ``[0, call.num_experts)``.

        Args:
            topk_ids: Contiguous ``int32`` with ``call.num_routes`` elements, each in
                ``[0, call.num_experts)``, on ``call.device``.

        Returns:
            New ``(sorted_token_ids, expert_ids, num_tokens_post_pad)``, all ``int32``:
            ``(call.num_routes + (call.num_experts + 1) * (call.block_size - 1),)`` route
            indices grouped by expert, one expert id per block of that array, and the one
            element holding the padded route count.
        """


class SharedExpertMLPFwdInterface(KernelInterface):
    """The dense gated MLP of an MoE layer's shared expert, over every token."""

    request = SharedExpertMLPCall

    @abstractmethod
    def forward(
        self, hidden: torch.Tensor, w_gate_up: torch.Tensor, w_down: torch.Tensor
    ) -> torch.Tensor:
        """Apply ``down(silu(hidden @ gate.T) * (hidden @ up.T))``; nothing is written in place.

        Both matmuls accumulate in float32; the gated activation is rounded to ``call.dtype``
        before the down projection. Every tensor is contiguous on ``call.device`` in
        ``call.dtype``.

        Args:
            hidden: ``(call.num_tokens, call.hidden_size)``.
            w_gate_up: ``(2 * call.ffn_size, call.hidden_size)``, the gate rows then the up rows.
            w_down: ``(call.hidden_size, call.ffn_size)``.

        Returns:
            A new ``(call.num_tokens, call.hidden_size)`` tensor in ``call.dtype``.
        """


class PrePermuteFwdInterface(KernelInterface):
    """Rank-grouped activations materialized into the expert layout ``call.layout`` names."""

    request = PrePermuteCall

    @abstractmethod
    def forward(
        self,
        hidden_states: torch.Tensor,
        local_expert_ids: torch.Tensor,
        hidden_scales: torch.Tensor | None = None,
        topk_weights: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        """Gather each route's token row into its expert's segment; nothing is written in place.

        The row count ``P`` is ``call.num_tokens * call.top_k`` for tight packing, and that
        count padded so every expert's segment starts on a multiple of the layout's alignment
        otherwise. Rows an aligned layout pads with are zero, in the scales and weights too.

        Args:
            hidden_states: Contiguous ``(call.num_tokens, call.hidden_size)`` in
                ``call.input_dtype`` on ``call.device``.
            local_expert_ids: Contiguous ``int32`` ``(call.num_tokens, call.top_k)``, each in
                ``[0, call.num_experts)``.
            hidden_scales: Contiguous ``(call.num_tokens, call.scale_groups)`` in
                ``call.scale_dtype``, passed exactly when ``call.scale_groups`` is nonzero.
            topk_weights: Contiguous ``float32`` ``(call.num_tokens, call.top_k)``, passed
                exactly when ``call.has_weights``.

        Returns:
            New ``(expert_input, layout_metadata, inverse_indices, expert_scales,
            expert_weights)``: ``(P, call.hidden_size)`` in ``call.input_dtype``, ``int32``
            metadata the layout fixes — ``(call.num_experts,)`` segment end rows for
            ``physical_psum``, one expert id per row for ``per_row`` — ``int32``
            ``(call.num_tokens * call.top_k,)`` mapping each route to its row, each row's
            token scales ``(P, call.scale_groups)`` or ``None``, and each row's route weight,
            ``float32`` ``(P,)``, or ``None``.
        """


class MGroupedGEMMFwdInterface(KernelInterface):
    """One GEMM per expert over the rows ``call``'s layout assigns it."""

    request = MGroupedGEMMCall

    @abstractmethod
    def forward(
        self,
        a: torch.Tensor,
        b: torch.Tensor,
        layout_metadata: torch.Tensor,
        out: torch.Tensor | None = None,
        *,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Contract each expert's rows of *a* with its weights and add its bias.

        ``out[rows of g] = a @ b[g].T + bias[g]``. Accumulation is float32, and the bias is
        added to it before the activation and the cast. With ``call.activation``, *b* holds
        the gate and up projections along ``call.n`` and the epilogue writes the gated
        activation, half as wide: stacked (the gate rows, then the up rows) for
        ``silu_and_mul`` and ``gelu_and_mul``, interleaved (row ``2j`` gate ``j``, row
        ``2j + 1`` up ``j``) for ``swigluoai``. Rows an aligned layout pads with, and a masked
        slab's rows past its valid count, hold unspecified values. The metadata's values are
        not checked, since checking would synchronise.

        Args:
            a: Contiguous ``(call.m, call.k)``, or ``(call.num_groups, call.max_m, call.k)``
                for a masked layout, in ``call.ab_dtype`` on ``call.device``.
            b: Contiguous ``(call.num_groups, call.n, call.k)`` in ``call.ab_dtype``.
            layout_metadata: Contiguous ``int32`` whose shape the layout fixes.
            out: An optional buffer in ``call.cd_dtype``, shaped like the return value,
                written in place and returned; ``None`` allocates one. It shares no byte
                with another argument: tiles store while others still load.
            bias: Contiguous ``(call.num_groups, call.n)`` in ``call.ab_dtype``, in *b*'s row
                order, passed exactly when ``call.has_bias``; keyword-only.

        Returns:
            ``(call.m, N)`` or ``(call.num_groups, call.max_m, N)`` in ``call.cd_dtype``, where
            ``N`` is ``call.n`` halved when ``call.activation`` is set.
        """


class MGroupedGEMMFP8FwdInterface(KernelInterface):
    """One block-scaled FP8 GEMM per expert over its rows, in a masked or contiguous layout."""

    request = MGroupedGEMMFP8Call

    @abstractmethod
    def forward(
        self,
        a: torch.Tensor,
        a_scale: torch.Tensor,
        b: torch.Tensor,
        b_scale: torch.Tensor,
        layout_metadata: torch.Tensor,
        out: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Contract each expert's rows with its weights under their block scales.

        For a row ``r`` of expert ``g``, ``out[r, n] = sum_kk (a[r, kk] . b[g, n, kk]) *
        a_scale[r, kk] * b_scale[g, n // 128, kk]`` over the 128-wide K blocks ``kk``,
        accumulated in float32 and written in bfloat16. A masked layout gives expert ``g`` the
        first ``layout_metadata[g]`` rows of its slab; a contiguous one gives it the rows its
        metadata marks, as ``MGroupedGEMMFwdInterface`` reads them. Every other row of *out*
        holds unspecified values. The metadata's values are not checked, since checking would
        synchronise.

        Args:
            a: Contiguous ``(call.m, call.k)``, or ``(call.num_groups, call.max_m, call.k)``
                when masked, in ``call.ab_dtype`` on ``call.device``.
            a_scale: Contiguous ``float32`` ``call.a_scale_shape``, one scale per row and 128
                columns of *a*.
            b: Contiguous ``(call.num_groups, call.n, call.k)`` in ``call.ab_dtype``.
            b_scale: Contiguous ``float32`` ``call.b_scale_shape``, one scale per 128x128 block
                of *b*.
            layout_metadata: Contiguous ``int32`` metadata of the layout: ``(call.num_groups,)``
                valid row counts when masked, segment end rows under ``physical_psum``, or
                ``(call.m,)`` expert ids under ``per_row``.
            out: An optional contiguous ``bfloat16`` buffer, shaped like the return value,
                written in place and returned; ``None`` allocates one. It shares no byte
                with an input.

        Returns:
            ``(call.m, call.n)``, or ``(call.num_groups, call.max_m, call.n)`` when masked, in
            ``bfloat16``.
        """


class MGroupedGateUpFP8FwdInterface(KernelInterface):
    """Each expert's FP8 gate/up projection of its rows, its SwiGLU quantized back to FP8."""

    request = MGroupedGateUpFP8Call

    @abstractmethod
    def forward(
        self,
        a: torch.Tensor,
        a_scale: torch.Tensor,
        b: torch.Tensor,
        b_scale: torch.Tensor,
        layout_metadata: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Project each expert's rows onto its gate and up rows, apply the clamped SwiGLU and
        quantize each 128-column group of the result.

        The projection is ``MGroupedGEMMFP8FwdInterface``'s, rounded to bfloat16; the SwiGLU
        is ``silu(min(gate, limit)) * clamp(up, -limit, limit)`` in float32, rounded to
        bfloat16, with no clamp for a limit of 0; each group's scale is its absolute maximum,
        floored at ``call.quant_eps``, over 448. Nothing is written in place.

        Args:
            a: Contiguous ``(call.m, call.k)`` in ``call.ab_dtype`` on ``call.device``.
            a_scale: Contiguous ``float32`` ``call.a_scale_shape``.
            b: Contiguous ``(call.num_groups, call.n, call.k)``, each expert's ``call.n // 2``
                gate rows then its up rows.
            b_scale: Contiguous ``float32`` ``call.b_scale_shape``.
            layout_metadata: Contiguous ``int32`` metadata of the contiguous layout.

        Returns:
            New ``float8_e4m3fn`` codes ``(call.m, call.n // 2)`` and their ``float32`` scales
            ``(call.m, call.n // 256)``; rows no expert owns hold unspecified values.
        """


class MGroupedGEMMMXFP4FwdInterface(KernelInterface):
    """One GEMM per expert of FP8 rows and packed e2m1 weights under their scales, in a masked or
    contiguous layout.
    """

    request = MGroupedGEMMMXFP4Call

    @abstractmethod
    def forward(
        self,
        a: torch.Tensor,
        a_scale: torch.Tensor,
        b: torch.Tensor,
        b_scale: torch.Tensor,
        layout_metadata: torch.Tensor,
        out: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Contract each expert's rows with its dequantized weights.

        For a row ``r`` of expert ``g``, ``out[r, n] = sum_k a[r, k] * a_scale[r, k // 128] *
        e2m1(b[g, n, k]) * b_scale[g, n, k // 32]``, accumulated in float32 and written in
        bfloat16. Byte ``j`` of a row of ``b`` holds the e2m1 codes of ``k = 2j`` (low nibble)
        and ``2j + 1``. A masked layout gives expert ``g`` the first ``layout_metadata[g]`` rows
        of its slab; a contiguous one gives it the rows its metadata marks, as
        ``MGroupedGEMMFwdInterface`` reads them. Every other row of *out* holds unspecified
        values. The metadata's values are not checked, since checking would synchronise.

        Args:
            a: Contiguous ``float8_e4m3fn`` ``(call.m, call.k)``, or ``(call.num_groups,
                call.max_m, call.k)`` when masked, on ``call.device``.
            a_scale: Contiguous ``call.scale_dtype``, *a*'s shape with ``call.k / 128``
                columns.
            b: Contiguous ``uint8`` ``(call.num_groups, call.n, call.k / 2)``.
            b_scale: Contiguous ``call.scale_dtype`` ``(call.num_groups, call.n, call.k / 32)``.
            layout_metadata: Contiguous ``int32`` metadata of the layout: ``(call.num_groups,)``
                valid row counts when masked, segment end rows under ``physical_psum``, or
                ``(call.m,)`` expert ids under ``per_row``.
            out: An optional contiguous ``bfloat16`` buffer, shaped like the return value,
                written in place and returned; ``None`` allocates one. It shares no byte
                with an input.

        Returns:
            ``(call.m, call.n)``, or ``(call.num_groups, call.max_m, call.n)`` when masked, in
            ``bfloat16``.
        """


class PostPermuteFwdInterface(KernelInterface):
    """Token order restored from the expert rows, with the routing epilogue applied once."""

    request = PostPermuteCall

    @abstractmethod
    def forward(
        self,
        expert_output: torch.Tensor,
        inverse_indices: torch.Tensor,
        topk_weights: torch.Tensor,
        out: torch.Tensor | None = None,
        residual: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Weight each route's row, sum a token's routes, and store in ``call.output_dtype``.

        The reduction accumulates in float32 and is scaled by
        ``call.epilogue.routed_scaling_factor``, and *residual* is added, before the cast.
        *out* shares no byte with an input, all of which are read concurrently.

        Args:
            expert_output: Contiguous ``(call.materialized_rows, call.hidden_size)`` in
                ``call.input_dtype`` on ``call.device``.
            inverse_indices: Contiguous ``int32`` ``(call.num_tokens * call.top_k,)`` mapping
                each route to its row of *expert_output*.
            topk_weights: Contiguous ``float32`` ``(call.num_tokens, call.top_k)``.
            out: An optional contiguous ``(call.num_tokens, call.hidden_size)`` buffer in
                ``call.output_dtype``, written in place and returned; ``None`` allocates one.
            residual: Contiguous ``(call.num_tokens, call.hidden_size)`` in
                ``call.input_dtype``, passed exactly when ``call.has_residual``.

        Returns:
            ``(call.num_tokens, call.hidden_size)`` in ``call.output_dtype``.
        """


class IndexedRouteStatsFwdInterface(KernelInterface):
    """The same-expert route groups of one multi-token call, described on device."""

    request = IndexedExpertCall

    @classmethod
    def output_size(cls, call: "IndexedExpertCall") -> int:
        """How many ``int32`` elements *out* holds.

        Per-expert route counts, then each route's rank within its expert, then up to
        ``call.num_tokens`` routes listed per expert. The op allocates *out* from this,
        so every implementation writes the same layout.
        """
        return route_metadata_size(call.num_experts, call.num_tokens, call.top_k)

    @abstractmethod
    def forward(self, expert_ids: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
        """Count each expert's routes and list them, so a GEMM block computes a whole group.

        Reached only when ``call.grouped_dispatch``. *out* is written in place and returned.

        Args:
            expert_ids: Contiguous ``int32`` ``(call.num_tokens, call.top_k)``, each in
                ``[0, call.num_experts)``, on ``call.device``.
            out: A contiguous ``int32`` buffer of ``output_size(call)`` elements on
                ``call.device``.

        Returns:
            *out*, holding the per-expert route counts, each route's rank within its expert,
            and each expert's route list, in the layout the two GEMM interfaces read.
        """


class IndexedExpertGateUpFwdInterface(KernelInterface):
    """The gate/up projection of each route, with the gated activation fused."""

    request = IndexedExpertCall

    @abstractmethod
    def forward(
        self,
        a: torch.Tensor,
        weights: torch.Tensor,
        expert_ids: torch.Tensor,
        route_metadata: torch.Tensor | None = None,
        out: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Project each token onto its routed experts and apply ``silu(gate) * up``.

        One route is one row of its expert's GEMM. Accumulation is float32.

        Args:
            a: Contiguous ``(call.num_tokens, call.hidden_size)`` in ``call.dtype`` on
                ``call.device``.
            weights: Contiguous ``(call.num_experts, 2 * call.ffn_size, call.hidden_size)`` in
                ``call.dtype``, the gate rows then the up rows.
            expert_ids: Contiguous ``int32`` ``(call.num_tokens, call.top_k)``.
            route_metadata: What :class:`IndexedRouteStatsFwdInterface` wrote, passed exactly
                when ``call.grouped_dispatch``.
            out: An optional ``(call.num_tokens, call.top_k, call.ffn_size)`` buffer in
                ``call.dtype``, written in place and returned; ``None`` allocates one.

        Returns:
            ``(call.num_tokens, call.top_k, call.ffn_size)`` in ``call.dtype``.
        """


class IndexedExpertDownFwdInterface(KernelInterface):
    """The down projection of each route's activated hidden row."""

    request = IndexedExpertCall

    @abstractmethod
    def forward(
        self,
        a: torch.Tensor,
        weights: torch.Tensor,
        expert_ids: torch.Tensor,
        route_metadata: torch.Tensor | None = None,
        out: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Contract each route's row with its expert's down projection.

        The route axis is already materialized, so *a* carries one row per route rather than
        one per token. Accumulation is float32.

        Args:
            a: Contiguous ``(call.num_tokens, call.top_k, call.ffn_size)`` in ``call.dtype`` on
                ``call.device``.
            weights: Contiguous ``(call.num_experts, call.hidden_size, call.ffn_size)`` in
                ``call.dtype``.
            expert_ids: Contiguous ``int32`` ``(call.num_tokens, call.top_k)``.
            route_metadata: What :class:`IndexedRouteStatsFwdInterface` wrote, passed exactly
                when ``call.grouped_dispatch``.
            out: An optional ``(call.num_tokens, call.top_k, call.hidden_size)`` buffer in
                ``call.dtype``, written in place and returned; ``None`` allocates one.

        Returns:
            ``(call.num_tokens, call.top_k, call.hidden_size)`` in ``call.dtype``.
        """


class IndexedExpertGateUpFP8FwdInterface(KernelInterface):
    """The FP8 gate/up projection of each route, its SwiGLU quantized back to FP8."""

    request = IndexedExpertFP8Call

    @abstractmethod
    def forward(
        self,
        x: torch.Tensor,
        x_scale: torch.Tensor,
        weight: torch.Tensor,
        weight_scale: torch.Tensor,
        expert_ids: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Project each token onto its routed experts, apply the clamped SwiGLU and quantize.

        The projection accumulates in float32 and rounds to bfloat16, as does the activation;
        each 128-column group of it is then quantized under its own scale, its maximum floored
        at ``call.quant_eps``. Nothing is written in place.

        Args:
            x: Contiguous float8_e4m3fn ``(call.num_tokens, call.hidden_size)``.
            x_scale: Contiguous float32 ``(call.num_tokens, call.hidden_size // 128)``.
            weight: Contiguous float8_e4m3fn ``(call.num_experts, 2 * call.ffn_size,
                call.hidden_size)``, the gate rows then the up rows.
            weight_scale: Contiguous float32 ``(call.num_experts, 2 * call.ffn_size // 128,
                call.hidden_size // 128)``.
            expert_ids: Contiguous int32 ``(call.num_tokens, call.top_k)``.

        Returns:
            New float8_e4m3fn codes ``(call.num_tokens, call.top_k, call.ffn_size)`` and their
            float32 scales, ``call.ffn_size // 128`` a route.
        """


class IndexedExpertDownFP8FwdInterface(KernelInterface):
    """The FP8 down projection of each route's row."""

    request = IndexedExpertFP8Call

    @abstractmethod
    def forward(
        self,
        rows: torch.Tensor,
        rows_scale: torch.Tensor,
        weight: torch.Tensor,
        weight_scale: torch.Tensor,
        expert_ids: torch.Tensor,
    ) -> torch.Tensor:
        """Contract each route's row with its expert's down projection, in float32.

        Args:
            rows: Contiguous float8_e4m3fn ``(call.num_tokens, call.top_k, call.ffn_size)``.
            rows_scale: Contiguous float32, ``call.ffn_size // 128`` a route.
            weight: Contiguous float8_e4m3fn ``(call.num_experts, call.hidden_size,
                call.ffn_size)``.
            weight_scale: Contiguous float32 ``(call.num_experts, call.hidden_size // 128,
                call.ffn_size // 128)``.
            expert_ids: Contiguous int32 ``(call.num_tokens, call.top_k)``.

        Returns:
            A new bfloat16 ``(call.num_tokens, call.top_k, call.hidden_size)``.
        """


class IndexedWeightedReduceFwdInterface(KernelInterface):
    """Each token's routes weighted and summed into one row."""

    request = IndexedExpertCall

    @abstractmethod
    def forward(
        self,
        expert_output: torch.Tensor,
        topk_weights: torch.Tensor,
        output: torch.Tensor,
        residual: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Reduce the route axis, scaled by ``call.routed_scaling_factor``, plus *residual*.

        The sum accumulates in float32 and is cast to ``call.dtype`` on the store. *output* is
        written in place and returned; it must not overlap *expert_output*, *topk_weights* or
        *residual*, which the reduction reads while it writes.

        Args:
            expert_output: Contiguous ``(call.num_tokens, call.top_k, call.hidden_size)`` in
                ``call.dtype`` on ``call.device``.
            topk_weights: Contiguous ``float32`` ``(call.num_tokens, call.top_k)``.
            output: A contiguous ``(call.num_tokens, call.hidden_size)`` buffer in
                ``call.dtype``.
            residual: A contiguous ``(call.num_tokens, call.hidden_size)`` tensor in
                ``call.dtype``, passed exactly when ``call.has_residual``.

        Returns:
            *output*.
        """

"""Call specs and kernel interfaces of the residual-stream, indexed-expert, n-gram and
hyper-connection ops.
"""

from abc import abstractmethod
from dataclasses import dataclass

import torch

from tileops._kernels.call_spec import CallSpec
from tileops._kernels.kernel_base import KernelInterface

__all__ = [
    "FusedGatedDeltaNetDecodeCall",
    "FusedGatedDeltaNetDecodeFwdInterface",
    "GatedResidualMixCall",
    "GatedResidualMixFwdInterface",
    "GatedResidualProjectionCall",
    "GatedResidualProjectionFwdInterface",
    "GatedStreamMeanCall",
    "GatedStreamMeanFwdInterface",
    "HyperConnectionHeadCall",
    "HyperConnectionHeadFwdInterface",
    "HyperConnectionPostCall",
    "HyperConnectionPostFwdInterface",
    "HyperConnectionPostPreCall",
    "HyperConnectionPostPreFwdInterface",
    "HyperConnectionPreCall",
    "HyperConnectionPreFwdInterface",
    "IndexedAttentionDecodeCall",
    "IndexedAttentionDecodeFwdInterface",
    "IndexedMoEResidualCall",
    "IndexedMoEResidualFwdInterface",
    "MoEResidualMergeCall",
    "MoEResidualMergeFwdInterface",
    "NGramHashCall",
    "NGramHashFwdInterface",
    "ResidualStreamInjectCall",
    "ResidualStreamInjectFwdInterface",
]


@dataclass(frozen=True)
class GatedResidualMixCall(CallSpec):
    """``batch`` tokens of ``streams`` residual streams ``hidden`` wide, mixed at ``rank``."""

    batch: int = 0
    streams: int = 0
    hidden: int = 0
    rank: int = 0
    eps: float = 1e-6


class GatedResidualMixFwdInterface(KernelInterface):
    """Grouped RMSNorm, low-rank stream mixing and raw injection logits."""

    request = GatedResidualMixCall

    @abstractmethod
    def forward(
        self,
        residual: torch.Tensor,
        norm_weight: torch.Tensor,
        joint_weight: torch.Tensor,
        up_weight: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Mix the streams into one input.

        Every tensor is contiguous and bfloat16. ``B``, ``S``, ``D``, ``R`` are ``call.batch``,
        ``call.streams``, ``call.hidden``, ``call.rank``.

        Args:
            residual: ``[B, S * D]``.
            norm_weight: ``[S, D]``.
            joint_weight: ``[R + S, S * D]``.
            up_weight: ``[S * D, R]``.

        Returns:
            New ``[B, D]`` mixed input and ``[B, S]`` raw injection logits.
        """


@dataclass(frozen=True)
class GatedResidualProjectionCall(CallSpec):
    """``batch`` branches ``branch_width`` wide projected into ``streams`` streams ``hidden``
    wide.
    """

    batch: int = 0
    streams: int = 0
    hidden: int = 0
    branch_width: int = 0


class GatedResidualProjectionFwdInterface(KernelInterface):
    """Branch projection injected into the gated residual streams."""

    request = GatedResidualProjectionCall

    @abstractmethod
    def forward(
        self,
        branch: torch.Tensor,
        weight: torch.Tensor,
        residual: torch.Tensor,
        logits: torch.Tensor,
    ) -> torch.Tensor:
        """Project the branch and inject it into the streams.

        Every tensor is contiguous and bfloat16. ``B``, ``S``, ``D``, ``K`` are ``call.batch``,
        ``call.streams``, ``call.hidden``, ``call.branch_width``.

        Args:
            branch: ``[B, K]``.
            weight: ``[D, K]``.
            residual: ``[B, S * D]``.
            logits: ``[B, S]`` raw injection logits.

        Returns:
            New ``[B, S * D]`` residual streams.
        """


@dataclass(frozen=True)
class FusedGatedDeltaNetDecodeCall(CallSpec):
    """``batch`` inputs ``hidden`` wide projected to ``projected`` columns, ``channels`` of them
    convolved, over ``heads`` recurrent states ``head_dim`` square.
    """

    batch: int = 0
    hidden: int = 0
    projected: int = 0
    channels: int = 0
    heads: int = 0
    head_dim: int = 0
    eps: float = 1e-6


class FusedGatedDeltaNetDecodeFwdInterface(KernelInterface):
    """One projected Gated DeltaNet step over its convolution and recurrent states."""

    request = FusedGatedDeltaNetDecodeCall

    @abstractmethod
    def forward(
        self,
        x: torch.Tensor,
        in_weight: torch.Tensor,
        conv_weight: torch.Tensor,
        conv_state: torch.Tensor,
        state: torch.Tensor,
        a_log: torch.Tensor,
        dt_bias: torch.Tensor,
        norm_weight: torch.Tensor,
    ) -> torch.Tensor:
        """Run one step; only *conv_state* and *state* are written in place.

        Every tensor is contiguous, bfloat16 where no dtype is given. ``B``, ``D``, ``P``, ``C``,
        ``H``, ``K`` are ``call.batch``, ``call.hidden``, ``call.projected``, ``call.channels``,
        ``call.heads``, ``call.head_dim``.

        Args:
            x: ``[B, D]``.
            in_weight: ``[P, D]``.
            conv_weight: ``[C, 4]``.
            conv_state: ``[B, C, 3]``.
            state: float32 ``[B, H, K, K]``.
            a_log: float32 ``[H]``.
            dt_bias: float32 ``[H]``.
            norm_weight: ``[H * K]``.

        Returns:
            New ``[B, H * K]`` gated, normalized output.
        """


@dataclass(frozen=True)
class MoEResidualMergeCall(CallSpec):
    """``batch`` expert outputs ``hidden`` wide merged into ``streams`` residual streams."""

    batch: int = 0
    streams: int = 0
    hidden: int = 0


class MoEResidualMergeFwdInterface(KernelInterface):
    """Shared and routed expert outputs merged and injected into the residual streams."""

    request = MoEResidualMergeCall

    @abstractmethod
    def forward(
        self,
        shared: torch.Tensor,
        routed: torch.Tensor,
        shared_logit: torch.Tensor,
        logits: torch.Tensor,
        residual: torch.Tensor,
    ) -> torch.Tensor:
        """Merge the expert outputs and inject them.

        Every tensor is contiguous and bfloat16. ``B``, ``S``, ``D`` are ``call.batch``,
        ``call.streams``, ``call.hidden``.

        Args:
            shared: ``[B, D]``.
            routed: ``[B, D]``.
            shared_logit: ``[B, 1]``.
            logits: ``[B, S]`` raw injection logits.
            residual: ``[B, S * D]``.

        Returns:
            New ``[B, S * D]`` residual streams.
        """


@dataclass(frozen=True)
class GatedStreamMeanCall(CallSpec):
    """Token count, number of residual streams and per-stream width."""

    tokens: int = 0
    streams: int = 0
    hidden: int = 0


class GatedStreamMeanFwdInterface(KernelInterface):
    """Round sigmoid and product separately to BF16 before averaging in FP32."""

    request = GatedStreamMeanCall

    @abstractmethod
    def forward(self, logits: torch.Tensor, values: torch.Tensor) -> torch.Tensor:
        """Return a new bfloat16 ``[call.tokens, call.hidden]`` tensor.

        *logits* and *values* are contiguous bfloat16
        ``[call.tokens, call.streams, call.hidden]`` tensors; neither is written.
        """


@dataclass(frozen=True)
class IndexedAttentionDecodeCall(CallSpec):
    """One decode step over a cache of ``capacity`` rows, ``slots`` selected blocks a request."""

    batch: int = 0
    heads: int = 0
    kv_heads: int = 0
    dim: int = 0
    slots: int = 0
    capacity: int = 0


class IndexedAttentionDecodeFwdInterface(KernelInterface):
    """Append one KV row, attend to selected four-token blocks and gate the result."""

    request = IndexedAttentionDecodeCall

    @abstractmethod
    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        gate: torch.Tensor,
        blocks: torch.Tensor,
        position: torch.Tensor,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
    ) -> torch.Tensor:
        """Write *k* and *v* into the caches at *position*, then attend to the selected blocks.

        Every tensor is contiguous, bfloat16 where no dtype is given; only the caches are written
        in place. ``B``, ``H``, ``Hkv``, ``D``, ``C`` are ``call.batch``, ``call.heads``,
        ``call.kv_heads``, ``call.dim``, ``call.capacity``.

        Args:
            q: ``[B, H, D]``.
            k: ``[B, Hkv, D]``.
            v: ``[B, Hkv, D]``.
            gate: ``[B, H, D]``.
            blocks: int32 ``[B, call.slots]`` four-token block indices, ``-1`` for none.
            position: int64 ``[B]`` in ``[0, C)``.
            k_cache: ``[B, C, Hkv, D]``.
            v_cache: ``[B, C, Hkv, D]``.

        Returns:
            New ``[B, H, D]`` output.
        """


@dataclass(frozen=True)
class IndexedMoEResidualCall(CallSpec):
    """One shared expert follows the routed experts in both weight tensors."""

    batch: int = 0
    hidden: int = 0
    ffn: int = 0
    experts: int = 0
    top_k: int = 0
    streams: int = 0


class IndexedMoEResidualFwdInterface(KernelInterface):
    """Selected SwiGLU experts and a gated shared expert injected into the residual streams."""

    request = IndexedMoEResidualCall

    @abstractmethod
    def forward(
        self,
        x: torch.Tensor,
        gate_up: torch.Tensor,
        down: torch.Tensor,
        weights: torch.Tensor,
        ids: torch.Tensor,
        shared_logit: torch.Tensor,
        logits: torch.Tensor,
        residual: torch.Tensor,
    ) -> torch.Tensor:
        """Apply each row's experts and inject the result.

        Every tensor is contiguous, bfloat16 where no dtype is given. ``B``, ``D``, ``F``, ``E``,
        ``K``, ``S`` are ``call.batch``, ``call.hidden``, ``call.ffn``, ``call.experts``,
        ``call.top_k``, ``call.streams``.

        Args:
            x: ``[B, D]``.
            gate_up: ``[E, 2 * F, D]``.
            down: ``[E, D, F]``.
            weights: float32 ``[B, K]`` route weights.
            ids: int32 ``[B, K]`` routed experts.
            shared_logit: ``[B, 1]``.
            logits: ``[B, S]`` raw injection logits.
            residual: ``[B, S * D]``.

        Returns:
            New ``[B, S * D]`` residual streams.
        """


@dataclass(frozen=True)
class NGramHashCall(CallSpec):
    """One n-gram hash; the metadata values are device data."""

    width: int = 0
    row_stride: int = 0
    col_stride: int = 0
    order: int = 0
    heads: int = 0
    eos: int = 0
    packed: bool = False
    slotted: bool = False
    rollback: bool = False


class NGramHashFwdInterface(KernelInterface):
    """Hash tokens and update the addressed context rows in place."""

    request = NGramHashCall

    @abstractmethod
    def forward(
        self,
        input_ids: torch.Tensor,
        context: torch.Tensor,
        multipliers: torch.Tensor,
        primes: torch.Tensor,
        offsets: torch.Tensor,
        cu_seqlens: torch.Tensor | None = None,
        context_indices: torch.Tensor | None = None,
        num_accepted_tokens: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Hash each token's n-grams and commit the tokens to the context.

        Every tensor but *context* is contiguous. Hashing reads the history from before the call.
        ``B`` is the number of sequences.

        Args:
            input_ids: int64 ``[B, L]``, or ``[T]`` when ``call.packed``.
            context: int64 ``[slots, call.width]`` raw tokens, oldest first, at the call's
                strides; written in place. ``slots`` is ``B`` unless ``call.slotted``.
            multipliers: int64 ``[call.order]``.
            primes: int64 ``[call.heads]`` divisors.
            offsets: int64 ``[call.heads]``, added to each head's ids.
            cu_seqlens: int32 ``[B + 1]`` offsets, passed exactly when ``call.packed``.
            context_indices: int32 ``[B]`` distinct context rows, passed exactly when
                ``call.slotted``.
            num_accepted_tokens: int32 ``[B]``, passed exactly when ``call.rollback``. A row's
                history then starts at its count minus one, and its last ``call.order - 2``
                tokens and every input token are kept; otherwise the last ``call.order - 1``
                tokens are.

        Returns:
            New int64 ``[*input_ids.shape, call.heads]`` ids.
        """


@dataclass(frozen=True)
class ResidualStreamInjectCall(CallSpec):
    """Token count, number of residual streams and per-stream width."""

    tokens: int = 0
    streams: int = 0
    hidden: int = 0


class ResidualStreamInjectFwdInterface(KernelInterface):
    """Add a branch scaled by a distinct weight for each token and stream."""

    request = ResidualStreamInjectCall

    @abstractmethod
    def forward(
        self, residual: torch.Tensor, branch: torch.Tensor, injection: torch.Tensor
    ) -> torch.Tensor:
        """Return a new bfloat16 tensor shaped like *residual*, rounding the product before the
        addition.

        Every tensor is contiguous bfloat16, and none is written: *residual* is
        ``[call.tokens, call.streams, call.hidden]``, *branch* ``[call.tokens, call.hidden]`` and
        *injection* ``[call.tokens, call.streams, 1]``.
        """


@dataclass(frozen=True)
class HyperConnectionPreCall(CallSpec):
    """One pre step over ``n`` streams of ``c`` channels a token.

    ``broadcast`` states that the residual's stream axis has stride 0, as a residual expanded
    from one stream has. One kernel serves every nonzero token count ``*S``.
    """

    n: int = 0
    c: int = 0
    broadcast: bool = False
    rms_eps: float = 0.0
    hc_pre_eps: float = 0.0
    hc_sinkhorn_eps: float = 0.0
    hc_post_mult_value: float = 0.0
    sinkhorn_repeat: int = 0


class HyperConnectionPreFwdInterface(KernelInterface):
    """The manifold hyper-connection pre step: the block input and the post and comb mixes."""

    request = HyperConnectionPreCall

    @abstractmethod
    def forward(
        self,
        residual: torch.Tensor,
        fn: torch.Tensor,
        hc_scale: torch.Tensor,
        hc_base: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Mix the streams down to the block input.

        Args:
            residual: bfloat16 ``[*S, call.n, call.c]`` of any strides and at least one
                token; with ``call.broadcast`` its stream axis has stride 0 and only the first
                stream is read.
            fn: float32 ``(call.n * call.n + 2 * call.n, call.n * call.c)``, contiguous.
            hc_scale: float32 ``(3,)``, contiguous.
            hc_base: float32 ``(call.n * call.n + 2 * call.n,)``, contiguous.

        Returns:
            New contiguous float32 ``post_mix`` ``[*S, call.n, 1]``, float32 ``comb_mix``
            ``[*S, call.n, call.n]`` and bfloat16 ``layer_input`` ``[*S, call.c]``.
        """


@dataclass(frozen=True)
class HyperConnectionPostCall(CallSpec):
    """One manifold hyper-connection post mix of ``n`` streams of ``c`` columns a token.

    One kernel serves every token count ``*S``.
    """

    n: int = 0
    c: int = 0
    mix_dtype: torch.dtype = torch.float32


class HyperConnectionPostFwdInterface(KernelInterface):
    """The block output and the residual streams mixed into ``n`` new streams."""

    request = HyperConnectionPostCall

    @abstractmethod
    def forward(
        self,
        x: torch.Tensor,
        residual: torch.Tensor,
        post_layer_mix: torch.Tensor,
        comb_res_mix: torch.Tensor,
    ) -> torch.Tensor:
        """Mix each token's block output into its residual streams.

        Stream ``j`` of the output is ``post_layer_mix[j] * x + sum_i comb_res_mix[i, j] *
        residual[i]``, summed in float32 and rounded once to bfloat16.

        Args:
            x: ``[*S, call.c]`` bfloat16, contiguous.
            residual: ``[*S, call.n, call.c]`` bfloat16, contiguous.
            post_layer_mix: ``[*S, call.n, 1]`` in ``call.mix_dtype``, contiguous.
            comb_res_mix: ``[*S, call.n, call.n]`` in ``call.mix_dtype``, contiguous.

        Returns:
            A new contiguous ``[*S, call.n, call.c]`` bfloat16 tensor.
        """


@dataclass(frozen=True)
class HyperConnectionPostPreCall(CallSpec):
    """One seam between two blocks over ``n`` streams of ``c`` channels a token: the post mix
    of a block's output, the next block's pre step on the new streams and its input RMSNorm,
    with the constants the op fixed at construction. The mixes are read and written in
    ``mix_dtype``.

    One kernel serves every nonzero token count ``*S``.
    """

    n: int = 0
    c: int = 0
    mix_dtype: torch.dtype = torch.float32
    rms_eps: float = 0.0
    hc_pre_eps: float = 0.0
    hc_sinkhorn_eps: float = 0.0
    hc_post_mult_value: float = 0.0
    sinkhorn_repeat: int = 0
    norm_eps: float = 0.0
    # Whether the op asks for programmatic dependent launch (see HyperConnectionPostPreFwdOp).
    pdl: bool = False


class HyperConnectionPostPreFwdInterface(KernelInterface):
    """The post mix of one block, the pre step of the next on the streams it made and that
    block's input RMSNorm.
    """

    request = HyperConnectionPostPreCall

    @abstractmethod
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
        """Mix the block output into the streams, then mix the new streams down to the next
        block's normalized input.

        Every tensor is contiguous.

        Args:
            x: bfloat16 ``[*S, call.c]`` with at least one token.
            residual: bfloat16 ``[*S, call.n, call.c]``.
            post_layer_mix: ``[*S, call.n, 1]`` in ``call.mix_dtype``.
            comb_res_mix: ``[*S, call.n, call.n]`` in ``call.mix_dtype``.
            fn: float32 ``(call.n * call.n + 2 * call.n, call.n * call.c)``.
            hc_scale: float32 ``(3,)``.
            hc_base: float32 ``(call.n * call.n + 2 * call.n,)``.
            norm_weight: bfloat16 ``(call.c,)``.

        Returns:
            New contiguous bfloat16 ``residual_out`` ``[*S, call.n, call.c]``, ``post_mix``
            ``[*S, call.n, 1]`` and ``comb_mix`` ``[*S, call.n, call.n]`` in
            ``call.mix_dtype``, and bfloat16 ``layer_input`` ``[*S, call.c]``.
        """


@dataclass(frozen=True)
class HyperConnectionHeadCall(CallSpec):
    """One manifold hyper-connection head collapse of ``n`` streams of ``c`` columns a token.

    One kernel serves every token count ``*S``.
    """

    n: int = 0
    c: int = 0
    rms_norm_eps: float = 1e-6
    hc_eps: float = 1e-6


class HyperConnectionHeadFwdInterface(KernelInterface):
    """The ``n`` residual streams collapsed into one under weights computed from them."""

    request = HyperConnectionHeadCall

    @abstractmethod
    def forward(
        self,
        hidden_states: torch.Tensor,
        hc_fn: torch.Tensor,
        hc_scale: torch.Tensor,
        hc_base: torch.Tensor,
    ) -> torch.Tensor:
        """Collapse each token's streams into one.

        Per token, with ``x`` the streams flattened to ``n * c`` float32 values, ``pre =
        sigmoid((x @ hc_fn^T) * rsqrt(mean(x^2) + call.rms_norm_eps) * hc_scale + hc_base) +
        call.hc_eps``, and the output is ``sum_i pre_i * hidden_states_i``, rounded once to
        bfloat16.

        Args:
            hidden_states: ``[*S, call.n, call.c]`` bfloat16, contiguous.
            hc_fn: ``[call.n, call.n * call.c]`` float32, contiguous.
            hc_scale: ``[1]`` float32.
            hc_base: ``[call.n]`` float32.

        Returns:
            A new contiguous ``[*S, call.c]`` bfloat16 tensor.
        """

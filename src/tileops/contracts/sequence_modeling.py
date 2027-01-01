"""Call records and interfaces of the gated residual, indexed expert, n-gram, residual stream and
manifold hyper-connection kernels.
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
        """Return two BF16 tensors [B,D] and [B,S], mixed input and raw injection logits; no read-only input is modified."""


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
        """Return BF16 residual [B,S*D] after projection and gated injection; no read-only input is modified."""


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
        """Return BF16 gated normalized output [B,H*K]; update both states in place; no read-only input is modified."""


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
        """Return BF16 residual [B,S*D] after shared/routed merge and gated injection; no read-only input is modified."""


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
        """Read BF16 logits and values [T,S,D] and return a fresh BF16 tensor [T,D]."""


@dataclass(frozen=True)
class IndexedAttentionDecodeCall(CallSpec):
    """The program specializes on head layout and selection width, not cache capacity."""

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
        """Update both caches at position and return BF16 [B,H,D]."""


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
    """Apply selected SwiGLU experts, gate the shared expert and update residuals."""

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
        """Return BF16 residual streams [1,S*D] using the supplied route weights and IDs."""


@dataclass(frozen=True)
class NGramHashCall(CallSpec):
    """Static hash and context layout facts; metadata values stay on device."""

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
        """Return int64 ids with a final heads axis on call.device.

        Read-only tensors are contiguous. Context retains the strides in the call
        and is written in place. Optional int32 metadata has the manifest shapes;
        context indices are distinct. Hashing reads the pre-call history, then
        the context commits the ordinary tail or speculative history window.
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
        """Return a fresh [T,S,D] tensor, rounding the product before addition."""


@dataclass(frozen=True)
class HyperConnectionPreCall(CallSpec):
    """One pre step over ``n`` streams of ``c`` channels a token, with the constants the op
    fixed at construction.

    ``broadcast`` states that the residual's stream axis has stride 0, as a residual expanded
    from one stream has. The token axes ``*S`` are not part of the call: one kernel serves
    any nonzero token count.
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
        """Mix the streams down to the block input; nothing is written in place.

        Every tensor is on ``call.device``.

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

    The token axes ``*S`` are not part of the call: one kernel serves any token count.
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
        residual[i]``, summed in float32 and rounded once to bfloat16. Nothing is written in
        place, and the output aliases no input.

        Args:
            x: ``[*S, call.c]`` bfloat16, contiguous.
            residual: ``[*S, call.n, call.c]`` bfloat16, contiguous.
            post_layer_mix: ``[*S, call.n, 1]`` in ``call.mix_dtype``, contiguous.
            comb_res_mix: ``[*S, call.n, call.n]`` in ``call.mix_dtype``, contiguous.

        Returns:
            A new contiguous ``[*S, call.n, call.c]`` bfloat16 tensor on ``call.device``.
        """


@dataclass(frozen=True)
class HyperConnectionPostPreCall(CallSpec):
    """One seam between two blocks over ``n`` streams of ``c`` channels a token: the post mix
    of a block's output, the next block's pre step on the new streams and its input RMSNorm,
    with the constants the op fixed at construction. The mixes are read and written in
    ``mix_dtype``.

    The token axes ``*S`` are not part of the call: one kernel serves any nonzero token count.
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
        block's normalized input; nothing is written in place.

        Every tensor is on ``call.device`` and contiguous.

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

    The token axes ``*S`` are not part of the call: one kernel serves any token count.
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

        Per token, with ``x`` the streams flattened to ``n * c`` float32 values,
        ``pre = sigmoid((x @ hc_fn^T) * rsqrt(mean(x^2) + call.rms_norm_eps) * hc_scale +
        hc_base) + call.hc_eps``, and the output is ``sum_i pre_i * hidden_states_i``,
        rounded once to bfloat16. Nothing is written in place, and the output aliases no
        input.

        Args:
            hidden_states: ``[*S, call.n, call.c]`` bfloat16, contiguous.
            hc_fn: ``[call.n, call.n * call.c]`` float32, contiguous.
            hc_scale: ``[1]`` float32.
            hc_base: ``[call.n]`` float32.

        Returns:
            A new contiguous ``[*S, call.c]`` bfloat16 tensor on ``call.device``.
        """

"""Call records and interfaces of the gated residual, indexed expert, n-gram and residual
stream kernels."""

from abc import abstractmethod
from dataclasses import dataclass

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
    def forward(self, residual, norm_weight, joint_weight, up_weight):
        """Return two BF16 tensors [B,D] and [B,S], mixed input and raw injection logits; no read-only input is modified."""


@dataclass(frozen=True)
class GatedResidualProjectionCall(CallSpec):
    """``batch`` branches ``branch_width`` wide projected into ``streams`` streams ``hidden``
    wide."""

    batch: int = 0
    streams: int = 0
    hidden: int = 0
    branch_width: int = 0


class GatedResidualProjectionFwdInterface(KernelInterface):
    """Branch projection injected into the gated residual streams."""

    request = GatedResidualProjectionCall

    @abstractmethod
    def forward(self, branch, weight, residual, logits):
        """Return BF16 residual [B,S*D] after projection and gated injection; no read-only input is modified."""


@dataclass(frozen=True)
class FusedGatedDeltaNetDecodeCall(CallSpec):
    """``batch`` inputs ``hidden`` wide projected to ``projected`` columns, ``channels`` of them
    convolved, over ``heads`` recurrent states ``head_dim`` square."""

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
    def forward(self, x, in_weight, conv_weight, conv_state, state, a_log, dt_bias, norm_weight):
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
    def forward(self, shared, routed, shared_logit, logits, residual):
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
    def forward(self, logits, values):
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
    def forward(self, q, k, v, gate, blocks, position, k_cache, v_cache):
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
    def forward(self, x, gate_up, down, weights, ids, shared_logit, logits, residual):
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
        input_ids,
        context,
        multipliers,
        primes,
        offsets,
        cu_seqlens=None,
        context_indices=None,
        num_accepted_tokens=None,
    ):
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
    def forward(self, residual, branch, injection):
        """Return a fresh [T,S,D] tensor, rounding the product before addition."""

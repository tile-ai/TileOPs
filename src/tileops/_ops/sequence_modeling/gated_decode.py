"""Public compositions for single-token gated residual decoder paths."""

from collections.abc import Mapping
from typing import ClassVar

import torch

from tileops._kernels.kernel_base import KernelInterface
from tileops._ops.op_base import Op
from tileops.backend import Target
from tileops.contracts.sequence_modeling import (
    FusedGatedDeltaNetDecodeCall,
    FusedGatedDeltaNetDecodeFwdInterface,
    GatedResidualMixCall,
    GatedResidualMixFwdInterface,
    GatedResidualProjectionCall,
    GatedResidualProjectionFwdInterface,
    IndexedMoEResidualCall,
    IndexedMoEResidualFwdInterface,
    MoEResidualMergeCall,
    MoEResidualMergeFwdInterface,
)

__all__ = [
    "FusedGatedDeltaNetDecodeFwdOp",
    "GatedResidualMixFwdOp",
    "GatedResidualProjectionFwdOp",
    "IndexedMoEResidualFwdOp",
    "MoEResidualMergeFwdOp",
]


class GatedResidualMixFwdOp(Op):
    """Group RMSNorm with ``1 + weight``, low-rank sigmoid mixing and injection logits.

    ``joint_weight`` stacks the Down rows and the injection rows, already scaled by ``1 / S``.
    Down, SiLU, Up, sigmoid and the elementwise product each round to BF16 before the stream
    average. The logits are raw BF16; consumers apply ``2 * sigmoid(logits)``.

    Serves single-token calls on SM90 with four streams, ``D`` a multiple of 512 from 512 to
    4096, ``R`` a multiple of 64 from 64 to 512, and 132 SMs. Other calls raise
    ``OpNotAvailableError``.
    """

    interfaces: ClassVar[Mapping[str, type[KernelInterface]]] = {
        "gated_decode": GatedResidualMixFwdInterface
    }

    def __init__(self, eps: float = 1e-6, *, target: Target = None):
        """Build the operator; tensor dimensions are resolved at each call.

        Args:
            eps: Positive RMS normalization epsilon.
            target: Which set of kernels serves this op — a target name, ``BUILTIN``
                for the in-tree kernels, or ``None`` to decide from the input device.
        """
        self.eps = eps
        super().__init__(target=target)

    def forward(
        self,
        residual: torch.Tensor,
        norm_weight: torch.Tensor,
        joint_weight: torch.Tensor,
        up_weight: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Normalize and mix the residual streams of one token.

        Args:
            residual: BF16 residual streams ``[B, S * D]``.
            norm_weight: BF16 normalization weights ``[S, D]``.
            joint_weight: BF16 stacked Down and injection weights ``[R + S, S * D]``.
            up_weight: BF16 mixing projection ``[S * D, R]``.

        Returns:
            mixed: BF16 mixed input ``[B, D]``.
            logits: BF16 raw injection logits ``[B, S]``.
        """
        return self.kernel_for(
            "gated_decode",
            lambda: GatedResidualMixCall(
                device=residual.device,
                batch=residual.shape[0],
                streams=norm_weight.shape[0],
                hidden=norm_weight.shape[1],
                rank=up_weight.shape[1],
                eps=self.eps,
            ),
        )(residual, norm_weight, joint_weight, up_weight)


class GatedResidualProjectionFwdOp(Op):
    """Project a branch and inject it into gated residual streams.

    The projection, ``sigmoid(logits)``, the doubled gates and the scaled updates each round to
    BF16 before the residual addition.

    Serves single-token BF16 calls on SM90 with ``D`` a multiple of four. Other calls raise
    ``OpNotAvailableError``.
    """

    interfaces: ClassVar[Mapping[str, type[KernelInterface]]] = {
        "gated_decode": GatedResidualProjectionFwdInterface
    }

    def __init__(self, *, target: Target = None):
        """Build the operator; tensor dimensions are resolved at each call.

        Args:
            target: Which set of kernels serves this op — a target name, ``BUILTIN``
                for the in-tree kernels, or ``None`` to decide from the input device.
        """
        super().__init__(target=target)

    def forward(
        self,
        branch: torch.Tensor,
        weight: torch.Tensor,
        residual: torch.Tensor,
        logits: torch.Tensor,
    ) -> torch.Tensor:
        """Project a branch and inject it into the residual streams.

        Args:
            branch: BF16 branch ``[B, K]``.
            weight: BF16 output projection ``[D, K]``.
            residual: BF16 residual streams ``[B, S * D]``.
            logits: BF16 injection logits ``[B, S]``.

        Returns:
            BF16 residual ``[B, S * D]`` after projection and gated injection.
        """
        return self.kernel_for(
            "gated_decode",
            lambda: GatedResidualProjectionCall(
                device=branch.device,
                batch=branch.shape[0],
                streams=logits.shape[1],
                hidden=weight.shape[0],
                branch_width=weight.shape[1],
            ),
        )(branch, weight, residual, logits)


class FusedGatedDeltaNetDecodeFwdOp(Op):
    """Project and advance Gated DeltaNet convolution and recurrent states in place.

    Projection rows hold the q, k, v, z, beta and decay inputs. A width-four depthwise
    convolution and SiLU feed q, k and v, with L2 normalization of q and k. The recurrent state
    is FP32. The recurrent output rounds to BF16, then the output RMSNorm and ``sigmoid(z)`` round
    once to BF16. The convolution history stores raw projections.

    Serves single-token BF16 calls on SM90 with ``D`` a multiple of eight, even ``H`` and
    ``K = 128``. Other calls raise ``OpNotAvailableError``.
    """

    interfaces: ClassVar[Mapping[str, type[KernelInterface]]] = {
        "gated_decode": FusedGatedDeltaNetDecodeFwdInterface
    }

    def __init__(self, eps: float = 1e-6, *, target: Target = None):
        """Build the operator; tensor dimensions are resolved at each call.

        Args:
            eps: Positive RMS normalization epsilon.
            target: Which set of kernels serves this op — a target name, ``BUILTIN``
                for the in-tree kernels, or ``None`` to decide from the input device.
        """
        self.eps = eps
        super().__init__(target=target)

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
        """Advance one Gated DeltaNet decode step.

        Args:
            x: BF16 input ``[B, D]``.
            in_weight: BF16 packed input projection ``[P, D]``.
            conv_weight: BF16 depthwise weights ``[C, 4]``, oldest tap first.
            conv_state: BF16 history ``[B, C, 3]``, updated in place.
            state: FP32 recurrent state ``[B, H, K, K]``, updated in place.
            a_log: FP32 log decay scale ``[H]``.
            dt_bias: FP32 decay bias ``[H]``.
            norm_weight: BF16 normalization weights.

        Returns:
            BF16 gated normalized output ``[B, H * K]``.
        """
        return self.kernel_for(
            "gated_decode",
            lambda: FusedGatedDeltaNetDecodeCall(
                device=x.device,
                batch=x.shape[0],
                hidden=x.shape[1],
                projected=in_weight.shape[0],
                channels=conv_weight.shape[0],
                heads=state.shape[1],
                head_dim=state.shape[2],
                eps=self.eps,
            ),
        )(x, in_weight, conv_weight, conv_state, state, a_log, dt_bias, norm_weight)


class MoEResidualMergeFwdOp(Op):
    """Merge routed and sigmoid-gated shared experts into residual streams.

    The shared sigmoid, the gated shared output, the branch sum, the injection sigmoid, the
    doubled gates and the scaled branch each round to BF16 before the final residual sum.

    Serves single-token BF16 calls on SM90 with ``D`` a multiple of 256. Other calls raise
    ``OpNotAvailableError``.
    """

    interfaces: ClassVar[Mapping[str, type[KernelInterface]]] = {
        "gated_decode": MoEResidualMergeFwdInterface
    }

    def __init__(self, *, target: Target = None):
        """Build the operator; tensor dimensions are resolved at each call.

        Args:
            target: Which set of kernels serves this op — a target name, ``BUILTIN``
                for the in-tree kernels, or ``None`` to decide from the input device.
        """
        super().__init__(target=target)

    def forward(
        self,
        shared: torch.Tensor,
        routed: torch.Tensor,
        shared_logit: torch.Tensor,
        logits: torch.Tensor,
        residual: torch.Tensor,
    ) -> torch.Tensor:
        """Merge the expert outputs and inject them into the residual streams.

        Args:
            shared: BF16 shared expert output ``[B, D]``.
            routed: BF16 routed output ``[B, D]``.
            shared_logit: BF16 shared gate projection ``[B, 1]``.
            logits: BF16 injection logits ``[B, S]``.
            residual: BF16 residual streams ``[B, S * D]``.

        Returns:
            BF16 residual ``[B, S * D]`` after the merge and gated injection.
        """
        return self.kernel_for(
            "gated_decode",
            lambda: MoEResidualMergeCall(
                device=shared.device,
                batch=shared.shape[0],
                streams=logits.shape[1],
                hidden=shared.shape[1],
            ),
        )(shared, routed, shared_logit, logits, residual)


class IndexedMoEResidualFwdOp(Op):
    """Decode routed experts and a shared expert, then inject their sum into residual streams.

    The last entry of each expert bank is the shared expert. The routed projections feed FP32
    SwiGLU inputs; the shared gate and up round to BF16 first. Down outputs round to BF16 before
    the FP32 weighted sum. The residual update follows ``MoEResidualMergeFwdOp``.

    Serves ``B = 1`` on SM90 with ``D`` a multiple of 256 and ``F`` a multiple of 128. Other
    calls raise ``OpNotAvailableError``.
    """

    interfaces: ClassVar[Mapping[str, type[KernelInterface]]] = {
        "indexed": IndexedMoEResidualFwdInterface
    }

    def __init__(self, *, target: Target = None):
        """Build an indexed expert residual operator.

        Args:
            target: Which set of kernels serves this op — a target name, ``BUILTIN``
                for the in-tree kernels, or ``None`` to decide from the input device.
        """
        super().__init__(target=target)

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
        """Run the expert projections, routing reduction and gated injection.

        Args:
            x: BF16 mixed input ``[B, D]``.
            gate_up: BF16 expert weights ``[E, 2 * F, D]`` with gate rows before up rows.
            down: BF16 expert weights ``[E, D, F]``.
            weights: FP32 routing weights ``[B, K]``.
            ids: Int32 routed expert indices ``[B, K]`` in ``[0, E - 1)``.
            shared_logit: BF16 shared gate projection ``[B, 1]``.
            logits: BF16 injection logits ``[B, S]``.
            residual: BF16 residual streams ``[B, S * D]``.

        Returns:
            Updated BF16 residual streams ``[B, S * D]``.
        """
        return self.kernel_for(
            "indexed",
            lambda: IndexedMoEResidualCall(
                device=x.device,
                batch=x.shape[0],
                hidden=x.shape[1],
                ffn=down.shape[2],
                experts=down.shape[0],
                top_k=ids.shape[1],
                streams=logits.shape[1],
            ),
        )(x, gate_up, down, weights, ids, shared_logit, logits, residual)

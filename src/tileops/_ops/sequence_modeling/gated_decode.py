"""Public compositions for single-token gated residual decoder paths."""

from collections.abc import Mapping
from typing import ClassVar

import torch

from tileops._kernels.kernel_base import Kernel, KernelInterface
from tileops._kernels.sequence_modeling.gated_decode import (
    FusedGatedDeltaNetDecodeFwdInterface,
    FusedGatedDeltaNetDecodeKernel,
    GatedDecodeCall,
    GatedResidualMixFwdInterface,
    GatedResidualMixKernel,
    GatedResidualProjectionFwdInterface,
    GatedResidualProjectionKernel,
    MoEResidualMergeFwdInterface,
    MoEResidualMergeKernel,
)
from tileops._ops.op_base import Op
from tileops.backend import Target

__all__ = [
    "FusedGatedDeltaNetDecodeFwdOp",
    "GatedResidualMixFwdOp",
    "GatedResidualProjectionFwdOp",
    "MoEResidualMergeFwdOp",
]


class GatedResidualMixFwdOp(Op):
    """Group RMSNorm with 1 + weight, low-rank sigmoid mixing and injection logits.

    joint_weight stacks Down rows and injection rows, already scaled by 1/S.
    Down, SiLU, Up, sigmoid and elementwise product each round to BF16 before
    stream averaging. Logits are raw BF16; consumers apply 2 * sigmoid(logits).

    The SM90 single-token implementation supports four streams, D divisible by
    512 from 512 to 4096, and R divisible by 64 from 64 to 512. Cooperative
    residual mix requires 132 SMs; unsupported calls raise OpNotAvailableError.
    """

    kernel_types: ClassVar[Mapping[str, type[Kernel]]] = {"gated_decode": GatedResidualMixKernel}
    interfaces: ClassVar[Mapping[str, type[KernelInterface]]] = {
        "gated_decode": GatedResidualMixFwdInterface
    }

    def __init__(self, eps: float = 1e-6, *, target: Target = None):
        """Build the operator; tensor dimensions are resolved at each call.

        Args:
            eps: Positive RMS normalization epsilon.
            target: Backend target; None selects from the input device.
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
        """Return two BF16 tensors [B,D] and [B,S], mixed input and raw injection logits.

        Args:
            residual: BF16 residual streams [B,S*D].
            norm_weight: BF16 normalization weights.
            joint_weight: BF16 stacked Down and injection weights [R+S,S*D].
            up_weight: BF16 mixing projection [S*D,R].

        Returns:
            two BF16 tensors [B,D] and [B,S], mixed input and raw injection logits.
        """
        return self.kernel_for(
            "gated_decode",
            lambda: GatedDecodeCall(
                device=residual.device,
                shapes=(
                    tuple(residual.shape),
                    tuple(norm_weight.shape),
                    tuple(joint_weight.shape),
                    tuple(up_weight.shape),
                ),
                eps=self.eps,
            ),
        )(residual, norm_weight, joint_weight, up_weight)


class GatedResidualProjectionFwdOp(Op):
    """Project a branch and inject it into gated residual streams.

    Projection, sigmoid(logits), doubled gates and scaled updates each round to
    BF16 before the residual addition. The gate multiplier is two.

    The SM90 implementation supports single-token BF16 calls with D divisible
    by four; unsupported calls raise OpNotAvailableError.
    """

    kernel_types: ClassVar[Mapping[str, type[Kernel]]] = {
        "gated_decode": GatedResidualProjectionKernel
    }
    interfaces: ClassVar[Mapping[str, type[KernelInterface]]] = {
        "gated_decode": GatedResidualProjectionFwdInterface
    }

    def __init__(self, *, target: Target = None):
        """Build the operator; tensor dimensions are resolved at each call.

        Args:
            target: Backend target; None selects from the input device.
        """
        super().__init__(target=target)

    def forward(
        self,
        branch: torch.Tensor,
        weight: torch.Tensor,
        residual: torch.Tensor,
        logits: torch.Tensor,
    ) -> torch.Tensor:
        """Return BF16 residual [B,S*D] after projection and gated injection.

        Args:
            branch: BF16 branch [B,K].
            weight: BF16 output projection [D,K].
            residual: BF16 residual streams [B,S*D].
            logits: BF16 injection logits [B,S].

        Returns:
            BF16 residual [B,S*D] after projection and gated injection.
        """
        return self.kernel_for(
            "gated_decode",
            lambda: GatedDecodeCall(
                device=branch.device,
                shapes=(
                    tuple(branch.shape),
                    tuple(weight.shape),
                    tuple(residual.shape),
                    tuple(logits.shape),
                ),
            ),
        )(branch, weight, residual, logits)


class FusedGatedDeltaNetDecodeFwdOp(Op):
    """Project and advance Gated DeltaNet convolution and recurrent states in place.

    Projection rows contain q, k, v, z, beta and decay inputs. Width-four
    depthwise convolution and SiLU feed q/k/v, with q/k L2 normalization.
    Recurrent state is FP32; output RMSNorm and sigmoid(z) round once to BF16
    after the recurrent output rounds to BF16. Conv history stores raw projections.

    The SM90 implementation supports single-token BF16 calls with D divisible
    by eight, even H and K=128; unsupported calls raise OpNotAvailableError.
    """

    kernel_types: ClassVar[Mapping[str, type[Kernel]]] = {
        "gated_decode": FusedGatedDeltaNetDecodeKernel
    }
    interfaces: ClassVar[Mapping[str, type[KernelInterface]]] = {
        "gated_decode": FusedGatedDeltaNetDecodeFwdInterface
    }

    def __init__(self, eps: float = 1e-6, *, target: Target = None):
        """Build the operator; tensor dimensions are resolved at each call.

        Args:
            eps: Positive RMS normalization epsilon.
            target: Backend target; None selects from the input device.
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
        """Return BF16 gated normalized output [B,H*K]; update both states in place.

        Args:
            x: BF16 input [B,D].
            in_weight: BF16 packed input projection [P,D].
            conv_weight: BF16 depthwise weights [C,4], oldest tap first.
            conv_state: BF16 history [B,C,3], updated in place.
            state: FP32 recurrent state [B,H,K,K], updated in place.
            a_log: FP32 log decay scale [H].
            dt_bias: FP32 decay bias [H].
            norm_weight: BF16 normalization weights.

        Returns:
            BF16 gated normalized output [B,H*K]; update both states in place.
        """
        return self.kernel_for(
            "gated_decode",
            lambda: GatedDecodeCall(
                device=x.device,
                shapes=(
                    tuple(x.shape),
                    tuple(in_weight.shape),
                    tuple(conv_weight.shape),
                    tuple(conv_state.shape),
                    tuple(state.shape),
                    tuple(a_log.shape),
                    tuple(dt_bias.shape),
                    tuple(norm_weight.shape),
                ),
                eps=self.eps,
            ),
        )(x, in_weight, conv_weight, conv_state, state, a_log, dt_bias, norm_weight)


class MoEResidualMergeFwdOp(Op):
    """Merge routed and sigmoid-gated shared experts into residual streams.

    Shared sigmoid, gated shared output, branch sum, injection sigmoid, doubled
    gates and scaled branch each round to BF16 before the final residual sum.

    The SM90 implementation supports single-token BF16 calls with D divisible
    by 256; unsupported calls raise OpNotAvailableError.
    """

    kernel_types: ClassVar[Mapping[str, type[Kernel]]] = {"gated_decode": MoEResidualMergeKernel}
    interfaces: ClassVar[Mapping[str, type[KernelInterface]]] = {
        "gated_decode": MoEResidualMergeFwdInterface
    }

    def __init__(self, *, target: Target = None):
        """Build the operator; tensor dimensions are resolved at each call.

        Args:
            target: Backend target; None selects from the input device.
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
        """Return BF16 residual [B,S*D] after shared/routed merge and gated injection.

        Args:
            shared: BF16 shared expert output [B,D].
            routed: BF16 routed output [B,D].
            shared_logit: BF16 shared gate projection [B,1].
            logits: BF16 injection logits [B,S].
            residual: BF16 residual streams [B,S*D].

        Returns:
            BF16 residual [B,S*D] after shared/routed merge and gated injection.
        """
        return self.kernel_for(
            "gated_decode",
            lambda: GatedDecodeCall(
                device=shared.device,
                shapes=(
                    tuple(shared.shape),
                    tuple(routed.shape),
                    tuple(shared_logit.shape),
                    tuple(logits.shape),
                    tuple(residual.shape),
                ),
            ),
        )(shared, routed, shared_logit, logits, residual)

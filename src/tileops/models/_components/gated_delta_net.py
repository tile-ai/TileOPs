"""Gated DeltaNet token mixer: its ops, its layer, the decoding state a call passes, and its
loader."""

from __future__ import annotations

import dataclasses
from typing import Protocol

import torch

from tileops.gemm import GEMMFwdOp
from tileops.linear_attention import GDNFwdOp
from tileops.mamba import CausalConv1dFwdOp, CausalConv1dUpdateFwdOp
from tileops.models._components.step import Step
from tileops.norm import RMSNormGatedFwdOp

__all__ = [
    "GATED_DELTA_NET_TENSORS",
    "GatedDeltaNet",
    "GatedDeltaNetConfig",
    "GatedDeltaNetOps",
    "GatedDeltaNetState",
    "load_gated_delta_net",
]

# The tensor names load_gated_delta_net reads; a loader checking its input exactly uses them too.
GATED_DELTA_NET_TENSORS = (
    "in_proj_qkv.weight",
    "in_proj_z.weight",
    "in_proj_b.weight",
    "in_proj_a.weight",
    "conv1d.weight",
    "A_log",
    "dt_bias",
    "norm.weight",
    "out_proj.weight",
)


class GatedDeltaNetOps:
    """The ops a Gated DeltaNet layer calls; ``gate_activation`` (``"silu"`` or ``"sigmoid"``)
    is that of its gated output norm, and ``state_v_first`` lays the recurrent state out
    ``[HV, V, K]`` instead of ``[HV, K, V]``."""

    def __init__(
        self, eps: float, value_head_dim: int, gate_activation: str, *, state_v_first: bool
    ) -> None:
        self.gemm = GEMMFwdOp()
        self.gdn_conv = CausalConv1dFwdOp("silu")
        self.gdn_conv_update = CausalConv1dUpdateFwdOp("silu")
        self.gdn = GDNFwdOp(
            use_qk_l2norm_in_kernel=True,
            use_beta_sigmoid_in_kernel=True,
            state_v_first=state_v_first,
            use_gate_in_kernel=True,
        )
        self.gdn_norm = RMSNormGatedFwdOp(
            eps, value_head_dim, norm_before_gate=True, activation=gate_activation
        )


class GatedDeltaNetConfig(Protocol):
    """The config fields that size a Gated DeltaNet layer."""

    linear_num_key_heads: int
    linear_num_value_heads: int
    linear_key_head_dim: int
    linear_value_head_dim: int
    linear_conv_kernel_dim: int


@dataclasses.dataclass(frozen=True)
class GatedDeltaNetState:
    """A Gated DeltaNet layer's decoding states, advanced in place, and the slots a call uses.

    ``conv_state`` is bfloat16 ``[slots, conv channels, conv width - 1]``; ``state`` is float32
    ``[slots, HV, V, K]``, or ``[slots, HV, K, V]`` under ops without ``state_v_first``;
    ``state_slots`` is int32 ``[B]``, each request's slot; ``has_initial_state`` is bool ``[B]``,
    whether a call that is not a decode step continues the request's conv state. A new request's
    slots must hold zeros.
    """

    conv_state: torch.Tensor
    state: torch.Tensor
    state_slots: torch.Tensor
    has_initial_state: torch.Tensor


class GatedDeltaNet:
    """Gated DeltaNet token mixer over the decoding states a call passes.

    ``in_proj`` stacks the rows of HF's ``in_proj_qkv``, ``in_proj_z``, ``in_proj_b`` and
    ``in_proj_a``. ``A_log`` and ``dt_bias`` are float32. ``norm`` is HF's per-head output
    norm weight repeated over the value heads: the norm runs head by head over a token's
    whole row, reading the gate ``z`` where it lies in the projection. A call that is not a
    decode step runs one request.
    """

    @staticmethod
    def states(
        cfg: GatedDeltaNetConfig, layers: int, device: torch.device
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """The zeroed one-slot causal-conv and ``[HV, V, K]`` recurrent states of ``layers``
        Gated DeltaNet layers, each kind one tensor indexed by the layer's rank among them, so
        one fill clears each kind."""
        key_dim = cfg.linear_num_key_heads * cfg.linear_key_head_dim
        conv_dim = 2 * key_dim + cfg.linear_num_value_heads * cfg.linear_value_head_dim
        conv_state = torch.zeros(
            layers, 1, conv_dim, cfg.linear_conv_kernel_dim - 1, dtype=torch.bfloat16, device=device
        )
        state = torch.zeros(
            layers,
            1,
            cfg.linear_num_value_heads,
            cfg.linear_value_head_dim,
            cfg.linear_key_head_dim,
            dtype=torch.float32,
            device=device,
        )
        return conv_state, state

    def __init__(self, cfg: GatedDeltaNetConfig) -> None:
        self.key_dim = cfg.linear_num_key_heads * cfg.linear_key_head_dim
        self.value_dim = cfg.linear_num_value_heads * cfg.linear_value_head_dim
        self.conv_dim = 2 * self.key_dim + self.value_dim
        self.heads = cfg.linear_num_key_heads
        self.value_heads = cfg.linear_num_value_heads
        self.key_head_dim = cfg.linear_key_head_dim
        self.value_head_dim = cfg.linear_value_head_dim
        self.in_proj: torch.Tensor
        self.conv_weight: torch.Tensor
        self.A_log: torch.Tensor
        self.dt_bias: torch.Tensor
        self.norm: torch.Tensor
        self.out_proj: torch.Tensor

    def __call__(
        self, ops: GatedDeltaNetOps, x: torch.Tensor, step: Step, state: GatedDeltaNetState
    ) -> torch.Tensor:
        tokens = x.shape[0]
        if not step.decode and step.cache_seqlens.shape[0] != 1:
            raise ValueError("a call that is not a decode step runs one request")
        h, hv, dk, dv = self.heads, self.value_heads, self.key_head_dim, self.value_head_dim
        proj = ops.gemm(x, self.in_proj)
        mixed, z, b, a = proj.split([self.conv_dim, self.value_dim, hv, hv], dim=-1)
        slots = state.state_slots
        if step.decode:
            mixed = ops.gdn_conv_update(
                mixed, self.conv_weight, state.conv_state, conv_state_indices=slots
            )
            rows, length = tokens, 1
        else:
            mixed = ops.gdn_conv(
                mixed,
                self.conv_weight,
                state.conv_state,
                step.cu_seqlens,
                None,
                state.has_initial_state,
                cache_indices=slots,
            )
            rows, length = 1, tokens
        q, k, v = mixed.split([self.key_dim, self.key_dim, self.value_dim], dim=-1)
        o, _ = ops.gdn(
            q.view(rows, length, h, dk),
            k.view(rows, length, h, dk),
            v.view(rows, length, hv, dv),
            a.view(rows, length, hv),
            b.view(rows, length, hv),
            state.state,
            A_log=self.A_log,
            dt_bias=self.dt_bias,
            state_indices=slots,
        )
        o = ops.gdn_norm(o.view(tokens, self.value_dim), self.norm, None, z)
        return ops.gemm(o, self.out_proj)


def load_gated_delta_net(
    layer: GatedDeltaNet, t: dict[str, torch.Tensor], prefix: str = ""
) -> None:
    """Fill a Gated DeltaNet layer from HF's tensors named ``<prefix><name>``: stack the four
    input projections, keep the decay parameters float32 and repeat the per-head norm weight."""
    w = {name: t.pop(f"{prefix}{name}") for name in GATED_DELTA_NET_TENSORS}
    layer.in_proj = torch.cat([w[f"in_proj_{p}.weight"] for p in ("qkv", "z", "b", "a")])
    layer.conv_weight = w["conv1d.weight"].squeeze(1)
    layer.A_log = w["A_log"].float()
    layer.dt_bias = w["dt_bias"].float()
    layer.norm = w["norm.weight"].repeat(layer.value_heads)
    layer.out_proj = w["out_proj.weight"]

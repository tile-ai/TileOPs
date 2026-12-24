"""Qwen3.8-27B causal language model (text only) composed from TileOPs ops."""

from __future__ import annotations

import torch

from tileops.gemm import GEMMFwdOp
from tileops.models._components.hybrid_decoder import HybridDecoder, HybridOps
from tileops.models.qwen3_8.config import Qwen3_8Config

__all__ = ["ModelOps", "Qwen3_8ForCausalLM", "SwiGLU"]


class ModelOps(HybridOps):
    """The hybrid decoder's ops and the SwiGLU MLP's gate-up projection."""

    def __init__(self, cfg: Qwen3_8Config) -> None:
        super().__init__(cfg)
        self.gemm_silu_and_mul = GEMMFwdOp(activation="silu_and_mul")


class SwiGLU:
    """Dense SwiGLU MLP; ``gate_up_proj`` stacks HF's ``gate_proj`` rows, then ``up_proj``'s."""

    def __init__(self, cfg: Qwen3_8Config) -> None:
        self.gate_up_proj: torch.Tensor
        self.down_proj: torch.Tensor

    def __call__(self, ops: ModelOps, x: torch.Tensor) -> torch.Tensor:
        return ops.gemm(ops.gemm_silu_and_mul(x, self.gate_up_proj), self.down_proj)


class Qwen3_8ForCausalLM(HybridDecoder):
    """Qwen3.8-27B text decoder: a hybrid decoder with a dense SwiGLU MLP in every layer."""

    _config_type = Qwen3_8Config
    _ops_type = ModelOps
    _mlp_type = SwiGLU

    @staticmethod
    def _load_mlp(mlp: SwiGLU, t: dict[str, torch.Tensor]) -> None:
        """Pop the MLP's tensors from its layer's ``t``, named relative to ``layers.<i>.``."""
        mlp.gate_up_proj = torch.cat([t.pop("mlp.gate_proj.weight"), t.pop("mlp.up_proj.weight")])
        mlp.down_proj = t.pop("mlp.down_proj.weight")

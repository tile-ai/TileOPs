"""Bfloat16 routed SwiGLU experts with a sigmoid-gated shared expert, and its loader."""

from __future__ import annotations

from typing import Any, Protocol

import torch

__all__ = ["MoE", "MoEConfig", "load_moe"]


class MoEConfig(Protocol):
    """The config field a :class:`MoE` checks its input against."""

    hidden_size: int


class MoE:
    """Bfloat16 routed SwiGLU experts plus a sigmoid-gated shared expert.

    The router projects to bfloat16 before softmax and top-k. Expert weights store
    gate rows before up rows, [experts, 2 * intermediate, hidden]. A call takes and returns
    [tokens, hidden] and reads the model's ops ``moe``, ``gemm``, ``sigmoid``, ``add`` and
    ``mul``.
    """

    def __init__(self, cfg: MoEConfig):
        self.cfg = cfg
        self.gate: torch.Tensor
        self.gate_up: torch.Tensor
        self.down: torch.Tensor
        self.shared_gate_up: torch.Tensor
        self.shared_down: torch.Tensor
        self.shared_gate: torch.Tensor

    def __call__(self, ops: Any, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 2 or x.shape[0] == 0 or x.shape[1] != self.cfg.hidden_size:
            raise ValueError(f"expected nonempty token-major [T, {self.cfg.hidden_size}] input")
        if x.dtype != torch.bfloat16:
            raise ValueError("components take bfloat16 activations")
        shared, routed = ops.moe(
            x,
            ops.gemm(x, self.gate).float(),
            self.gate_up,
            self.down,
            shared_w_gate_up=self.shared_gate_up,
            shared_w_down=self.shared_down,
        )
        gate = ops.sigmoid(ops.gemm(x, self.shared_gate))
        return ops.add(routed, ops.mul(shared, gate))


def load_moe(component: MoE, t: dict[str, torch.Tensor]) -> None:
    """Load HF's packed experts and pack the shared gate/up projections once."""
    names = {
        "gate": "gate.weight",
        "gate_up": "experts.gate_up_proj",
        "down": "experts.down_proj",
        "shared_down": "shared_expert.down_proj.weight",
        "shared_gate": "shared_expert_gate.weight",
    }
    shared = ("shared_expert.gate_proj.weight", "shared_expert.up_proj.weight")
    expected = set(names.values()) | set(shared)
    missing, unused = expected - t.keys(), t.keys() - expected
    if missing or unused:
        raise ValueError(
            f"component tensors: missing {sorted(missing)}, unused {sorted(unused)[:8]}"
        )
    component.shared_gate_up = torch.cat([t.pop(name) for name in shared])
    for attr, key in names.items():
        setattr(component, attr, t.pop(key))

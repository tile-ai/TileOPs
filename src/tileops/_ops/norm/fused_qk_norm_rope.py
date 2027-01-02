"""Per-head q/k RMSNorm fused with RoPE on a packed projection (host-side Op layer).

Provides:
  - FusedQKNormRoPEFwdOp: RMSNorm of each q and k head, then RoPE at each token's position,
    in place
"""

from collections.abc import Mapping, Sequence
from typing import ClassVar

import torch

from tileops._kernels.kernel_base import KernelInterface
from tileops._ops.op_base import Op
from tileops.backend import Target
from tileops.contracts.norm import FusedQKNormRoPECall, FusedQKNormRoPEFwdInterface

__all__ = ["FusedQKNormRoPEFwdOp"]


class FusedQKNormRoPEFwdOp(Op):
    r"""RMSNorm of every q and k head of a packed projection, then RoPE, in place.

    ``qkv`` holds ``num_heads`` q heads, then ``num_kv_heads`` k heads, then as many v heads,
    ``D`` values each. A q or k head ``x`` becomes
    $y = x / \sqrt{\mathrm{mean}(x^2) + \epsilon} \cdot w$ (``w`` is ``q_weight`` or
    ``k_weight``; ``1 + w`` with ``zero_centered``). The first ``R`` values of ``y`` then rotate by
    row ``positions[n]`` of ``cos_sin_cache`` (``R / 2`` cosines, then ``R / 2`` sines):
    ``"neox"`` rotates ``(y[i], y[i + R/2])``, ``"interleaved"`` ``(y[2i], y[2i + 1])``. Values
    past ``R`` stay normalized; v heads are untouched. Arithmetic is float32, each value rounds
    once; the reciprocal square root is within two float32 ulp.

    ``mrope_section`` takes temporal, height and width positions, ``positions`` ``(3, N)``, as
    vLLM's ``MRotaryEmbedding``. With ``mrope_interleaved``, frequency ``i`` takes the height's
    row when ``i % 3 == 1`` and ``i < 3 * mrope_section[1]``, the width's when ``i % 3 == 2`` and
    ``i < 3 * mrope_section[2]``, else the temporal's. Consecutive sections raise
    ``OpNotAvailableError``.
    """

    interfaces: ClassVar[Mapping[str, type[KernelInterface]]] = {
        "fused_qk_norm_rope": FusedQKNormRoPEFwdInterface
    }

    def __init__(
        self,
        num_heads: int,
        num_kv_heads: int,
        eps: float = 1e-6,
        rope_layout: str = "neox",
        *,
        zero_centered: bool = False,
        mrope_section: Sequence[int] | None = None,
        mrope_interleaved: bool = False,
        target: Target = None,
    ) -> None:
        """Build the op. The head dim, rotary width, token count and dtypes come with each call.

        Args:
            num_heads: q heads in ``qkv``.
            num_kv_heads: k heads in ``qkv``, and as many v heads after them.
            eps: Added to the mean square before the root. vLLM's ``fused_qk_norm_rope``
                takes it without a default; ``1e-6`` is the default of vLLM's ``RMSNorm``
                layer.
            rope_layout: ``"neox"`` to rotate the halves of the rotary values against each
                other, ``"interleaved"`` to rotate adjacent pairs.
            zero_centered: Whether to scale by ``1 + weight`` instead of ``weight``.
            mrope_section: Rotary frequencies of the temporal, height and width positions,
                summing to ``R / 2``; ``None`` for one position a token.
            mrope_interleaved: Whether the three positions take frequencies in turn instead
                of in consecutive sections.
            target: Which set of kernels serves this op — a target name, ``BUILTIN``
                for the in-tree kernels, or ``None`` to decide from the input device.
        """
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.eps = eps
        self.rope_layout = rope_layout
        self.zero_centered = zero_centered
        self.mrope_section = mrope_section
        self.mrope_interleaved = mrope_interleaved
        super().__init__(target=target)

    def roofline_written_bytes(self) -> dict[str, int]:
        from tileops._perf.formulas import fused_qk_norm_rope_writes

        return fused_qk_norm_rope_writes(self.last_call)

    def forward(
        self,
        qkv: torch.Tensor,
        q_weight: torch.Tensor,
        k_weight: torch.Tensor,
        cos_sin_cache: torch.Tensor,
        positions: torch.Tensor,
    ) -> None:
        """Normalize and rotate the q and k heads of ``qkv`` in place.

        Args:
            qkv: ``(N, (num_heads + 2 * num_kv_heads) * D)``, float16 or bfloat16, contiguous;
                its q and k heads are overwritten.
            q_weight: ``(D,)``, the q heads' RMSNorm weight, in ``qkv``'s dtype.
            k_weight: ``(D,)``, the k heads' RMSNorm weight, in ``qkv``'s dtype.
            cos_sin_cache: ``(P, R)``, float16, bfloat16 or float32: per position, ``R / 2``
                cosines then ``R / 2`` sines.
            positions: int64 ``(N,)``, each token's row of ``cos_sin_cache``; ``(3, N)``,
                its temporal, height and width rows, with ``mrope_section``. Every position
                lies in ``[0, P)``; the result of one outside it is undefined.

        Returns:
            None; ``qkv`` is mutated and no other tensor is touched.
        """
        # qkv is declared contiguous and mutated, so it is handed over as it arrived: a copy
        # would take the write with it.
        self.kernel_for(
            "fused_qk_norm_rope",
            lambda: FusedQKNormRoPECall(
                heads=self.num_heads,
                kv_heads=self.num_kv_heads,
                dim=q_weight.shape[0],
                rot=cos_sin_cache.shape[1],
                interleaved=self.rope_layout == "interleaved",
                eps=self.eps,
                dtype=qkv.dtype,
                cache_dtype=cos_sin_cache.dtype,
                zero_centered=self.zero_centered,
                mrope_section=None if self.mrope_section is None else tuple(self.mrope_section),
                mrope_interleaved=self.mrope_interleaved,
                device=qkv.device,
            ),
        )(
            qkv,
            q_weight.contiguous(),
            k_weight.contiguous(),
            cos_sin_cache.contiguous(),
            positions.contiguous(),
        )

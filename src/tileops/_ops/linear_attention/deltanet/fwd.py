"""Inference-facing DeltaNet forward contract, and its dense prefill and decode dispatch."""

from collections.abc import Mapping
from typing import ClassVar

import torch

from tileops._kernels.kernel_base import KernelInterface
from tileops._ops.op_base import Op
from tileops.backend import Target
from tileops.contracts.linear_attention import DeltaNetCall, DeltaNetFwdInterface

__all__ = ["DeltaNetFwdOp"]


class DeltaNetFwdOp(Op):
    """Inference forward for the ungated delta rule.

    The input layout is ``[B, T, H, D]``. One call covers equal-length prefill, packed
    varlen prefill and single-token decode. The FP32 recurrent state belongs to the caller:
    ``initial_state`` is optional and ``(o, final_state)`` is always returned. ``beta`` is
    the already-transformed update strength; no sigmoid is applied.

    The in-tree kernels serve a 64- or 128-wide square state in float16 or bfloat16, with an
    even or single head count, with or without ``use_qk_l2norm_in_kernel``. Prefill runs on
    SM89 and SM90, equal-length or packed, at any sequence length; on SM89 a 128-wide state
    takes at most 703 packed sequences. Decode runs one token per sequence on SM80, SM89 and
    SM90, without ``cu_seqlens``. Other key and value widths need an external target.
    """

    contraction_dtype_from = "q"

    interfaces: ClassVar[Mapping[str, type[KernelInterface]]] = {"deltanet": DeltaNetFwdInterface}

    def __init__(
        self,
        scale: float | None = None,
        use_qk_l2norm_in_kernel: bool = False,
        *,
        validate_inputs: bool = False,
        target: Target = None,
    ) -> None:
        """Configure the attention scale, Q/K normalization, and target.

        Args:
            scale: Query scale, or ``None`` for ``K**-0.5`` (K the key head dim).
            use_qk_l2norm_in_kernel: Normalize Q and K internally.
            validate_inputs: Check on the CPU that ``cu_seqlens`` (and
                ``cu_seqlens_cpu``) start at 0, never decrease and end at ``S``.
                It synchronizes the device; leave it off under CUDA Graph capture.
            target: Which set of kernels serves this op — a target name, ``BUILTIN``
                for the in-tree kernels, or ``None`` to decide from the input device.
        """
        self.scale = scale
        self.use_qk_l2norm_in_kernel = use_qk_l2norm_in_kernel
        self.validate_inputs = validate_inputs
        super().__init__(target=target)

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        beta: torch.Tensor,
        initial_state: torch.Tensor | None = None,
        cu_seqlens: torch.Tensor | None = None,
        cu_seqlens_cpu: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run prefill or decode and return ``(o, final_state)``.

        Args:
            q: Queries, $[B \\times S \\times H \\times K]$, ``float16`` or ``bfloat16``.
            k: Keys, $[B \\times S \\times H \\times K]$, same dtype as ``q``.
            v: Values, $[B \\times S \\times H \\times V]$, same dtype as ``q``.
            beta: Update strength, already transformed, $[B \\times S \\times H]$, same dtype
                as ``q``.
            initial_state: ``float32`` starting state, $[N \\times H \\times K \\times V]$,
                or ``None``.
            cu_seqlens: ``int64`` offsets of the packed sequences, $[N + 1]$, or ``None`` for
                equal-length input. Requires $B = 1$.
            cu_seqlens_cpu: The same offsets on the CPU, or ``None``. Requires ``cu_seqlens``.

        Returns:
            o: Output, $[B \\times S \\times H \\times V]$, in the dtype of ``q``.
            final_state: ``float32`` state after the last token,
                $[N \\times H \\times K \\times V]$. $N = B$ unless ``cu_seqlens`` is given.
        """
        inputs = tuple(
            tensor.contiguous() if tensor is not None else None
            for tensor in (q, k, v, beta, initial_state, cu_seqlens, cu_seqlens_cpu)
        )
        batch, seq_len, heads, dim_k = q.shape
        return self.kernel_for(
            "deltanet",
            lambda: DeltaNetCall(
                batch=batch,
                seq_len=seq_len,
                heads=heads,
                dim_k=dim_k,
                dim_v=v.shape[-1],
                dtype=q.dtype,
                scale=self.scale if self.scale is not None else dim_k**-0.5,
                l2norm=self.use_qk_l2norm_in_kernel,
                varlen=cu_seqlens is not None,
                has_initial_state=initial_state is not None,
                num_sequences=batch if cu_seqlens is None else cu_seqlens.numel() - 1,
                device=q.device,
            ),
        )(*inputs)

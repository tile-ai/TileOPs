import math
from collections.abc import Mapping
from typing import ClassVar

import torch

from tileops._kernels.attention.call_spec import TopKSelectCall, TopKSelectFwdInterface
from tileops._kernels.attention.topk_select import TopKSelectKernel
from tileops._kernels.kernel_base import Kernel, KernelInterface
from tileops._ops.op_base import Op
from tileops.backend import Target

__all__ = ["TopKSelectFwdOp"]


class TopKSelectFwdOp(Op):
    """The ``top_k`` highest-scoring key positions of each query row's own window.

    It returns attention key positions only, where ``FusedTopKFwdOp`` returns routing
    weights and expert ids from router logits and ``TopKTopPMaskFwdOp`` returns the logits
    with every entry outside the top k set to ``-inf``.

    Row ``(b, s, g)`` selects from ``logits[b, s, starts[b, s]:ends[b, s], g]``.

    Two deviations from ``torch.topk``, which returns its indices sorted:

    - The indices come back in no particular order along the ``top_k`` axis. Two calls on
      one input select the same positions and may place them in different slots.
    - A window holding fewer than ``top_k`` positions, ``top_k`` above ``seq_len_kv``
      included, selects all of them and fills the rest with ``fill_value``; by default
      ``seq_len_kv * pool_size``, one past the last position, which selects nothing.

    With ``pool_size`` above 1 a key stands for that many adjacent positions, and a selected
    key ``p`` comes back as ``p * pool_size`` to ``p * pool_size + pool_size - 1``, in order,
    where ``p`` itself would: the positions of a sparse attention over pooled index keys.

    A call's ``offset`` is added to every selected position and to no filled slot, for a
    caller whose keys follow ``offset`` others: one ``int``, or an ``int32`` tensor of one
    offset per batch row, which a CUDA graph replay reads anew.

    A call's ``tail`` follows all ``top_k * pool_size`` entries of a group's row. With
    ``tail_align`` it starts instead on the first multiple of ``tail_align`` entries at or past
    a short window's selected positions, capped at ``top_k * pool_size``, ahead of the fills
    past that start, so a sparse attention that stops at a row's last live entry skips those
    fills.
    """

    kernel_types: ClassVar[Mapping[str, type[Kernel]]] = {"topk_select_kernel": TopKSelectKernel}
    interfaces: ClassVar[Mapping[str, type[KernelInterface]]] = {
        "topk_select": TopKSelectFwdInterface
    }

    def roofline_data_terms(self) -> "dict[str, int]":
        """The scores this call's windows hold, which its flops and score reads follow."""
        from tileops._perf.formulas import topk_select_window_scores

        return {"window_scores": topk_select_window_scores(self.last_call)}

    def __init__(
        self,
        top_k: int,
        *,
        fill_value: int | None = None,
        pool_size: int = 1,
        tail_align: int | None = None,
        target: Target = None,
    ) -> None:
        """Build the op. Shapes and dtype are taken from each call.

        Args:
            top_k: Keys selected per query row.
            fill_value: The index written to the slots a window leaves unselected, such as
                ``-1``; ``None`` writes each call's ``seq_len_kv * pool_size``, one past
                the last position.
            pool_size: Adjacent positions each key stands for, all returned for a selected key.
            tail_align: The entry multiple a call's ``tail`` starts on after a short window's
                selected positions, capped at ``top_k * pool_size``; ``None`` places it
                after all ``top_k * pool_size``.
            target: Which set of kernels serves this op — a target name, ``BUILTIN``
                for the in-tree kernels, or ``None`` to decide from the input device.
        """
        self.top_k = top_k
        self.fill_value = fill_value
        self.pool_size = pool_size
        self.tail_align = tail_align
        self.out_dtype = torch.int32

        super().__init__(target=target)

    def forward(
        self,
        logits: torch.Tensor,
        starts: torch.Tensor,
        ends: torch.Tensor,
        *,
        offset: int | torch.Tensor = 0,
        tail: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Select each query row's ``top_k`` highest-scoring keys inside its window.

        Args:
            logits: Scores [batch, seq_len, seq_len_kv, kv_group], ``float32``.
            starts: First key of each row's window [batch, seq_len], ``int32``.
            ends: One past the last key of each row's window [batch, seq_len], ``int32``.
            offset: Added to each selected position: an ``int``, or an ``int32`` tensor
                [batch] of each batch row's.
            tail: Optional int32 [batch, seq_len] index, or [batch, seq_len, R] for R of
                them, appended unchanged after the selected positions of each group, or
                placed by ``tail_align``; neither ranked nor shifted by offset.

        Returns:
            Selected positions plus ``offset`` [batch, seq_len, kv_group,
            top_k * pool_size + R], ``int32``, with R the tail entries of a query row, 0
            without ``tail``. With ``tail_align`` a group's ``n = min(max(ends - starts, 0),
            top_k)`` selected keys take its first ``n * pool_size`` entries and the tail the R
            from ``min(roundup(n * pool_size, tail_align), top_k * pool_size)``; fills take
            the rest.
        """
        batch, seq_len, seq_len_kv, kv_group = logits.shape
        logits = logits.contiguous()
        starts, ends = starts.contiguous(), ends.contiguous()
        if tail is not None:
            tail = tail.contiguous()
        kernel = self.kernel_for(
            "topk_select",
            lambda: TopKSelectCall(
                batch=batch,
                seq_len=seq_len,
                seq_len_kv=seq_len_kv,
                kv_group=kv_group,
                topk=self.top_k,
                fill_value=self.fill_value,
                offset_tensor=isinstance(offset, torch.Tensor),
                tail_len=0 if tail is None else math.prod(tail.shape[2:]),
                pool_size=self.pool_size,
                tail_align=self.tail_align,
                dtype=logits.dtype,
                out_dtype=self.out_dtype,
                device=logits.device,
            ),
        )
        return kernel(logits, starts, ends, offset, tail)

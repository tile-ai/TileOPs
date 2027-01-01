"""The dense GEMM whose epilogue applies a gated activation: the persistent template over a
``b`` that stacks the gate rows over the up rows."""

import torch

from tileops._kernels.kernel_base import Entry
from tileops.contracts.gemm import GEMMCall, GEMMFwdInterface
from tileops_nvidia_h200.gemm.common import tma_misalignment
from tileops_nvidia_h200.gemm.dense import GEMMTMAKernel
from tileops_nvidia_h200.gemm.persistent.heuristics import GEMMType, dense_block_n
from tileops_nvidia_h200.gemm.persistent.template import GEMMTemplate
from tileops_nvidia_h200.gemm.persistent.wrapper import TemplateKernel
from tileops_nvidia_h200.tiling import ceil_div

__all__ = ["GEMMSiLUAndMulKernel"]


class GEMMSiLUAndMulKernel(TemplateKernel, GEMMFwdInterface):
    """SM90 NT GEMM ``a @ b.T`` whose epilogue returns ``silu(gate) * up``, ``[m, n / 2]``.

    ``b`` stacks the ``n / 2`` gate rows over the up rows. The epilogue rounds gate and up to
    the operand dtype, then evaluates ``SiLUAndMulFwdKernel``'s product and rounds it once, so
    the result equals ``GEMMTMAKernel`` followed by that kernel wherever that GEMM's config
    sums K in one pass; :meth:`refusal` refuses the shapes whose config splits K.
    ``GEMMTMAKernel`` takes no tuning, so its config is always its selector's.
    """

    supported_archs: list[int] = [90]
    preferred_over = frozenset({"gemm_tma"})
    fuses_activation = True

    # The default tile spans two 64-row math warp-groups.
    _BLOCK_M = 128

    @classmethod
    def refusal(cls, call: GEMMCall) -> str | None:
        if call.activation != "silu_and_mul":
            return "serves only a fused silu_and_mul"
        if call.trans_a or not call.trans_b:
            return "serves only the NT layout"
        if call.has_bias or call.out_dtype is not None:
            return "adds no bias and rounds to the operand dtype"
        if call.n % 16:
            return f"stores n / 2 columns in 16-byte rows; n={call.n} is not a multiple of 16"
        min_rows = 2048
        if call.m < min_rows:
            return f"the unfused GEMM and activation pass are faster below {min_rows} rows"
        misaligned = tma_misalignment(call.m, call.n, call.k, call.dtype, False, True)
        if misaligned:
            return misaligned
        plain = GEMMTMAKernel.selected_config(call.m, call.n, call.k, False, True, call.dtype, call)
        if plain.get("split_k", 1) > 1:
            return "the unfused GEMM splits K here, so its sum rounds in another order"
        return None

    @classmethod
    def entry_for(cls, call: GEMMCall) -> Entry:
        index = call.device_index
        # Different row grids can select the same width but tune to different configs.
        identity = (ceil_div(call.m, cls._BLOCK_M), call.n, call.k, call.dtype, index)
        return identity, lambda: cls(call.m, call.n, call.k, call.dtype, device_index=index)

    def __init__(
        self, m: int, n: int, k: int, dtype: torch.dtype, *, device_index: int | None = None
    ) -> None:
        super().__init__(device_index=device_index)
        self.m, self.n, self.k, self.dtype = m, n, k, dtype
        self.init_config()
        self.program(self._template)

    def _template_pins(self) -> dict:
        """128-row tiles on two math warp-groups, the width filling the most of its waves."""
        width = dense_block_n(self.m, self.n // 2, True, self.build_target.sm_count)
        return {"block_m": self._BLOCK_M, "block_n": width, "num_math_wgs": 2}

    def _template(self, cfg: dict) -> GEMMTemplate:
        return GEMMTemplate(
            GEMMType.DENSE,
            activation="silu_and_mul",
            rounded_gate=True,
            static_dims="nk",
            device_index=self.device_index,
            config=cfg,
        )

    def _template_call(self, a: torch.Tensor, b: torch.Tensor) -> tuple[tuple, dict]:
        return (a, b), {}

    def _tuning_call(self, device: "torch.device | str | None") -> tuple[tuple, dict]:
        a = torch.randn(self.m, self.k, dtype=self.dtype, device=device)
        b = torch.randn(self.n, self.k, dtype=self.dtype, device=device)
        return (a, b), {}

    def forward(
        self, a: torch.Tensor, b: torch.Tensor, bias: torch.Tensor | None = None
    ) -> torch.Tensor:
        return self._launch(a, b)

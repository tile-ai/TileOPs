"""ReLU, written against the public kernel interface alone."""

import tilelang
import tilelang.language as T
import torch

from tileops.authoring import Kernel
from tileops.contracts.elementwise import ElementwiseCall, UnaryElementwiseFwdInterface


@tilelang.jit(out_idx=[1])
def _relu(n: int, dtype: str, block: int, threads: int):
    @T.prim_func
    def relu(x: T.Tensor((n,), dtype), y: T.Tensor((n,), dtype)):
        with T.Kernel(T.ceildiv(n, block), threads=threads) as bx:
            for i in T.Parallel(block):
                if bx * block + i < n:
                    value = T.cast(x[bx * block + i], "float32")
                    y[bx * block + i] = T.cast(T.max(value, 0.0), dtype)

    return relu


class AcmeReLU(Kernel, UnaryElementwiseFwdInterface):
    """One block of elements a thread block."""

    def __init__(self, call: ElementwiseCall) -> None:
        super().__init__(device_index=call.device_index)
        self.n, self.dtype = call.n_total, call.dtype
        self.init_config()

    @property
    def default_config(self) -> dict:
        return {"block": 1024, "threads": 128}

    def _build(self, config: dict):
        return _relu(self.n, self.dtype_str, **config)

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        return self.program(self._build)(input.reshape(-1)).view(input.shape)

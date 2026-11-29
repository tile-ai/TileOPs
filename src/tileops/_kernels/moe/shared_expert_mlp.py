"""The shared expert MLP kernel: two dense GEMMs and the SiLU-and-multiply between them."""

import functools
import math

import tilelang
import tilelang.language as T
import torch

from tileops._kernels.autotune import candidate_busy_ms, tune_launch
from tileops._kernels.build_target import CUDA_COMPILE_FLAGS, target_cache
from tileops._kernels.gemm.call_spec import GEMMCall
from tileops._kernels.gemm.dense import GEMMCpAsyncKernel, GEMMTMAKernel
from tileops._kernels.gemm.heuristics import small_m_splitk_config
from tileops._kernels.gemm.persistent.heuristics import (
    GEMMType,
    complete_config,
    legal_configs,
    spec_from_config,
)
from tileops._kernels.gemm.persistent.template import GEMMTemplate
from tileops._kernels.kernel_base import Entry, Kernel
from tileops._kernels.moe.call_spec import SharedExpertMLPCall, SharedExpertMLPFwdInterface

__all__ = ["SharedExpertMLPKernel"]


@target_cache(maxsize=16)
def _silu_mul_fused_kernel(M: int, N: int, dtype_str: str):
    """Map ``gate_up[M, 2N]`` to ``silu(gate) * up[M, N]``."""
    dtype = dtype_str

    @tilelang.jit(
        out_idx=[1],
        pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: True},
        compile_flags=[*CUDA_COMPILE_FLAGS, "-DENABLE_BF16"],
    )
    def _func(block_m, block_n, threads):
        gate_up_shape = (M, N * 2)
        out_shape = (M, N)

        @T.prim_func
        def _main(
            gate_up: T.Tensor(gate_up_shape, dtype),
            out: T.Tensor(out_shape, dtype),
        ):
            num_blocks_m = math.ceil(M / block_m)
            num_blocks_n = math.ceil(N / block_n)
            with T.Kernel(num_blocks_m * num_blocks_n, threads=threads) as (bx,):
                bx_m = bx // num_blocks_n
                bx_n = bx % num_blocks_n
                m_start = bx_m * block_m
                n_start = bx_n * block_n

                for i, j in T.Parallel(block_m, block_n):
                    if m_start + i < M and n_start + j < N:
                        g = gate_up[m_start + i, n_start + j]
                        u = gate_up[m_start + i, n_start + j + N]
                        g_f32 = T.cast(g, "float32")
                        u_f32 = T.cast(u, "float32")
                        sigmoid_g = T.sigmoid(g_f32)
                        result = g_f32 * sigmoid_g * u_f32
                        out[m_start + i, n_start + j] = T.cast(result, dtype)

        return _main

    return _func


def _template_block_n(rows: int, cols: int, fused: bool, sm_count: int) -> int:
    """The dense template's tile width for a GEMM of ``rows`` x ``cols`` output: of 192, 224
    and 256, the one whose 128-row tiles fill the largest share of the waves they take, a tie
    to the wider. A fused gate/up tile is half output columns.
    """

    def fill(width: int) -> float:
        tiles = -(-rows // 128) * -(-cols // (width // 2 if fused else width))
        return tiles / (-(-tiles // sm_count) * sm_count)

    return max((192, 224, 256), key=lambda width: (fill(width), width))


class SharedExpertMLPKernel(Kernel, SharedExpertMLPFwdInterface):
    """Shared expert MLP producing ``[T, H]``.

    Inputs are ``hidden[T, H]``, concatenated ``w_gate_up[2F, H]``, and
    ``w_down[H, F]``.

    A config stating a tile pins every child GEMM to it; one leaving the tile ``None`` lets
    each child take its own.
    """

    _TILE_KEYS = ("block_m", "block_n", "block_k", "num_stages")
    # The tile of the untuned decomposition's SM90 dense templates and its activation pass.
    _DEFAULT_TILE = {"block_m": 128, "block_n": 256, "block_k": 64, "num_stages": 3}
    # What a pinned tile's dense templates state beside it: two math warp-groups and the L2
    # swizzle group.
    _PINNED_TEMPLATE = {"num_math_wgs": 2, "swizzle_group_m": 16}

    @staticmethod
    def _dense_gemm(call: GEMMCall, config: "dict | None", device_index: "int | None") -> Kernel:
        """Build the SM90 dense GEMM kernel whose region holds *call*.

        Raises:
            ValueError: Neither kernel serves the shape; the message names both refusals.
        """
        candidates = (GEMMTMAKernel, GEMMCpAsyncKernel)
        for cls in candidates:
            if (cls.unavailable(call) or cls.refusal(call)) is None:
                return cls(
                    m=call.m,
                    n=call.n,
                    k=call.k,
                    dtype=call.dtype,
                    trans_b=True,
                    config=config,
                    device_index=device_index,
                )
        reasons = "; ".join(
            f"{cls.__name__}: {cls.unavailable(call) or cls.refusal(call)}" for cls in candidates
        )
        raise ValueError(f"no dense GEMM serves {call.m}x{call.n}x{call.k}: {reasons}")

    supported_archs: list[int] = [80, 86, 89, 90]

    @classmethod
    def entry_for(cls, call: SharedExpertMLPCall) -> Entry:
        """One build per token count, width, expert width, dtype and device."""
        index = call.device_index
        identity = (call.num_tokens, call.hidden_size, call.ffn_size, call.dtype, index)
        return identity, lambda: cls(
            num_tokens=call.num_tokens,
            hidden_size=call.hidden_size,
            ffn_size=call.ffn_size,
            dtype=call.dtype,
            device_index=index,
        )

    def __init__(
        self,
        num_tokens: int,
        hidden_size: int,
        ffn_size: int,
        dtype: torch.dtype = torch.bfloat16,
        *,
        device_index: "int | None" = None,
    ):
        super().__init__(device_index=device_index)
        self.num_tokens = num_tokens
        self.hidden_size = hidden_size
        self.ffn_size = ffn_size
        self.dtype = dtype
        self.init_config()
        self.program(self._decompose)

    def _dense_template(self, n: int, k: int, activation: str, pins: dict) -> GEMMTemplate:
        """The dense template of this expert's ``num_tokens`` x *n* x *k* GEMM at the spec
        *pins* states, its other keys defaulting as ``spec_from_config`` defaults them."""

        def operand(*shape: int) -> torch.Tensor:
            return torch.empty(shape, dtype=self.dtype, device="meta")

        build = functools.partial(
            GEMMTemplate,
            GEMMType.DENSE,
            activation=activation,
            static_dims="mnk",
            device_index=self.device_index,
        )
        desc = build().describe(operand(self.num_tokens, k), operand(n, k))
        return build(config=complete_config(desc, pins))

    def _decompose(self, cfg: dict) -> tuple:
        """The child GEMMs *cfg* decomposes the expert into: gate/up, down, the gate/up GEMM
        with the activation fused when that replaces the pair, and whether gate/up's output
        is already activated."""
        num_tokens, hidden_size, ffn_size = self.num_tokens, self.hidden_size, self.ffn_size
        dtype, device_index = self.dtype, self.device_index
        # A config stating a tile pins every child GEMM's tiles; the default leaves each child
        # its own.
        pinned = any(cfg[key] is not None for key in self._TILE_KEYS)
        tile = {key: cfg[key] for key in self._TILE_KEYS} if pinned else self._DEFAULT_TILE
        target = self.build_target
        sm_version, sm_count = target.arch, target.sm_count
        device = torch.device("cuda", device_index) if device_index is not None else None
        fused, activated = None, False
        # Each GEMM runs on the dense kernel whose region holds its shape.
        gate_up_call, down_call = (
            GEMMCall(
                m=num_tokens,
                n=n,
                k=k,
                dtype=dtype,
                trans_b=True,
                arch=sm_version,
                sm_count=sm_count,
                device=device,
            )
            for n, k in ((ffn_size * 2, hidden_size), (hidden_size, ffn_size))
        )
        # A dense kernel picks its own tile unless the config pins one.
        gemm_config = dict(cfg) if pinned else None
        # The template's fused epilogue stores S columns a row, which TMA takes in whole
        # 16-byte units.
        fusable = ffn_size % 8 == 0
        if (
            sm_version == 90
            and num_tokens >= cfg["template_min_m"]
            and ffn_size >= hidden_size
            and GEMMTMAKernel.refusal(gate_up_call) is None
            and GEMMTMAKernel.refusal(down_call) is None
        ):
            fuse_gate_up = fusable and 512 <= num_tokens <= 2048
            template_config = dict(tile)
            template_config.update(self._PINNED_TEMPLATE)
            gate_up_config = down_config = template_config
            if not pinned:
                gate_up_config = {
                    "block_m": 128,
                    "block_n": _template_block_n(num_tokens, ffn_size, fuse_gate_up, sm_count),
                    "num_math_wgs": 2,
                }
                down_n = _template_block_n(num_tokens, hidden_size, False, sm_count)
                if down_n != template_config["block_n"]:
                    # Staging the output in two halves leaves room for a fourth stage.
                    down_config = {
                        "block_m": 128,
                        "block_n": down_n,
                        "num_math_wgs": 2,
                        "epilogue_stage_n": down_n // 2,
                    }
            gate_up = self._dense_template(
                ffn_size * 2,
                hidden_size,
                "silu_and_mul" if fuse_gate_up else "none",
                gate_up_config,
            )
            activated = fuse_gate_up
            down = self._dense_template(hidden_size, ffn_size, "none", down_config)
        elif sm_version == 90:
            # An expert narrower than the model past ``template_min_m`` runs its gate/up GEMM
            # fused on the template, which saves the separate activation pass; its down GEMM
            # stays on the dense kernel, which outruns the template there.
            if (
                not pinned
                and fusable
                and num_tokens >= cfg["template_min_m"]
                and GEMMTMAKernel.refusal(gate_up_call) is None
            ):
                gate_up = self._dense_template(
                    ffn_size * 2,
                    hidden_size,
                    "silu_and_mul",
                    {
                        "block_m": 128,
                        "block_n": _template_block_n(num_tokens, ffn_size, True, sm_count),
                        "num_math_wgs": 2,
                    },
                )
                activated = True
            else:
                gate_up = self._dense_gemm(gate_up_call, gemm_config, device_index)
            small_m_config = (
                small_m_splitk_config(
                    num_tokens,
                    hidden_size,
                    ffn_size,
                    sm_count,
                    target.calibration,
                )
                if dtype is torch.bfloat16 and not pinned
                else None
            )
            if small_m_config is not None:
                down = GEMMCpAsyncKernel(
                    m=num_tokens,
                    n=hidden_size,
                    k=ffn_size,
                    dtype=dtype,
                    trans_b=True,
                    config=small_m_config,
                    device_index=device_index,
                )
            else:
                down = self._dense_gemm(down_call, gemm_config, device_index)
            gate_config = gate_up.config
            if (
                isinstance(gate_up, GEMMTMAKernel)
                and num_tokens == 32
                and gate_config.get("split_k", 1) > 1
            ):
                fused = GEMMTMAKernel(
                    m=num_tokens,
                    n=ffn_size * 2,
                    k=hidden_size,
                    dtype=dtype,
                    trans_b=True,
                    activation="silu_and_mul",
                    config=gate_config,
                    device_index=device_index,
                )
        else:
            gate_up = GEMMCpAsyncKernel(
                m=num_tokens,
                n=ffn_size * 2,
                k=hidden_size,
                dtype=dtype,
                trans_b=True,
                config=gemm_config,
                device_index=device_index,
            )
            down = GEMMCpAsyncKernel(
                m=num_tokens,
                n=hidden_size,
                k=ffn_size,
                dtype=dtype,
                trans_b=True,
                config=gemm_config,
                device_index=device_index,
            )
        return gate_up, down, fused, activated

    @property
    def default_config(self) -> dict:
        return {**dict.fromkeys(self._TILE_KEYS), "threads": 256, "template_min_m": 512}

    @property
    def autotune_configs(self) -> "list[dict] | None":
        """Where the published decomposition runs both GEMMs on the SM90 dense template, the
        template tiles of two math warp-groups both GEMMs take, each at the deeper ring both
        fit; ``None`` elsewhere."""
        gate_up, down, _, _ = self.program(self._decompose)
        if not (isinstance(gate_up, GEMMTemplate) and isinstance(down, GEMMTemplate)):
            return None
        tokens, hidden, ffn, dtype = self.num_tokens, self.hidden_size, self.ffn_size, self.dtype

        def operand(*shape: int) -> torch.Tensor:
            return torch.empty(shape, dtype=dtype, device="meta")

        descs = (
            gate_up.describe(operand(tokens, hidden), operand(2 * ffn, hidden)),
            down.describe(operand(tokens, ffn), operand(hidden, ffn)),
        )
        configs = []
        for tile in legal_configs(descs[0]):
            pin = {key: tile[key] for key in ("block_m", "block_n", "block_k")}
            pin.update(self._PINNED_TEMPLATE)
            if not all(legal_configs(desc, [pin]) for desc in descs):
                continue
            stages = min(spec_from_config(desc, pin).num_stages for desc in descs)
            configs.append({**self.default_config, **pin, "num_stages": stages})
        for config in configs:
            for key in self._PINNED_TEMPLATE:
                del config[key]
        return configs

    def autotune(self, warmup: int = 25, rep: int = 50) -> None:
        """Time :attr:`autotune_configs` on random operands of this kernel's shape and publish
        the fastest; nothing where there are none."""
        if self.autotune_configs is None:
            return
        device, dtype = self._build_device, self.dtype
        hidden = torch.randn(self.num_tokens, self.hidden_size, dtype=dtype, device=device)
        w_gate_up = torch.randn(2 * self.ffn_size, self.hidden_size, dtype=dtype, device=device)
        w_down = torch.randn(self.hidden_size, self.ffn_size, dtype=dtype, device=device)
        tune_launch(
            self,
            lambda: self.forward(hidden, w_gate_up, w_down),
            warmup,
            rep,
            candidate_busy_ms,
            self._publish_tuned,
        )

    def forward(
        self, hidden: torch.Tensor, w_gate_up: torch.Tensor, w_down: torch.Tensor
    ) -> torch.Tensor:
        gemm_gate_up, gemm_down, fused, activated = self.program(self._decompose)
        if fused is None:
            gate_up = gemm_gate_up(hidden, w_gate_up)
            if not activated:
                gate_up = self.program(self._silu_mul)(gate_up)
        else:
            gate_up = fused(hidden, w_gate_up)

        return gemm_down(gate_up, w_down)

    def _silu_mul(self, cfg: dict):
        """The program applying SiLU-and-multiply to the gate/up output, of config *cfg*: its
        tile, or the default one where it states none."""
        block_m = self._DEFAULT_TILE["block_m"] if cfg["block_m"] is None else cfg["block_m"]
        block_n = self._DEFAULT_TILE["block_n"] if cfg["block_n"] is None else cfg["block_n"]
        return _silu_mul_fused_kernel(self.num_tokens, self.ffn_size, self.dtype_str)(
            block_m, block_n, cfg["threads"]
        )

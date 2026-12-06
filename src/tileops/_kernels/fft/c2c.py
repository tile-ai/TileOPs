"""The complex-to-complex FFT kernels, one launch or one per factor."""

import math
from abc import abstractmethod
from collections.abc import Callable
from typing import Any

import torch

from tileops._kernels.constants import BLOCK_SHARED_BYTES_OPT_IN, MAX_BLOCK_THREADS
from tileops._kernels.fft.call_spec import FFTC2CCall, FFTC2CFwdInterface
from tileops._kernels.fft.plans import _fft_builders, _pass_tables, _plan_for
from tileops._kernels.kernel_base import CompiledProgram, Kernel

__all__ = ["FFTC2CFourStepKernel", "FFTC2COneCTAKernel"]


class _FFTC2CKernel(Kernel, FFTC2CFwdInterface):
    """The plan lookup, identity, tables and interleaved view both C2C kernels share."""

    supported_archs: list[int] = list(BLOCK_SHARED_BYTES_OPT_IN)
    general = False
    # Whether the kernel runs the plans of more than one factor, one launch per factor.
    decomposed: bool

    @classmethod
    def refusal(cls, call: FFTC2CCall) -> "str | None":
        """Refuse a call no plan of this kernel's launch count serves."""
        dtype = cls.dtype_to_str(call.dtype)
        if _plan_for(call.n, dtype, call.arch, cls.decomposed) is None:
            kind = "decomposed" if cls.decomposed else "single-CTA"
            return f"no {kind} plan covers n={call.n} in {dtype} on sm{call.arch}"
        return super().refusal(call)

    def __init__(self, call: FFTC2CCall) -> None:
        super().__init__(device_index=call.device_index)
        self.n = n = call.n
        self.dtype = call.dtype
        arch = self.build_target.arch
        self.plan = _plan_for(n, self.dtype_str, arch, self.decomposed)
        if self.plan is None:
            kind = "decomposed" if self.decomposed else "one-CTA"
            raise ValueError(f"no {kind} FFT plan serves n = {n} in {self.dtype_str} on sm_{arch}")
        builders = _fft_builders(self.plan)
        self.kernel = builders if self.decomposed else builders[0]
        self._tables: dict = {}
        self.init_config()

    @abstractmethod
    def _build_tables(self, device: torch.device) -> tuple:
        """The constant tables the kernels read, on *device*."""

    @abstractmethod
    def _transform(self, x_pair: torch.Tensor) -> torch.Tensor:
        """Transform interleaved input, $[B \\times n \\times 2]$, into a new tensor."""

    def _tables_on(self, device: torch.device) -> tuple:
        """:meth:`_build_tables` on *device*, built once per device."""
        if device.index not in self._tables:
            self._tables[device.index] = self._build_tables(device)
        return self._tables[device.index]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Transform the last axis of complex ``x``, $[\\ldots \\times n]$; same shape out."""
        rows = x.numel() // self.n
        x_pair = torch.view_as_real(x.resolve_conj().contiguous()).reshape(rows, self.n, 2)
        return torch.view_as_complex(self._transform(x_pair).reshape(*x.shape, 2))


class FFTC2COneCTAKernel(_FFTC2CKernel):
    """One-launch C2C FFT for the plans of a single factor."""

    decomposed = False

    @property
    def default_config(self) -> dict[str, Any]:
        row, grp = self.plan.pad[0]
        return {"row": row, "grp": grp}

    @property
    def autotune_supply_prog(self) -> Callable:
        """Supply a full-device batch for the shared-memory padding sweep."""

        def supply(params: list) -> list:
            real = self.dtype.to_real()
            device = (
                self.device_index if self.device_index is not None else torch.cuda.current_device()
            )
            x_pair = torch.randn(1024, self.n, 2, dtype=real, device=device)
            return [
                x_pair,
                torch.randn(self.n, 2, dtype=real, device=device),
                torch.randn(max(1, self.n // 256), 2, dtype=real, device=device),
                torch.empty_like(x_pair),
            ]

        return supply

    @property
    def autotune_configs(self) -> list[dict]:
        """Return valid padding pairs, or the fixed layout for non-tunable plans."""
        if self.plan.fixed_pad:
            return [{"row": 0, "grp": 0}]
        row, grp = self.plan.pad[0]
        return [{"row": row + dr, "grp": grp + dg} for dr in (0, 32, 64) for dg in (0, 2)]

    def autotune(self, warmup: int = 25, rep: int = 50) -> None:
        """Tune padding when the plan has more than one valid configuration."""
        configs = self.autotune_configs
        if len(configs) <= 1:
            self._publish_tuned(dict(configs[0]))
            return
        super().autotune(warmup=warmup, rep=rep)

    def _build_tables(self, device: torch.device) -> tuple:
        """``(circle, base2)`` of :func:`_pass_tables`."""
        return _pass_tables(self.n, self.dtype, device)

    def _transform(self, x_pair: torch.Tensor) -> torch.Tensor:
        """Transform interleaved input, $[B \\times n \\times 2]$, into its own shape."""
        y_pair = torch.empty_like(x_pair)
        self.program(self._compile)(x_pair, *self._tables_on(x_pair.device), y_pair)
        return y_pair


class FFTC2CFourStepKernel(_FFTC2CKernel):
    """Four-step C2C FFT for the plans of two or three factors, one launch per factor."""

    decomposed = True

    def _fits(self, index: int, tw: int, strides: tuple) -> bool:
        """Whether kernel *index* at width *tw* and *strides* fits a block."""
        _nf, lanes, extent, _twrows, _r = self.plan.geometry(index)
        if tw < 1 or extent % tw or tw * lanes > MAX_BLOCK_THREADS:
            return False
        return self.plan.four_step_smem_bytes(index, tw, strides) <= self.plan.smem_cap

    @property
    def default_config(self) -> dict[str, Any]:
        return {"tile": self.plan.tile, "pad": self.plan.pad}

    @property
    def autotune_configs(self) -> list[dict]:
        """Return the plan default; sub-kernels are tuned independently."""
        return [self.default_config]

    def _sub_kernel_supply(self, index: int) -> Callable:
        """Supply the tensors accepted by one factor kernel during tuning."""
        plan = self.plan
        nf, _lanes, extent, twrows, r_last = plan.geometry(index)
        passes = len(plan.radix[index])
        real = self.dtype.to_real()
        batch = max(1, (256 << 20) // (self.n * self.dtype.itemsize))

        def supply(params: list) -> list:
            device = (
                self.device_index if self.device_index is not None else torch.cuda.current_device()
            )
            buf = torch.randn(batch, self.n, 2, dtype=real, device=device)
            tables = [torch.randn(nf, 2, dtype=real, device=device)]
            if passes == 3:
                tables.append(torch.randn(r_last, 2, dtype=real, device=device))
            if twrows:
                tables.append(torch.randn(twrows, extent, 2, dtype=real, device=device))
            return [buf, *tables, torch.empty_like(buf)]

        return supply

    def autotune(self, warmup: int = 25, rep: int = 50) -> None:
        """Tune each factor kernel over its width and stride neighbours."""
        tile: list = []
        pad: list = []
        for index, builder in enumerate(self.kernel):
            width, strides = self.plan.tile[index], self.plan.pad[index]
            seed = {"tw": width, **dict(zip(("row", "grp"), strides, strict=False))}
            # The default width halved and doubled, then each stride widened by 2.
            candidates = [(tw, strides) for tw in (width, width // 2, width * 2)]
            candidates += [
                (width, strides[:i] + (strides[i] + 2,) + strides[i + 1 :])
                for i in range(len(strides))
            ]
            candidates = [
                {"tw": tw, **dict(zip(("row", "grp"), s, strict=False))}
                for tw, s in dict.fromkeys(candidates)
                if self._fits(index, tw, s)
            ]
            won = dict(seed)
            if len(candidates) > 1:
                tuned = self.tune_jit_kernel(
                    builder,
                    candidates,
                    warmup=warmup,
                    rep=rep,
                    seed_config=seed,
                    supply_prog=self._sub_kernel_supply(index),
                )
                won.update(tuned.config)
            tile.append(won["tw"])
            pad.append(tuple(won[name] for name in ("row", "grp") if name in seed))
        self._publish_tuned({"tile": tuple(tile), "pad": tuple(pad)})

    def _build_tables(self, device: torch.device) -> tuple:
        """``(w1, w2, twlut)``; twiddle-table row r is ``W_m^(twiddle_exp[r] * j_a)``."""
        real = self.dtype.to_real()
        factors = self.plan.factors
        passes = [_pass_tables(f, self.dtype, device) for f in factors]
        twlut = []
        for level, exps in enumerate(self.plan.twiddle_exp):
            m = math.prod(factors[level:])
            ja = torch.arange(math.prod(factors[level + 1 :]), dtype=torch.int64)
            rows = []
            for e in exps:
                idx = (e * ja) % m
                quadrant = idx // (m // 4)
                ang = -2.0 * math.pi * (idx % (m // 4)).to(torch.float64) / m
                re, im = torch.cos(ang), torch.sin(ang)
                # (re + i*im) * (-i)**q, written as the swap and sign flip it is.
                out_re = torch.where(
                    quadrant == 0,
                    re,
                    torch.where(quadrant == 1, im, torch.where(quadrant == 2, -re, -im)),
                )
                out_im = torch.where(
                    quadrant == 0,
                    im,
                    torch.where(quadrant == 1, -re, torch.where(quadrant == 2, -im, re)),
                )
                rows.append(torch.stack([out_re, out_im], dim=1))
            twlut.append(torch.stack(rows, dim=0).to(real).to(device).contiguous())
        return tuple(p[0] for p in passes), tuple(p[1] for p in passes), tuple(twlut)

    def _transform(self, x_pair: torch.Tensor) -> torch.Tensor:
        """Transform interleaved input, $[B \\times n \\times 2]$, one launch per factor."""
        w1, w2, twlut = self._tables_on(x_pair.device)
        # x -> t -> y, or x -> t -> y -> t with three kernels; per-call buffers
        # keep one kernel object safe across streams.
        t_pair = torch.empty_like(x_pair)
        y_pair = torch.empty_like(x_pair)
        programs = self.program(self._compile)
        chain = [x_pair, t_pair, y_pair, t_pair][: len(programs) + 1]
        for i, program in enumerate(programs):
            # A two-pass factor's kernel takes no pass-2 table.
            tables = (w1[i],) if len(self.plan.radix[i]) == 2 else (w1[i], w2[i])
            if i < len(twlut):
                tables += (twlut[i],)
            program(chain[i], *tables, chain[i + 1])
        return chain[-1]

    def _compile(self, cfg: dict[str, Any]) -> tuple:
        """The factor programs, in launch order, compiled at *cfg*'s tiles and strides."""
        tile, pad = cfg["tile"], cfg["pad"]
        return tuple(
            CompiledProgram(build(tile[i], *pad[i])) for i, build in enumerate(self.kernel)
        )

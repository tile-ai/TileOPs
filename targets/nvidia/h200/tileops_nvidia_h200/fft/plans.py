"""Power-of-two complex-to-complex FFT plans, one per (length, dtype) in ``FFT_PLANS``.

Where a plan does not fit an architecture's block shared memory, ``FFT_NARROW_PLANS`` holds
a decomposition that does, for that architecture only.
"""

import dataclasses
import functools
import math

import torch

from tileops._kernels.build_target import target_cache
from tileops_nvidia_h200.constants import BLOCK_SHARED_BYTES_OPT_IN
from tileops_nvidia_h200.fft._passes import (
    _factor_passes,
    _factor_radix,
    _four_pass_rows,
    _four_step_smem,
    _twiddle_exps,
)
from tileops_nvidia_h200.fft.four_step import (
    _build_four_step_a,
    _build_four_step_b,
)
from tileops_nvidia_h200.fft.one_cta import (
    _build_four_pass,
    _build_packed_256,
    _build_packed_512,
    _build_three_pass,
    _build_tiny,
    _build_warp8,
)

__all__: list[str] = []


@dataclasses.dataclass(frozen=True)
class _FFTPlan:
    """The launch-order factors, layouts, builders, and architectures for one call."""

    factors: tuple
    radix: tuple
    tile: tuple
    pad: tuple
    twiddle_exp: tuple
    builders: tuple
    itemsize: int  # bytes per real
    archs: tuple = ()  # architectures whose block shared-memory limit the default fits

    @property
    def decomposed(self) -> bool:
        """Whether this plan takes more than one kernel launch."""
        return len(self.factors) > 1

    @property
    def fixed_pad(self) -> bool:
        """Whether this one-CTA plan sizes its shared memory from the length alone."""
        return self.pad[0] == (0, 0)

    def geometry(self, index: int) -> tuple:
        """``(factor, threads per transform, grid extent, table rows, last radix)`` of a kernel."""
        nf = self.factors[index]
        column = index < len(self.factors) - 1
        extent = math.prod(self.factors[index + 1 :]) if column else self.factors[0]
        twrows = len(self.twiddle_exp[index]) if column else 0
        return nf, nf // 16, extent, twrows, self.radix[index][-1]

    def four_step_smem_bytes(self, index: int, tw: int, pad: tuple) -> int:
        """Shared memory four-step kernel *index* takes at width *tw* and strides *pad*."""
        nf, _lanes, _extent, twrows, r_last = self.geometry(index)
        staged = 2 * (nf // 16) + (2 * r_last if _factor_passes(nf) == 3 else 0) + 2 * twrows * tw
        return (2 * _four_step_smem(nf, tw, pad[0], pad[-1]) + staged) * self.itemsize

    def one_cta_smem_bytes(self, row: int, grp: int) -> int:
        """Shared memory the one-CTA kernel takes; only three-pass kernels read (row, grp)."""
        n = self.factors[0]
        if n <= 32:
            reals = 0
        elif n <= 128:
            lanes = n // 8
            reals = 2 * (64 // lanes) * 8 * (lanes + 1) + 2 * lanes
        elif n == 256:
            reals = 2 * 544
        elif n == 512:
            reals = 2 * 576 * (2 if self.itemsize == 4 else 1) + 2 * 72
        elif len(self.radix[0]) == 4:
            row1, row2 = _four_pass_rows(n)
            reals = 2 * max(16 * row1, 256 * row2) + 2 * (n // 256 + n // 4096)
        else:
            reals = 2 * max(16 * row, 256 * grp) + 2 * (n // 256)
        return reals * self.itemsize

    @property
    def default_smem_bytes(self) -> int:
        """The shared memory the widest kernel of the plan takes at its default config."""
        if not self.decomposed:
            return self.one_cta_smem_bytes(*self.pad[0])
        return max(
            self.four_step_smem_bytes(i, self.tile[i], self.pad[i])
            for i in range(len(self.factors))
        )

    @property
    def smem_cap(self) -> int:
        """The shared memory a config may take and still run on every listed architecture."""
        return min(BLOCK_SHARED_BYTES_OPT_IN[arch] for arch in self.archs)


def _four_step_record(factors: tuple, tile: tuple, dtype: str) -> _FFTPlan:
    """A decomposed plan's record; its caller sets ``archs``."""
    columns = tuple(
        functools.partial(_build_four_step_a, factors, level) for level in range(1, len(factors))
    )
    return _FFTPlan(
        factors=factors,
        radix=tuple(
            (16, _factor_radix(f)) if _factor_passes(f) == 2 else (16, 16, _factor_radix(f))
            for f in factors
        ),
        tile=tile,
        # Odd strides keep s[idx*tw + col] conflict-free.
        pad=tuple(
            (f // 16 + 1,) if _factor_passes(f) == 2 else (f // 16 + 1, f // 256 + 1)
            for f in factors
        ),
        twiddle_exp=tuple(_twiddle_exps(f) for f in factors[:-1]),
        builders=columns + (functools.partial(_build_four_step_b, factors),),
        itemsize=4 if dtype == "complex64" else 8,
    )


def _plan_table() -> dict[tuple, _FFTPlan]:
    """One record per served (length, dtype); every one-CTA builder takes (row, grp)."""

    radix_plan = {
        2: (2,),
        4: (4,),
        8: (8,),
        16: (16,),
        32: (32,),
        64: (8, 8),
        128: (8, 8, 2),
        256: (16, 16),
        512: (8, 8, 8),
        1024: (16, 16, 4),
        2048: (16, 16, 8),
        4096: (16, 16, 16),
        8192: (16, 16, 16, 2),
        16384: (16, 16, 16, 4),
    }
    # (factors, tile) of each decomposed plan.
    four_step_plan = {
        (1 << 14, "complex128"): ((256, 64), (4, 4)),
        (1 << 15, "complex64"): ((256, 128), (16, 4)),
        (1 << 15, "complex128"): ((256, 128), (8, 4)),
        (1 << 16, "complex64"): ((256, 256), (16, 8)),
        (1 << 16, "complex128"): ((256, 256), (8, 4)),
        (1 << 17, "complex64"): ((128, 1024), (16, 4)),
        (1 << 17, "complex128"): ((128, 1024), (16, 4)),
        (1 << 18, "complex64"): ((256, 1024), (16, 4)),
        (1 << 18, "complex128"): ((256, 1024), (8, 4)),
        (1 << 19, "complex64"): ((256, 2048), (32, 4)),
        (1 << 19, "complex128"): ((256, 2048), (8, 2)),
        (1 << 20, "complex64"): ((1024, 1024), (8, 4)),
        (1 << 20, "complex128"): ((1024, 1024), (4, 4)),
        (1 << 21, "complex64"): ((1024, 2048), (8, 4)),
        (1 << 21, "complex128"): ((1024, 2048), (4, 2)),
        (1 << 22, "complex64"): ((2048, 2048), (8, 4)),
        (1 << 22, "complex128"): ((2048, 2048), (4, 4)),
        (1 << 23, "complex64"): ((2048, 4096), (8, 4)),
        (1 << 23, "complex128"): ((2048, 4096), (4, 2)),
        (1 << 24, "complex64"): ((4096, 4096), (4, 4)),
        (1 << 24, "complex128"): ((4096, 4096), (2, 2)),
        (1 << 25, "complex64"): ((256, 512, 256), (32, 16, 8)),
        (1 << 25, "complex128"): ((256, 512, 256), (8, 4, 8)),
        (1 << 26, "complex64"): ((512, 512, 256), (16, 16, 8)),
        (1 << 26, "complex128"): ((512, 512, 256), (4, 4, 8)),
        (1 << 27, "complex64"): ((256, 512, 1024), (32, 16, 8)),
        (1 << 27, "complex128"): ((256, 512, 1024), (32, 4, 4)),
        (1 << 28, "complex64"): ((512, 512, 1024), (16, 16, 8)),
        (1 << 28, "complex128"): ((512, 512, 1024), (4, 4, 4)),
    }

    def _smem_pad(n: int, radix: tuple) -> tuple:
        """The conflict-free (row, grp) strides of a three-pass plan; (0, 0) for the others.

        Pass 2 spreads over the banks when row % 32 == r3; pass 3 when grp is odd.
        """
        if n < 1024 or len(radix) == 4:
            return 0, 0
        threads = n // 16
        r3 = radix[2]
        return threads + (r3 - threads) % 32, r3 + 1 - r3 % 2

    records = {}
    for n, radix in radix_plan.items():
        for dtype in ("complex64", "complex128"):
            if (n, dtype) in four_step_plan:
                continue
            if n <= 32:
                builder = functools.partial(_build_tiny, n, 1 if n <= 4 else 2)
            elif n <= 128:
                builder = functools.partial(_build_warp8, n)
            elif n == 256:
                builder = _build_packed_256
            elif n == 512:
                builder = functools.partial(_build_packed_512, 64 if dtype == "complex64" else 48)
            elif n <= 4096:
                builder = functools.partial(_build_three_pass, n)
            else:
                builder = functools.partial(_build_four_pass, n)
            records[n, dtype] = _FFTPlan(
                factors=(n,),
                radix=(radix,),
                tile=(),
                pad=(_smem_pad(n, radix),),
                twiddle_exp=(),
                builders=(builder,),
                itemsize=4 if dtype == "complex64" else 8,
            )
    for (n, dtype), (factors, tile) in four_step_plan.items():
        records[n, dtype] = _four_step_record(factors, tile, dtype)
    records = {
        key: dataclasses.replace(
            plan,
            archs=tuple(
                arch
                for arch, cap in BLOCK_SHARED_BYTES_OPT_IN.items()
                if plan.default_smem_bytes <= cap
            ),
        )
        for key, plan in records.items()
    }
    return dict(sorted(records.items(), key=lambda kv: (kv[0][0], kv[0][1] != "complex64")))


def _narrow_plan_table() -> dict[tuple, _FFTPlan]:
    """One decomposed record per ``narrow_plan`` key, naming the architectures it alone serves."""

    narrow_plan = {
        (1 << 13, "complex128"): ((128, 64), (4, 8)),
        (1 << 14, "complex64"): ((256, 64), (16, 16)),
        (1 << 22, "complex64"): ((2048, 2048), (4, 4)),
        (1 << 22, "complex128"): ((2048, 2048), (2, 2)),
        (1 << 23, "complex64"): ((2048, 4096), (4, 2)),
        (1 << 23, "complex128"): ((2048, 4096), (2, 1)),
        (1 << 24, "complex64"): ((4096, 4096), (2, 2)),
        (1 << 24, "complex128"): ((4096, 4096), (1, 1)),
        (1 << 27, "complex128"): ((256, 512, 1024), (16, 4, 4)),
    }
    records = {}
    for (n, dtype), (factors, tile) in narrow_plan.items():
        plan = _four_step_record(factors, tile, dtype)
        records[n, dtype] = dataclasses.replace(
            plan,
            archs=tuple(
                arch
                for arch, cap in BLOCK_SHARED_BYTES_OPT_IN.items()
                if arch not in FFT_PLANS[n, dtype].archs and plan.default_smem_bytes <= cap
            ),
        )
    return records


FFT_PLANS: dict[tuple, _FFTPlan] = _plan_table()
FFT_NARROW_PLANS: dict[tuple, _FFTPlan] = _narrow_plan_table()


def _plan_for(n: int, dtype: str, arch: int, decomposed: bool) -> _FFTPlan | None:
    """The record serving (n, dtype) on *arch* with *decomposed* launches, if one does."""
    narrow = FFT_NARROW_PLANS.get((n, dtype))
    plan = narrow if narrow is not None and arch in narrow.archs else FFT_PLANS.get((n, dtype))
    if plan is None or arch not in plan.archs or plan.decomposed != decomposed:
        return None
    return plan


@target_cache(maxsize=len(FFT_PLANS) + len(FFT_NARROW_PLANS))
def _fft_builders(plan: _FFTPlan) -> tuple:
    """One JIT builder per kernel of *plan*, in launch order."""
    real = "float32" if plan.itemsize == 4 else "float64"
    return tuple(build(real) for build in plan.builders)


def _pass_tables(n: int, dtype: torch.dtype, device: torch.device) -> tuple:
    """Length n's full-circle table and pass-2 bases, built in float64 and cast once."""
    real = dtype.to_real()
    ang = -2.0 * math.pi * torch.arange(n, dtype=torch.float64) / n
    ang2 = -2.0 * math.pi * torch.arange(max(1, n // 256), dtype=torch.float64) / max(1, n // 16)
    circle = torch.stack([torch.cos(ang), torch.sin(ang)], dim=1)
    base2 = torch.stack([torch.cos(ang2), torch.sin(ang2)], dim=1)
    return circle.to(real).to(device), base2.to(real).to(device)

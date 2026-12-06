"""Configuration and selection policy for ``GEMMTemplate``.

``GroupedGEMMSpec`` contains compile-time kernel parameters; ``GEMMDesc``
describes one call and drives tile selection.
"""

import dataclasses
import enum
import functools
import math

from tileops._kernels.constants import (
    BLOCK_SHARED_BYTES_OPT_IN,
    SHARED_BUFFER_ALIGN_BYTES,
    WGMMA_ROWS,
)
from tileops._kernels.tiling import align_up

__all__ = [
    "ACTIVATIONS",
    "CONFIG_KEYS",
    "INTERLEAVED_ACTIVATIONS",
    "PER_GROUP_TYPES",
    "PER_ROW_TYPES",
    "SWIGLUOAI_ALPHA",
    "SWIGLUOAI_LIMIT",
    "GEMMDesc",
    "GEMMType",
    "GroupedGEMMSpec",
    "Major",
    "complete_config",
    "config_from_spec",
    "dense_block_n",
    "get_best_config",
    "layout_candidates",
    "legal_configs",
    "spec_from_config",
]


# Gated activations the epilogue can fuse: B holds gate and up along N, in the row order
# GEMMTemplate's docstring gives each, and C has N / 2 columns.
ACTIVATIONS = ("none", "silu_and_mul", "gelu_and_mul", "swigluoai")
# The fused activations whose B interleaves gate and up rows rather than stacking them.
INTERLEAVED_ACTIVATIONS = ("swigluoai",)
# swigluoai's fixed alpha and limit, the constants of gpt-oss's reference ``swiglu``. Both
# grouped GEMM kernels' epilogues read them, so the two compute one activation.
SWIGLUOAI_ALPHA = 1.702
SWIGLUOAI_LIMIT = 7.0
# 16-bit outputs one row-masked vector store moves, one 16-byte copy. The spec cuts a tight
# ping-pong tile's output into chunks of whole vectors, and the template stores them.
ROW_STORE_VECTOR = 8
# The template parameters a config names; ``spec_from_config`` takes any of them.
CONFIG_KEYS = (
    "block_m",
    "block_n",
    "block_k",
    "num_stages",
    "epilogue_stage_n",
    "epilogue_buffers",
    "swizzle_group_m",
    "a_box_rows",
    "num_math_wgs",
    "pingpong",
)


@dataclasses.dataclass(frozen=True)
class _HeuristicPolicy:
    """The constants the selector reads: SM90 hardware facts, fitted values, and an
    exclusion that patches a tile the cost function misprices."""

    # Hardware, SM90.
    smem_capacity: int = BLOCK_SHARED_BYTES_OPT_IN[90]
    element_bytes: int = 2
    max_stages: int = 16
    smem_alignment_slack: int = 6 * 1024
    # A TMA store box of a 128-byte-swizzled staging buffer spans 128 bytes of a row.
    store_box_bytes: int = 128
    # Bytes a cycle one SM reads from L2 and from its L1, and the L2's total: 8 TB/s at a
    # 1.3 GHz clock.
    l2_bytes_per_sm_cycle: float = 64.0
    l1_bytes_per_sm_cycle: int = 128
    l2_bytes_per_cycle: float = 8e6 / 1.3e3

    # The candidate set `layout_candidates` enumerates.
    block_k: int = 64
    block_n_step: int = 64
    block_n_max: int = 256

    # Fitted: a shallow ring costs only with few waves and too few tiles to fill the SMs.
    shallow_wave_limit: int = 4
    shallow_tiles_per_sm: float = 2.5
    hiding_stages: int = 4

    # The cost function ranks no 192-wide psum tile; it is slower than the 128-wide tile it
    # would displace.
    block_n_excluded: tuple[int, ...] = (192,)

    @property
    def barrier_bytes(self) -> int:
        return self.max_stages * 8 * 2


@dataclasses.dataclass(frozen=True)
class _CalibratedBands:
    """Selection bands fitted on one calibrated board, refitted as `_HeuristicPolicy`'s are."""

    # Depth to reach, depth past which not to bother, wave count past which the store
    # rounds are all that is left.
    staged_epilogue_stages: int = 4
    staged_epilogue_depth_cap: int = 6
    staged_epilogue_wave_limit: int = 20
    # Waves from which a tight tile stops taking the two-buffer staged epilogue for the
    # three-stage whole-width one.
    buffered_epilogue_wave_limit: int = 9

    # The band where one tile beats whatever the cost function scores: groups whose mean
    # rows fit one row tile of it, so each group's B is read by one row of tiles.
    short_group_min_k: int = 1024
    short_group_unfused_max_n: int = 5120
    short_group_tile: tuple[int, int, int] = (64, 128, 128)
    short_group_a_box_rows: int = 16

    # The mean rows a group past which, and up to which, a tight group takes the ping-pong
    # tile; a fused gated GEMM and an unfused one each have their own band.
    fused_group_min_rows: int = 96
    fused_group_max_rows: int = 128
    unfused_group_min_rows: int = 128
    unfused_group_max_rows: int = 192
    pingpong_group_tile: tuple[int, int, int] = (64, 256, 64)
    # Past the unfused band, the narrower width a ping-pong tile takes where that width's
    # slot share is the larger; WGMMA issues it as one instruction per 16 of K.
    pingpong_narrow_n: int = 192
    # Past the unfused band, the factor by which the ping-pong tile's slot share must beat
    # the 128-row tile's to pay for loading B once per 64 rows rather than 128.
    pingpong_slot_share_ratio: float = 1.125
    # The activations the short-group and ping-pong bands were fitted on.
    fitted_activations: tuple[str, ...] = ("none", "silu_and_mul", "swigluoai")


class GEMMType(str, enum.Enum):
    """Which rows of ``A`` and which ``B`` a tile reads.

    * ``DENSE``: one ordinary 2-D GEMM, with no group metadata.
    * ``M_GROUPED_ALIGNED_PER_ROW``: rows are
      packed per group into segments whose length is a multiple of ``block_m``,
      ``grouped_layout[row]`` names the group of each row, and rows past the
      last group carry ``num_groups``.
    * ``M_GROUPED_ALIGNED_PSUM``:
      ``grouped_layout[g]`` is the prefix-sum end row of group ``g``, and each
      group starts at the previous end rounded up to ``block_m``.
    * ``M_GROUPED_TIGHT_PSUM``: TileOPs' ``tight_physical_psum``. As the aligned
      psum layout but each group starts exactly at the previous end, so a
      group's last tile is stored with a row mask.
    * ``M_GROUPED_TIGHT_PER_ROW``: tight rows described by a non-decreasing
      group id per row rather than prefix-sum ends.
    * ``M_GROUPED_MASKED``: ``A`` and ``C`` carry a
      leading group dim of ``max_m`` rows each and ``grouped_layout[g]`` is the
      valid row count.
    * ``BATCHED``: independent GEMMs on a leading batch dim of ``A``, ``B``, ``C``.
    * ``K_GROUPED_CONTIGUOUS``: the groups are
      packed along ``K``: ``A`` is ``[M, sum_k]``, ``B`` is ``[N, sum_k]``,
      ``grouped_layout[g]`` is group ``g``'s ``K`` and ``C`` is ``[G, M, N]``. A group
      with no rows of K stores zeros.
    """

    DENSE = "dense"
    M_GROUPED_ALIGNED_PER_ROW = "m_grouped_aligned_per_row"
    M_GROUPED_ALIGNED_PSUM = "m_grouped_aligned_psum"
    M_GROUPED_TIGHT_PSUM = "m_grouped_tight_psum"
    M_GROUPED_TIGHT_PER_ROW = "m_grouped_tight_per_row"
    M_GROUPED_MASKED = "m_grouped_masked"
    BATCHED = "batched"
    K_GROUPED_CONTIGUOUS = "k_grouped_contiguous"


_ALIGNED_TYPES = (GEMMType.M_GROUPED_ALIGNED_PER_ROW, GEMMType.M_GROUPED_ALIGNED_PSUM)
_CALIBRATED_PSUM_TYPES = (
    GEMMType.M_GROUPED_TIGHT_PSUM,
    GEMMType.M_GROUPED_ALIGNED_PSUM,
)
PER_GROUP_TYPES = (
    GEMMType.M_GROUPED_MASKED,
    GEMMType.M_GROUPED_ALIGNED_PSUM,
    GEMMType.M_GROUPED_TIGHT_PSUM,
    GEMMType.M_GROUPED_TIGHT_PER_ROW,
)
# The types whose grouped_layout is one entry per row rather than per group.
PER_ROW_TYPES = (GEMMType.M_GROUPED_ALIGNED_PER_ROW, GEMMType.M_GROUPED_TIGHT_PER_ROW)
# One full tile grid per group, and no M-grouping to constrain the tile.
_FLAT_LIKE_TYPES = (GEMMType.DENSE, GEMMType.BATCHED, GEMMType.K_GROUPED_CONTIGUOUS)
# The types whose staged epilogue alternates two buffers, each chunk's store left in
# flight while the next stages: GroupedGEMMFwdOp's M- and K-grouped layouts.
_BUFFERED_EPILOGUE_TYPES = (GEMMType.M_GROUPED_TIGHT_PSUM, GEMMType.K_GROUPED_CONTIGUOUS)


class Major(str, enum.Enum):
    """Which logical dim is contiguous in memory for an operand."""

    K = "k"
    MN = "mn"


@dataclasses.dataclass(frozen=True)
class GroupedGEMMSpec:
    """One instantiation of the kernel template.

    Every field is a compile-time parameter of the kernel; two specs that
    differ in any field are two distinct compiled kernels. ``shape_m`` /
    ``shape_n`` / ``shape_k`` are ``0`` for a dimension left dynamic. ``a_strides`` and
    ``c_strides`` are the element strides of a batched GEMM's A and C storage, ending in 1;
    empty for contiguous storage. ``rounded_gate`` gives a dense ``silu_and_mul`` the epilogue
    that rounds gate and up to ``cd_dtype`` before ``SiLUAndMulFwdKernel``'s SiLU.
    """

    gemm_type: GEMMType
    major_a: Major
    major_b: Major
    ab_dtype: str
    cd_dtype: str
    num_groups: int
    shape_m: int
    shape_n: int
    shape_k: int
    block_m: int
    block_n: int
    block_k: int
    num_stages: int
    num_math_threads: int
    num_sms: int
    activation: str = "none"
    epilogue_stage_n: int = 0
    epilogue_buffers: int = 1
    swizzle_group_m: int = 0
    # A ``[G, N]`` bias in B's row order and the operand dtype, added to the fp32
    # accumulator before the activation and the cast. Only the M-grouped GEMMs take one.
    has_bias: bool = False
    # Two math warp-groups that each run whole ``block_m``-row tiles in turn, rather than
    # splitting one tile's rows between them.
    pingpong: bool = False
    # Rows of each A box a tight-psum tile loads, issuing only the boxes its live rows reach;
    # 0 loads the warp-group's rows in one box. The tile's other A rows hold stale shared
    # memory, which reaches only output rows the row-masked store drops.
    a_box_rows: int = 0
    # A tight psum ``grouped_layout`` holds each group's start row rather than its end; the
    # last group ends at ``m``.
    group_starts: bool = False
    rounded_gate: bool = False
    a_strides: tuple[int, ...] = ()
    c_strides: tuple[int, ...] = ()

    def __post_init__(self) -> None:
        if self.activation not in ACTIVATIONS:
            raise ValueError(f"activation must be one of {ACTIVATIONS}, got {self.activation!r}")
        if self.rounded_gate and (
            self.activation != "silu_and_mul" or self.gemm_type is not GEMMType.DENSE
        ):
            raise ValueError("a rounded gate serves only the dense silu_and_mul epilogue")
        if self.group_starts and self.gemm_type is not GEMMType.M_GROUPED_TIGHT_PSUM:
            raise ValueError(f"group starts describe tight psum rows, not {self.gemm_type.value}")
        if self.has_bias and self.gemm_type in _FLAT_LIKE_TYPES:
            raise ValueError(
                f"a bias is one row per group: only the M-grouped GEMMs take one, not "
                f"{self.gemm_type.value}"
            )
        if self.activation in INTERLEAVED_ACTIVATIONS and self.gemm_type in _FLAT_LIKE_TYPES:
            raise ValueError(
                f"{self.activation} reads an interleaved B: only the M-grouped GEMMs take it, not "
                f"{self.gemm_type.value}"
            )
        c_tile_n = self.block_n // 2 if self.activation != "none" else self.block_n
        if self.epilogue_stage_n < 0:
            raise ValueError("epilogue_stage_n must be non-negative")
        if self.epilogue_stage_n:
            if self.activation != "none":
                raise ValueError(
                    "epilogue_stage_n takes an unfused GEMM: a fused epilogue writes the whole "
                    "tile into shared memory at once, so its output cannot leave in chunks"
                )
            if c_tile_n % self.epilogue_stage_n:
                raise ValueError("epilogue_stage_n must divide the output tile width")
        if self.epilogue_buffers not in (1, 2):
            raise ValueError(f"epilogue_buffers must be 1 or 2, got {self.epilogue_buffers}")
        if self.epilogue_buffers == 2 and (
            not self.epilogue_stage_n
            or (
                self.gemm_type not in _BUFFERED_EPILOGUE_TYPES
                and not (self.pingpong and self.gemm_type is GEMMType.BATCHED)
            )
        ):
            raise ValueError(
                "two epilogue buffers take a staged epilogue (epilogue_stage_n) of a "
                "K-grouped, tight psum or batched ping-pong GEMM"
            )
        if self.epilogue_buffers == 2 and (c_tile_n // self.epilogue_stage_n) % 2:
            # Each tile restarts on the first buffer, so a tile's last store must leave
            # from the second for the next tile's wait to cover it.
            raise ValueError("two epilogue buffers take an even number of epilogue chunks")
        if self.swizzle_group_m and self.gemm_type is not GEMMType.DENSE:
            raise ValueError("swizzle_group_m only supports dense GEMM")
        if self.swizzle_group_m < 0:
            raise ValueError("swizzle_group_m must be non-negative")
        if self.activation != "none" and self.major_b is not Major.K:
            raise ValueError(
                "a fused gated activation half-loads the B tile; an MN-major B would split "
                "the 128-byte swizzle atom, so it takes a K-major B"
            )
        if self.activation != "none" and self.gemm_type is GEMMType.K_GROUPED_CONTIGUOUS:
            raise ValueError("a fused gated activation needs a per-group B; K-grouped has one B")
        if self.activation != "none" and self.block_n % 16:
            raise ValueError(
                "a fused gated activation splits block_n into gate and up halves, each laid out "
                f"over the accumulator in columns of 8: block_n must be a multiple of 16, got "
                f"{self.block_n}"
            )
        if self.ab_dtype not in ("bfloat16", "float16"):
            raise ValueError(f"ab_dtype must be bfloat16 or float16, got {self.ab_dtype!r}")
        if self.cd_dtype not in (self.ab_dtype, "float32"):
            raise ValueError(
                f"cd_dtype must be the operand dtype or float32, got {self.cd_dtype!r} "
                f"for {self.ab_dtype} operands"
            )
        if self.block_m not in (64, 128, 256):
            raise ValueError(f"block_m must be 64, 128 or 256, got {self.block_m}")
        if self.block_n % 8 or not 8 <= self.block_n <= 256:
            raise ValueError(f"block_n must be a multiple of 8 in [8, 256], got {self.block_n}")
        if self.block_k not in (64, 128):
            raise ValueError(f"block_k must be 64 or 128, got {self.block_k}")
        if self.num_math_threads not in (128, 256):
            raise ValueError("num_math_threads must be 128 or 256")
        # A tight psum tile stores each staged chunk before it stages the next, so it takes
        # one staging buffer; a 16-bit chunk's ragged rows leave under a mask in 16-byte
        # vectors, so a chunk is whole vectors. A batched tile is whole, so its stores may
        # alternate two buffers.
        tight_pingpong = (
            self.gemm_type is GEMMType.M_GROUPED_TIGHT_PSUM
            and self.block_m == 64
            and self.epilogue_stage_n % ROW_STORE_VECTOR == 0
        )
        batched_pingpong = self.gemm_type is GEMMType.BATCHED and self.block_m == 128
        if self.pingpong and (
            self.num_math_warpgroups != 2
            or (self.epilogue_buffers != 1 and not batched_pingpong)
            or not (tight_pingpong or batched_pingpong)
        ):
            raise ValueError(
                "ping-pong runs two math warp-groups through shared staging buffers, over "
                "64-row tiles of a tight psum layout through one buffer, whole or in chunks of "
                f"a multiple of {ROW_STORE_VECTOR} columns, or over 128-row batched "
                f"tiles; got {self.num_math_warpgroups} groups, block_m={self.block_m}, "
                f"{self.epilogue_buffers} buffers of {self.epilogue_stage_n or 'the tile'}, "
                f"{self.gemm_type.value}"
            )
        if not self.pingpong and self.block_m // self.num_math_warpgroups not in (64, 128):
            raise ValueError(
                f"num_math_threads={self.num_math_threads} makes each math warpgroup own "
                f"{self.block_m // self.num_math_warpgroups} rows; expected 64 or 128"
            )
        if self.num_stages < 2:
            # The mainloop keeps one WGMMA group in flight and releases a stage
            # one k-step late, so with a single stage producer and consumer wait
            # on each other for ever.
            raise ValueError("num_stages must be at least 2")
        if self.num_sms < 1 or min(self.shape_m, self.shape_n, self.shape_k) < 0:
            raise ValueError("num_sms must be positive and static dims non-negative")
        if self.gemm_type not in _FLAT_LIKE_TYPES and self.major_a is not Major.K:
            raise ValueError("m-grouped GEMM requires a K-major A")
        if self.num_groups < 1:
            raise ValueError("num_groups must be positive")
        if self.block_m > 128 and self.block_n > 128:
            raise ValueError("block_m and block_n cannot both exceed 128 (register budget)")
        if self.block_m > 128 and self.cd_dtype == "float32":
            raise ValueError("block_m=256 is only offered for a 16-bit output")
        if self.a_box_rows < 0:
            raise ValueError(f"a_box_rows must be non-negative, got {self.a_box_rows}")
        # Only the short-group tile loads A in boxes: a ping-pong warp-group's, or the one
        # warp-group's, whose rows are the whole tile's.
        if self.a_box_rows and (
            self.gemm_type is not GEMMType.M_GROUPED_TIGHT_PSUM
            or self.major_a is not Major.K
            or (self.num_math_warpgroups != 1 and not self.pingpong)
            or self.a_box_rows % 8
            or self.block_m % self.a_box_rows
        ):
            raise ValueError(
                "a_box_rows splits the K-major tight-psum A tile of a warp-group that owns its "
                f"tile's rows into boxes of a multiple of 8 rows dividing its {self.block_m} "
                f"rows, got {self.a_box_rows}"
            )

    @property
    def num_math_warpgroups(self) -> int:
        return self.num_math_threads // 128

    @property
    def vector_row_store(self) -> bool:
        """Whether a ragged tile's row-masked store copies eight 16-bit outputs a step.

        Otherwise TileLang guards and stores each element; a chunked ping-pong tile pays that
        store once per chunk with no mainloop under it.
        """
        return (
            self.pingpong
            and self.gemm_type is GEMMType.M_GROUPED_TIGHT_PSUM
            and bool(self.epilogue_stage_n)
            and self.cd_dtype == self.ab_dtype
        )

    @property
    def native_wgmma(self) -> bool:
        """Whether the template issues each K step through ``dense_wgmma_helper.h``: one
        WGMMA per 16 of K on a dense tile's 64-row warp-group share of K-major operands."""
        return (
            self.major_a is Major.K
            and self.major_b is Major.K
            and self.block_k == 64
            # 224-wide dense tiles issue through the helper; T.wgmma_gemm runs them slower.
            and self.block_n == 224
            and self.gemm_type is GEMMType.DENSE
            and self.block_m // self.num_math_warpgroups == 64
        )


@dataclasses.dataclass(frozen=True)
class GEMMDesc:
    """What a call asks for; the selector's input.

    ``static_dims`` names the dimensions baked into the kernel; the others stay
    dynamic. ``expected_m`` feeds the cost
    model only and defaults to the call's own ``m``; for the per-group layouts
    it is the rows per group the model should plan for, which a caller who
    knows the routing is skewed sets to the large experts' size rather than
    the mean. ``m_alignment`` is the segment alignment of an m-grouped layout
    and fixes ``block_m`` for it.
    """

    gemm_type: GEMMType
    m: int
    n: int
    k: int
    num_groups: int
    major_a: Major
    major_b: Major
    cd_dtype: str
    num_sms: int
    static_dims: str = "nk"
    ab_dtype: str = "bfloat16"
    m_alignment: int = 128
    expected_m: int = 0
    activation: str = "none"
    # The board's calibration key (``tileops._utils.calibration_key``), or ``None``.
    calibration: "str | None" = None
    has_bias: bool = False
    # ``GroupedGEMMSpec.group_starts``: what the call's tight psum metadata holds.
    group_starts: bool = False
    # ``GroupedGEMMSpec.rounded_gate``: the epilogue the call's activation rounds through.
    rounded_gate: bool = False

    # Unannotated, so neither is a dataclass field.
    # One instance for the process: nothing varies it per call.
    _POLICY = _HeuristicPolicy()
    # The bands by calibrated board (``tileops._utils.calibration_key``). A board without an
    # entry is served by the cost function alone.
    _CALIBRATED_BANDS = {"h200": _CalibratedBands()}

    @property
    def policy(self) -> _HeuristicPolicy:
        """The selector's constants; a class attribute so it stays out of the descriptor's
        equality and ``get_best_config``'s cache key."""
        return self._POLICY

    @property
    def fused(self) -> bool:
        return self.activation != "none"

    @property
    def bands(self) -> "_CalibratedBands | None":
        """The bands fitted on this device's calibrated board, or ``None`` without one."""
        return self._CALIBRATED_BANDS.get(self.calibration)

    @property
    def c_cols(self) -> int:
        """Columns of C: half of N when the gated activation is fused."""
        return self.n // 2 if self.fused else self.n

    def __post_init__(self) -> None:
        if self.activation not in ACTIVATIONS:
            raise ValueError(f"activation must be one of {ACTIVATIONS}, got {self.activation!r}")
        if any(c not in "mnk" for c in self.static_dims):
            raise ValueError(f"static_dims may only name m, n, k; got {self.static_dims!r}")
        if self.num_sms < 1:
            raise ValueError("the persistent grid needs at least one SM")


@dataclasses.dataclass(frozen=True)
class _Layout:
    block_m: int
    block_n: int
    block_k: int


@dataclasses.dataclass(frozen=True)
class _LayoutFeatures:
    """What one candidate tile does with one call, before any of it is priced.

    The byte fields are whole-call totals over ``num_blocks`` tiles.
    """

    num_blocks: int

    # Waves of the persistent grid, the share of a wave's block slots that are
    # filled, and the tiles an SM runs.
    num_waves: int
    wave_efficiency: float
    tiles_per_sm: float

    l1_bytes: int
    l2_bytes: int
    num_stages: int


def _align(x: int, a: int) -> int:
    return (x + a - 1) // a * a


def _num_stages(
    desc: GEMMDesc, layout: _Layout, epilogue_stage_n: int = 0, epilogue_buffers: int = 1
) -> int:
    cd_bytes = 4 if desc.cd_dtype == "float32" else 2
    c_width = epilogue_stage_n or (layout.block_n // 2 if desc.fused else layout.block_n)
    smem_cd = epilogue_buffers * _align(
        layout.block_m * c_width * cd_bytes, SHARED_BUFFER_ALIGN_BYTES
    )
    prefix_ints = desc.num_groups + 2
    if desc.gemm_type is GEMMType.M_GROUPED_TIGHT_PER_ROW:
        prefix_ints += desc.num_groups
    smem_prefix = _align(prefix_ints * 4, 128)
    policy = desc.policy
    # A biased tile stages its block_n bias values once per math warp-group; GroupedGEMMSpec's
    # num_math_threads of 128 or 256 makes that two at most.
    smem_bias = 2 * layout.block_n * policy.element_bytes if desc.has_bias else 0
    per_stage = (layout.block_m + layout.block_n) * layout.block_k * policy.element_bytes
    if epilogue_buffers == 2:
        # Only the group prefix's padding to the buffers' 1 KB alignment is held back.
        slack = SHARED_BUFFER_ALIGN_BYTES
    elif epilogue_stage_n and desc.gemm_type in (GEMMType.DENSE, GEMMType.BATCHED):
        slack = 0
    else:
        slack = policy.smem_alignment_slack
    budget = policy.smem_capacity - smem_cd - policy.barrier_bytes - slack - smem_prefix - smem_bias
    return min(budget // per_stage, policy.max_stages)


def _deep_enough(desc: GEMMDesc, layout: _Layout) -> bool:
    """Whether ``layout``'s ring is deep enough: three stages, four below a 128x192 tile."""
    stages = _num_stages(desc, layout)
    return stages >= 3 and not (layout.block_m * layout.block_n < 128 * 192 and stages < 4)


def layout_candidates(desc: GEMMDesc) -> list[_Layout]:
    """Every tile layout the template accepts for ``desc`` whose ring is deep enough."""
    if desc.gemm_type in _FLAT_LIKE_TYPES:
        block_m_candidates = [64, 128]
        if desc.cd_dtype != "float32":
            block_m_candidates.append(256)
    elif desc.gemm_type in _ALIGNED_TYPES:
        if desc.m_alignment not in (64, 128, 256):
            raise ValueError(
                f"m-grouped block_m follows the segment alignment, which must be 64, 128 or "
                f"256; got {desc.m_alignment}"
            )
        block_m_candidates = [desc.m_alignment]
    else:
        # Masked and tight rows have no alignment to honour; short groups want 64.
        block_m_candidates = [64, 128]

    policy = desc.policy
    block_n_candidates = list(
        range(policy.block_n_step, policy.block_n_max + 1, policy.block_n_step)
    )
    if desc.gemm_type in _CALIBRATED_PSUM_TYPES:
        block_n_candidates = [bn for bn in block_n_candidates if bn not in policy.block_n_excluded]

    candidates = []
    for block_m in block_m_candidates:
        for block_n in block_n_candidates:
            if block_m > 128 and block_n > 128:
                continue
            layout = _Layout(block_m, block_n, policy.block_k)
            if not _deep_enough(desc, layout):
                continue
            candidates.append(layout)
    if not candidates:
        raise ValueError(f"no legal layout for {desc}")
    return candidates


def _spec(
    desc: GEMMDesc,
    layout: _Layout,
    num_stages: int,
    *,
    epilogue_stage_n: int = 0,
    epilogue_buffers: int = 1,
    swizzle_group_m: int = 0,
    num_math_wgs: int = 0,
    pingpong: bool = False,
    a_box_rows: int = 0,
) -> GroupedGEMMSpec:
    return GroupedGEMMSpec(
        gemm_type=desc.gemm_type,
        major_a=desc.major_a,
        major_b=desc.major_b,
        ab_dtype=desc.ab_dtype,
        cd_dtype=desc.cd_dtype,
        num_groups=desc.num_groups,
        shape_m=desc.m if "m" in desc.static_dims else 0,
        shape_n=desc.n if "n" in desc.static_dims else 0,
        shape_k=desc.k if "k" in desc.static_dims else 0,
        block_m=layout.block_m,
        block_n=layout.block_n,
        block_k=layout.block_k,
        num_stages=num_stages,
        num_math_threads=(
            128 * num_math_wgs if num_math_wgs else (128 if layout.block_m <= 64 else 256)
        ),
        num_sms=desc.num_sms,
        activation=desc.activation,
        epilogue_stage_n=epilogue_stage_n,
        epilogue_buffers=epilogue_buffers,
        swizzle_group_m=swizzle_group_m,
        has_bias=desc.has_bias,
        pingpong=pingpong,
        a_box_rows=a_box_rows,
        group_starts=desc.group_starts,
        rounded_gate=desc.rounded_gate,
    )


@functools.lru_cache(maxsize=1024)  # lint: target-cache allow: facts are in desc
def get_best_config(desc: GEMMDesc) -> GroupedGEMMSpec:
    """Return the selected kernel spec for ``desc``."""

    def _num_m_blocks(block_m: int) -> int:
        """M tiles the schedule will run, counting each group's round-up separately.

        A per-group layout rounds every group independently because tiles cannot
        cross group boundaries.
        """
        if desc.gemm_type in PER_GROUP_TYPES:
            if desc.gemm_type is GEMMType.M_GROUPED_MASKED or desc.expected_m > 0:
                rows_per_group = desc.expected_m if desc.expected_m > 0 else desc.m
            else:
                rows_per_group = desc.m / max(1, desc.num_groups)
            return desc.num_groups * math.ceil(rows_per_group / block_m)
        return math.ceil((desc.expected_m if desc.expected_m > 0 else desc.m) / block_m)

    def _layout_features(layout: _Layout) -> _LayoutFeatures:
        """What ``layout`` makes this call do. Counted, not priced: nothing here is fitted."""
        num_m_blocks = _num_m_blocks(layout.block_m)
        num_n_blocks = math.ceil(desc.n / layout.block_n)
        num_blocks = (
            num_m_blocks
            * num_n_blocks
            * (desc.num_groups if desc.gemm_type in _FLAT_LIKE_TYPES else 1)
        )
        num_waves = math.ceil(num_blocks / desc.num_sms)

        effective_k = desc.k
        if desc.gemm_type is GEMMType.K_GROUPED_CONTIGUOUS:
            # The groups split K between them; a tile runs the mean group's contraction.
            effective_k = math.ceil(desc.k / desc.num_groups)

        elem_ab = desc.policy.element_bytes
        elem_cd = 4 if desc.cd_dtype == "float32" else 2
        c_width = layout.block_n // 2 if desc.fused else layout.block_n
        # The operands cross L2 and L1 once each.
        bytes_ab = effective_k * (layout.block_m + layout.block_n) * elem_ab
        bytes_l1_tc = effective_k * (max(WGMMA_ROWS, layout.block_m) + layout.block_n)
        bytes_l1_tc *= elem_ab
        bytes_l1_tc += layout.block_m * c_width * elem_cd
        bytes_cd = layout.block_m * c_width * elem_cd

        return _LayoutFeatures(
            num_blocks=num_blocks,
            num_waves=num_waves,
            wave_efficiency=num_blocks / (num_waves * desc.num_sms) if num_blocks else 0.0,
            tiles_per_sm=num_blocks / desc.num_sms,
            l1_bytes=(bytes_ab + bytes_l1_tc + bytes_cd) * num_blocks,
            l2_bytes=(bytes_ab + bytes_cd) * num_blocks,
            num_stages=_num_stages(desc, layout),
        )

    def _tile_cycles(features: _LayoutFeatures) -> int:
        """Estimated cycles: the bandwidth a wave moves, over how full that wave is."""
        if features.num_blocks == 0:  # a call with no rows or no columns runs nothing
            return 0

        policy = desc.policy
        l2_bandwidth_per_cycle = int(
            min(policy.l2_bytes_per_sm_cycle * desc.num_sms, policy.l2_bytes_per_cycle)
        )
        l1_bandwidth_per_cycle = policy.l1_bytes_per_sm_cycle * desc.num_sms
        l2_cycles = features.l2_bytes // l2_bandwidth_per_cycle
        l1_cycles = features.l1_bytes // l1_bandwidth_per_cycle
        cycles = max(l1_cycles, l2_cycles) / features.wave_efficiency

        # With few waves on an unfilled device no next tile hides a tile's TMA latency, so
        # charge a ring shallower than ``hiding_stages``.
        if (
            desc.gemm_type in _CALIBRATED_PSUM_TYPES
            and features.num_waves < desc.policy.shallow_wave_limit
            and features.tiles_per_sm < desc.policy.shallow_tiles_per_sm
        ):
            deficit = max(0, desc.policy.hiding_stages - features.num_stages)
            cycles *= 1.0 + deficit / desc.policy.hiding_stages
        return int(cycles)

    def _best_layout(candidates: list[_Layout]) -> _Layout:
        """The tile the cycle model prefers."""
        return min(candidates, key=lambda lay: _tile_cycles(_layout_features(lay)))

    def _short_group_layout() -> _Layout | None:
        """The tile pinned for short tight groups, or ``None`` outside that band."""
        bands = desc.bands
        rows_per_group = math.ceil(desc.m / desc.num_groups)
        if (
            bands is not None
            and desc.gemm_type is GEMMType.M_GROUPED_TIGHT_PSUM
            and desc.ab_dtype == desc.cd_dtype
            and desc.activation in bands.fitted_activations
            and rows_per_group <= bands.short_group_tile[0]
            and desc.k >= bands.short_group_min_k
            and (desc.activation != "none" or desc.n <= bands.short_group_unfused_max_n)
        ):
            tile = _Layout(*bands.short_group_tile)
            if desc.activation == "none":
                return _fuller_short_group_layout(tile)
            return tile
        return None

    def _slot_share(layout: _Layout) -> float:
        """The share of an unfused tight tile grid's slots that hold output: rows over the
        rows its row tiles cover, columns over the columns its column tiles cover, times the
        filled share of its waves."""
        rows = desc.m / (_num_m_blocks(layout.block_m) * layout.block_m)
        cols = desc.n / (math.ceil(desc.n / layout.block_n) * layout.block_n)
        return rows * cols * _layout_features(layout).wave_efficiency

    def _pingpong_group_layout(chosen: _Layout | None) -> _Layout | None:
        """The ping-pong tile: the band's where a band decides, else ``chosen`` if 64 rows high.

        The band's tile is taken for tight groups whose mean rows fall in the band, and for
        unfused groups past it where its slot share beats the 128-row tile's by
        ``pingpong_slot_share_ratio`` (at ``pingpong_narrow_n`` columns where that width's
        share is larger). ``chosen`` is the selector's own tile, or ``None`` where it staged
        its epilogue or halved the short-group tile. An explicit ``expected_m`` keeps the
        cost model's selection.
        """
        bands = desc.bands
        if bands is None:
            return None
        rows_per_group = math.ceil(desc.m / desc.num_groups)
        if desc.fused:
            low, high = bands.fused_group_min_rows, bands.fused_group_max_rows
        else:
            low, high = bands.unfused_group_min_rows, bands.unfused_group_max_rows
        tile = _Layout(*bands.pingpong_group_tile)
        if (
            desc.gemm_type is not GEMMType.M_GROUPED_TIGHT_PSUM
            or desc.major_b is not Major.K
            or desc.ab_dtype != desc.cd_dtype
            or desc.activation not in bands.fitted_activations
            or desc.expected_m != 0
        ):
            return None
        own = chosen if chosen is not None and chosen.block_m == tile.block_m else None
        in_band = low < rows_per_group <= high
        past_band = not desc.fused and rows_per_group > high
        if not (in_band or past_band) or tile not in layout_candidates(desc):
            return own
        if past_band:
            tall = _Layout(2 * tile.block_m, tile.block_n, tile.block_k)
            narrow = dataclasses.replace(tile, block_n=bands.pingpong_narrow_n)
            if _deep_enough(desc, narrow) and _slot_share(narrow) > _slot_share(tile):
                tile = narrow
            if _slot_share(tile) <= bands.pingpong_slot_share_ratio * _slot_share(tall):
                return None
        return tile

    def _fuller_short_group_layout(tile: _Layout) -> _Layout:
        """``tile``, or its half-width where that fills the waves strictly better.

        Busy tiles are estimated as ``min(num_groups, m)`` groups times the column tiles.
        The half-width tile is considered only under two waves of wide tiles and with a
        ring deep enough.
        """

        def _busy_tiles(block_n: int) -> int:
            return min(desc.num_groups, desc.m) * math.ceil(desc.n / block_n)

        def _wave_efficiency(block_n: int) -> float:
            tiles = _busy_tiles(block_n)
            return tiles / (math.ceil(tiles / desc.num_sms) * desc.num_sms)

        narrow = _Layout(tile.block_m, tile.block_n // 2, tile.block_k)
        busy = _busy_tiles(tile.block_n)
        if (
            0 < busy < 2 * desc.num_sms
            and _deep_enough(desc, narrow)
            and _wave_efficiency(narrow.block_n) > _wave_efficiency(tile.block_n)
        ):
            return narrow
        return tile

    def _filled_layout(layout: _Layout) -> _Layout:
        """``layout``, or the half-width tile where ``layout``'s grid leaves SMs idle.

        Tight, unfused groups only: a fused tile's width is its activation's pair.
        """
        if desc.gemm_type is not GEMMType.M_GROUPED_TIGHT_PSUM or desc.fused:
            return layout
        if _layout_features(layout).num_blocks >= desc.num_sms:
            return layout
        narrow = _Layout(layout.block_m, layout.block_n // 2, layout.block_k)
        return narrow if narrow in layout_candidates(desc) else layout

    def _staged_epilogue(layout: _Layout) -> GroupedGEMMSpec | None:
        """A spec that trades a narrower output staging buffer for a deeper mainloop.

        Returns ``None`` where the trade buys no stage or the bands rule it out. The widest
        chunk that reaches ``staged_epilogue_stages`` wins; two staging buffers both count
        against the ring.
        """
        bands = desc.bands
        if desc.activation != "none" or bands is None:
            return None
        buffers = 2 if desc.gemm_type in _BUFFERED_EPILOGUE_TYPES else 1
        tight_types = (GEMMType.M_GROUPED_TIGHT_PER_ROW, GEMMType.M_GROUPED_TIGHT_PSUM)
        num_waves = _layout_features(layout).num_waves
        if desc.gemm_type in tight_types and (
            buffers == 1
            or desc.m < desc.num_groups * layout.block_m
            or num_waves >= bands.buffered_epilogue_wave_limit
        ):
            # A tight group's ragged last tile pays a staging round per chunk under its
            # row-masked store; only two buffers at a mean of block_m rows a group or more,
            # under the wave limit, make chunking pay.
            return None
        base = _num_stages(desc, layout)
        if base >= bands.staged_epilogue_depth_cap:
            return None
        if (
            desc.gemm_type is GEMMType.M_GROUPED_ALIGNED_PSUM
            and num_waves >= bands.staged_epilogue_wave_limit
        ):
            return None
        for stage_n in (layout.block_n // 2, layout.block_n // 4):
            stages = _num_stages(desc, layout, stage_n, buffers)
            if stages > base and stages >= bands.staged_epilogue_stages:
                return _spec(
                    desc, layout, stages, epilogue_stage_n=stage_n, epilogue_buffers=buffers
                )
        return None

    short = _short_group_layout()
    best = short or _filled_layout(_best_layout(layout_candidates(desc)))
    staged = _staged_epilogue(best)
    # A short-group tile halved to fill the waves keeps one warp-group: its short epilogue
    # is not worth hiding on a DRAM-bound call.
    halved = short is not None and short != _Layout(*desc.bands.short_group_tile)
    pingpong_tile = _pingpong_group_layout(None if staged or halved else best)
    if pingpong_tile is not None:
        # An unfused tile stages its output one TMA store box at a time where that, rather
        # than the whole tile, frees shared memory for another ring stage.
        box_n = desc.policy.store_box_bytes // desc.policy.element_bytes
        stage_n, stages = 0, _num_stages(desc, pingpong_tile)
        box_stages = _num_stages(desc, pingpong_tile, box_n)
        if not desc.fused and pingpong_tile.block_n % box_n == 0 and box_stages > stages:
            stage_n, stages = box_n, box_stages
        spec = _spec(
            desc, pingpong_tile, stages, epilogue_stage_n=stage_n, num_math_wgs=2, pingpong=True
        )
    else:
        spec = staged or _spec(desc, best, _num_stages(desc, best))
    if short is not None and desc.major_a is Major.K:
        # A short group fills a few rows of its tile: load only the A boxes they reach.
        spec = dataclasses.replace(spec, a_box_rows=desc.bands.short_group_a_box_rows)
    return spec


def spec_from_config(desc: GEMMDesc, config: dict) -> GroupedGEMMSpec:
    """A spec from an explicit ``config`` instead of the selector.

    ``config`` names ``block_m``, ``block_n`` and optionally the other ``CONFIG_KEYS``. A
    missing ``num_stages`` takes the shared-memory budget's maximum for that tile; one past
    the budget is refused.
    """
    unknown = set(config) - set(CONFIG_KEYS)
    if unknown:
        raise ValueError(f"config names no such template parameter: {sorted(unknown)}")
    layout = _Layout(
        config["block_m"], config["block_n"], config.get("block_k", desc.policy.block_k)
    )
    if desc.gemm_type in _ALIGNED_TYPES and layout.block_m != desc.m_alignment:
        raise ValueError(
            f"an aligned layout's block_m is its segment alignment: the kernel rounds group "
            f"starts up to block_m and reads a tile's group off its first row, so a block_m of "
            f"{layout.block_m} does not fit m_alignment={desc.m_alignment}"
        )
    epilogue_stage_n = config.get("epilogue_stage_n", 0)
    epilogue_buffers = config.get("epilogue_buffers", 1)
    pingpong = config.get("pingpong", False)
    if pingpong and config.get("num_math_wgs", 2) != 2:
        raise ValueError(
            f"ping-pong runs two math warp-groups, got num_math_wgs={config['num_math_wgs']}"
        )
    max_stages = _num_stages(desc, layout, epilogue_stage_n, epilogue_buffers)
    stages = config.get("num_stages", max_stages)
    if not 2 <= stages <= max_stages:
        raise ValueError(
            f"a {layout.block_m}x{layout.block_n}x{layout.block_k} tile fits at most "
            f"{max_stages} stages in shared memory, got num_stages={stages}; the pipeline "
            "needs at least 2"
        )
    return _spec(
        desc,
        layout,
        stages,
        epilogue_stage_n=epilogue_stage_n,
        epilogue_buffers=epilogue_buffers,
        swizzle_group_m=config.get(
            "swizzle_group_m", 16 if desc.gemm_type is GEMMType.DENSE else 0
        ),
        num_math_wgs=2 if pingpong else config.get("num_math_wgs", 0),
        pingpong=pingpong,
        a_box_rows=config.get("a_box_rows", 0),
    )


def config_from_spec(spec: GroupedGEMMSpec) -> dict:
    """The config naming every ``CONFIG_KEYS`` value of *spec*; ``spec_from_config`` on the
    description *spec* was selected for returns *spec* again."""
    return {
        "block_m": spec.block_m,
        "block_n": spec.block_n,
        "block_k": spec.block_k,
        "num_stages": spec.num_stages,
        "epilogue_stage_n": spec.epilogue_stage_n,
        "epilogue_buffers": spec.epilogue_buffers,
        "swizzle_group_m": spec.swizzle_group_m,
        "a_box_rows": spec.a_box_rows,
        "num_math_wgs": spec.num_math_warpgroups,
        "pingpong": spec.pingpong,
    }


def complete_config(desc: GEMMDesc, config: dict) -> dict:
    """The config naming every ``CONFIG_KEYS`` value of the spec ``spec_from_config`` builds
    from the keys *config* states for *desc*; its spec is that spec whatever the selector
    picks."""
    stated = {key: value for key, value in config.items() if value is not None}
    return config_from_spec(spec_from_config(desc, stated))


def legal_configs(desc: GEMMDesc, configs: "list[dict] | None" = None) -> list[dict]:
    """The configs of *configs* that ``spec_from_config`` accepts for *desc*, each completed by
    ``complete_config``.

    Without *configs*, every tile of ``layout_candidates`` at its deepest ring.
    """
    if configs is None:
        configs = [
            {
                "block_m": layout.block_m,
                "block_n": layout.block_n,
                "block_k": layout.block_k,
                "num_stages": _num_stages(desc, layout),
            }
            for layout in layout_candidates(desc)
        ]
    legal = []
    for config in configs:
        try:
            legal.append(complete_config(desc, config))
        except ValueError:
            continue
    return legal


def dense_block_n(rows: int, cols: int, fused: bool, sm_count: int) -> int:
    """The dense template's tile width for a GEMM of ``rows`` x ``cols`` output: of 192, 224
    and 256, the one whose 128-row tiles fill the largest share of the waves they take, a tie
    to the wider. A fused gate/up tile is half output columns.
    """

    def fill(width: int) -> float:
        tiles = -(-rows // 128) * -(-cols // (width // 2 if fused else width))
        return tiles / align_up(tiles, sm_count)

    return max((192, 224, 256), key=lambda width: (fill(width), width))

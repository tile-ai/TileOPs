"""Hardware and math constants shared across kernel families."""

# Widest vectorized global access the kernels plan for: 128 bits.
VECTOR_ACCESS_BYTES: int = 16

# Alignment of a shared buffer a 128-byte-swizzled TMA copy targets. TileLang aligns every
# shared buffer to it, so a buffer's footprint is its size rounded up to this.
SHARED_BUFFER_ALIGN_BYTES: int = 1024

# Lanes in a CUDA warp. Identical on every supported architecture (SM80-SM90) and baked into
# TIR at build time (loop bounds, shuffle widths), so it is a constant, not a device query.
WARP_LANES: int = 32

# Butterfly shuffle steps that reduce one warp: log2(WARP_LANES).
WARP_SHUFFLE_STAGES: int = WARP_LANES.bit_length() - 1

# Threads in an SM90 warpgroup, the four warps a WGMMA instruction issues across.
WARPGROUP_THREADS: int = 128

# 32-bit registers in one SM90 register file, the pool `setmaxnreg` redistributes among a
# block's warpgroups.
SM90_REGISTERS: int = 64 * 1024

# Step a `setmaxnreg` register count moves in.
SETMAXNREG_GRANULARITY: int = 8

# Named barriers one block has for `bar.sync` and `bar.arrive`: ids 0 to 15.
NAMED_BARRIERS: int = 16

# Rows one WGMMA instruction computes: its M extent.
WGMMA_ROWS: int = 64

# Rows one warp-level MMA instruction computes: the M extent TileLang lowers to below
# WGMMA_ROWS, and so the narrowest a matrix operand may be.
WARP_MMA_ROWS: int = 16

# Shared memory one block may take without opting in to the dynamic allocation.
STATIC_SHARED_BYTES: int = 48 * 1024

# Shared memory one block may be given after opting in, by architecture.
BLOCK_SHARED_BYTES_OPT_IN: dict[int, int] = {
    80: 163 * 1024,
    86: 99 * 1024,
    89: 99 * 1024,
    90: 227 * 1024,
}

# Threads one block may hold.
MAX_BLOCK_THREADS: int = 1024

# Blocks one thread-block cluster may hold without opting in to a non-portable size.
MAX_PORTABLE_CLUSTER_BLOCKS: int = 8

# Blocks one thread-block cluster may hold after opting in to a non-portable size, by
# architecture; TileLang opts in for a cluster above the portable size.
MAX_CLUSTER_BLOCKS: dict[int, int] = {
    90: 16,
    100: 16,
}

# Blocks a grid may hold along y or along z.
MAX_GRID_YZ_BLOCKS: int = 65535

# Blocks one SM may hold resident at once, by architecture.
SM_RESIDENT_BLOCKS: dict[int, int] = {
    80: 32,
    86: 16,
    89: 24,
    90: 32,
    100: 32,
}

# log2(e), to fold exp(x) into the single-instruction exp2(x * LOG2E).
LOG2E: float = 1.4426950408889634

# Widest exponent gap a pair of bfloat16 factors can carry between them. A product written
# as exp(a) * exp(-a) holds only while both factors are representable, and bfloat16 runs to
# 2**127; the margin leaves room for the operands the factors scale.
BF16_SPLIT_EXP2_SPAN: float = 120.0

# Largest finite float8_e4m3fn value; quantizers clamp to +-FP8_E4M3_MAX.
FP8_E4M3_MAX: float = 448.0

# Factor a softmax probability takes before it is packed as float8_e4m3fn; the scale of the
# values undoes it. Unscaled, a probability below 2**-10 rounds to zero while the float32
# normalizer still counts it; scaled, the largest one stays below FP8_E4M3_MAX. A power of two,
# so multiplying by it and by its reciprocal is exact.
FP8_PROBABILITY_SCALE: float = 256.0

# Elements one scale covers in the block-scaled quantization formats the manifest fixes:
# a run along K for the INT8 and FP8 activation forms, both axes of a tile for the FP8
# weight form.
QUANT_SCALE_BLOCK: int = 128


# Fields of the CUDA tensor-map descriptor, as ``cuTensorMapEncodeTiled`` encodes them:
# the element type, the interleave, swizzle and L2-promotion modes, and the fill an
# out-of-bounds read returns.
TMA_DTYPE_UINT8: int = 0
TMA_DTYPE_FLOAT16: int = 6
TMA_DTYPE_BFLOAT16: int = 9
TMA_INTERLEAVE_NONE: int = 0
TMA_SWIZZLE_NONE: int = 0
TMA_SWIZZLE_64B: int = 2
TMA_SWIZZLE_128B: int = 3
TMA_L2_PROMOTION_128B: int = 2
TMA_L2_PROMOTION_256B: int = 3
TMA_OOB_FILL_NONE: int = 0

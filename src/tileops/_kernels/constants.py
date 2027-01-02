"""Hardware and math constants the core and its kernel packages share."""

# Widest vectorized global access the kernels plan for: 128 bits.
VECTOR_ACCESS_BYTES: int = 16

# Blocks one thread-block cluster may hold after opting in to a non-portable size, by
# architecture; TileLang opts in for a cluster above the portable size.
MAX_CLUSTER_BLOCKS: dict[int, int] = {
    90: 16,
    100: 16,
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

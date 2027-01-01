"""The TileLang pass options the GLA chunk programs share."""

import tilelang

__all__ = ["PASS_CONFIGS"]

# What every GLA chunk program compiles with: fast math, and no TMA or warp-specialized
# lowering of its copies.
PASS_CONFIGS = {
    tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: True,
    tilelang.PassConfigKey.TL_DISABLE_TMA_LOWER: True,
    tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True,
}

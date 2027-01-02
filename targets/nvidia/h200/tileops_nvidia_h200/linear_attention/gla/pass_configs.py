"""The TileLang pass options the GLA chunk programs share."""

import tilelang

__all__ = ["PASS_CONFIGS"]

# Every GLA chunk program lowers its copies without TMA or warp specialization.
PASS_CONFIGS = {
    tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: True,
    tilelang.PassConfigKey.TL_DISABLE_TMA_LOWER: True,
    tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True,
}

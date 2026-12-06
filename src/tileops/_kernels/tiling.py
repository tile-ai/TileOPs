"""Padding and tile-shape arithmetic shared by TileLang kernels."""

import tilelang.language as T

__all__ = [
    "ALIGNMENT",
    "align_up",
    "ceil_div",
    "grouped_tile_id",
    "int32_index_refusal",
    "one_wave_divisor",
]

# Element count a row is padded to before ``T.copy`` moves it through shared
# memory: 256 elements, i.e. 512 bytes for fp16/bf16 and 1024 for fp32.
ALIGNMENT = 256


def align_up(n: int, alignment: int) -> int:
    """Round *n* up to the nearest multiple of *alignment*, which must be positive."""
    if alignment <= 0:
        raise ValueError(f"alignment must be positive, got {alignment}")
    return ((n + alignment - 1) // alignment) * alignment


def ceil_div(a: int, b: int) -> int:
    """*a* / *b* rounded up, for a positive *b*."""
    if b <= 0:
        raise ValueError(f"ceil_div needs a positive divisor, got {b}")
    return -(-a // b)


def one_wave_divisor(count: int, blocks: int, num_sms: int) -> int:
    """The largest divisor of *count* whose units of *blocks* CTAs each fill at most one wave
    of *num_sms* CTAs; 1 when even one unit fills more."""
    fit = max(1, num_sms // max(1, blocks))
    return max(d for d in range(1, min(fit, count) + 1) if count % d == 0)


@T.macro
def grouped_tile_id(
    flat_id, mt, nt, *, group_size_m: int, num_pid_m: int, num_pid_n: int, row0: int = 0
):
    """Write the grouped-rasterization (m, n) tile coordinates of a flat tile id over a
    ``num_pid_m x num_pid_n`` grid whose first row tile is *row0*."""
    gin = T.int32(group_size_m * num_pid_n)
    gid = flat_id // gin
    first_m = gid * T.int32(group_size_m)
    gsize = T.min(T.int32(group_size_m), T.int32(num_pid_m) - first_m)
    mt[0] = row0 + first_m + (flat_id % gin) % gsize
    nt[0] = (flat_id % gin) // gsize


def int32_index_refusal(product: str, elements: int, slack: int = 0) -> str | None:
    """Why a program indexing *elements* elements with int32 offsets cannot run, or ``None``.

    *slack* is how far past the last element the offsets reach; *product* names the element
    count in the reason, such as ``"M * K"``.
    """
    if elements > 2**31 - 1 - slack:
        return f"indexes elements with int32, and {product} = {elements}"
    return None

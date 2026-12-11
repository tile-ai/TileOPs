"""16-byte and single-element global reads. The cache-hinted ones wrap ``csrc/streaming_load.h``,
which a caller's program pre-includes; ``load16`` and ``cp_async16`` are TileLang alone.

Each ``*16`` wrapper moves the 16-byte vector of *src* at *at* to *dst* at *slot*. The
single-element reads are plain functions returning an expression, so a caller's macro binds
no local for them and its CUDA is the same as a call written in place.
"""

import tilelang.language as T
from tvm import DataType

__all__ = [
    "cp_async16",
    "load16",
    "load16_evict_first",
    "load16_evict_last",
    "load16_evict_last_if",
    "load16_nc_evict_first",
    "load_evict_first",
    "load_evict_last",
]


def _lane(at, i):
    """Index *at*, a scalar or a tuple, moved *i* elements along its last axis."""
    return (*at[:-1], at[-1] + i) if isinstance(at, tuple) else at + i


@T.macro
def load16(dst, slot, src, at):
    """Read into *dst* with the default cache policy; *dst* may hold another element type,
    *slot* counting its own elements."""
    if dst.dtype != src.dtype:
        # The bytes land unconverted: *dst* is read as *src*'s element type.
        dst_bits, src_bits = DataType(dst.dtype).bits, DataType(src.dtype).bits
        assert dst.shape[-1] * dst_bits % src_bits == 0, "dst rows hold whole src elements"
        last = slot[-1] if isinstance(slot, tuple) else slot
        last = last * dst_bits // src_bits
        slot = (*slot[:-1], last) if isinstance(slot, tuple) else last
        dst = T.view(dst, (*dst.shape[:-1], dst.shape[-1] * dst_bits // src_bits), src.dtype)
    for i in T.vectorized(128 // DataType(src.dtype).bits):
        dst[_lane(slot, i)] = src[_lane(at, i)]


@T.macro
def load16_evict_first(dst, slot, src, at):
    """Read into local *dst*, evict-first in L1 and L2: for data nothing reads again."""
    T.call_extern(
        "handle", "tileops::load16_evict_first", T.address_of(dst[slot]), T.address_of(src[at])
    )


@T.macro
def load16_nc_evict_first(dst, slot, src, at):
    """Read immutable data into local *dst* through the non-coherent path, evict-first in L2."""
    T.call_extern(
        "handle", "tileops::load16_nc_evict_first", T.address_of(dst[slot]), T.address_of(src[at])
    )


@T.macro
def load16_evict_last(dst, slot, src, at):
    """Read into local *dst*, evict-last in L2."""
    T.call_extern(
        "handle", "tileops::load16_evict_last", T.address_of(dst[slot]), T.address_of(src[at])
    )


@T.macro
def load16_evict_last_if(dst, slot, src, at, pred):
    """Read into local *dst*, evict-last in L2, where *pred* holds, else zeros; the predicate
    guards the PTX load instruction."""
    T.call_extern(
        "handle",
        "tileops::load16_evict_last_if",
        T.address_of(dst[slot]),
        T.address_of(src[at]),
        pred,
    )


@T.macro
def cp_async16(dst, slot, src, at):
    """Start a ``cp.async`` into shared *dst*; the caller commits and waits for the group."""
    lanes = 128 // DataType(src.dtype).bits
    T.ptx_cp_async(T.access_ptr(dst[slot], "w", lanes), T.access_ptr(src[at], "r", lanes), lanes)


def load_evict_first(src, at):
    """The element of *src* at index tuple *at*, read evict-first in L2."""
    return T.call_extern(src.dtype, "tileops::load_evict_first", T.address_of(src[at]))


def load_evict_last(src, at):
    """The element of *src* at index tuple *at*, read evict-last in L2."""
    return T.call_extern(src.dtype, "tileops::load_evict_last", T.address_of(src[at]))

"""WGMMA K steps of 64-row tiles issued at the tile's own width, one instruction per K atom.

``T.wgmma_gemm`` issues a width that is 8 mod 16 as n8 WGMMAs that each re-read A; these
steps issue one N-wide WGMMA per K atom instead. Their accumulators hold what
``T.wgmma_gemm`` writes (see ``common.wgmma_acc_layout``)."""

import tilelang.language as T
from tilelang import tvm

__all__ = [
    "add_bias_64xn",
    "load_a_64x64",
    "registers",
    "store_trans_64",
    "wgmma_8bit_64xn",
    "wgmma_64xn_k64",
    "wgmma_64xn_k64_rs",
    "wgmma_128xn_k64",
]


@T.macro
def wgmma_64xn_k64(acc, a, b, n: int, dtype: str, accumulate):
    """One 64-wide K step of a 64 x ``n`` tile of a 16-bit NT GEMM into ``acc``.

    ``a`` and ``b`` address one stage's 64 x 64 A tile and ``n`` x 64 B tile, 64-element rows
    in the 128-byte swizzle. ``accumulate`` == 0 starts the tile's sum."""
    with T.sblock("wgmma_64xn_k64"):
        T.reads()
        T.writes()
        T.sblock_attr({"lexical_alloc_scope": 1})
        desc_a = T.alloc_wgmma_desc()
        desc_b = T.alloc_wgmma_desc()
        T.initialize_wgmma_descriptor(desc_a, a, 1, 1, 64)
        T.initialize_wgmma_descriptor(desc_b, b, 1, 1, 64)
        T.warpgroup_fence_operand(acc, num_regs=n // 2)
        T.warpgroup_arrive()
        for ki in T.unroll(4):
            T.ptx_wgmma_ss(
                "float32",
                f"m64n{n}k16",
                True,
                True,
                dtype,
                dtype,
                "float32",
                desc_a.data,
                ki * 2,
                desc_b.data,
                ki * 2,
                acc.data,
                0,
                T.Select(ki > 0, 1, accumulate),
                1,
                1,
            )
        T.warpgroup_commit_batch()
        T.warpgroup_fence_operand(acc, num_regs=n // 2)


@T.macro
def load_a_64x64(a_smem, a):
    """One warpgroup's 64 x 64 16-bit A tile at ``a_smem`` (64-element rows in the 128-byte
    swizzle) into the uint32 registers ``a`` a WGMMA reads A from: four per 16 of K, one
    ldmatrix.x4 each. Register ``4 * ki + j`` holds two adjacent K values of row ``lane / 4``
    of the warp's 16 (plus 8 for odd ``j``), from K ``16 * ki + 2 * (lane % 4)`` (plus 8 for
    ``j >= 2``)."""
    tx = T.get_thread_binding()
    lane = tx % 32
    row = tx // 32 % 4 * 16 + lane % 16
    for ki in T.unroll(4):
        chunk = 2 * ki + lane // 16
        T.call_extern(  # lint: extern-target allow: T.ptx_ldmatrix rewrites swizzled offsets
            "handle",
            "tl::ptx_ldmatrix_x4",
            T.handle_add_byte_offset(a_smem, row * 128 + (chunk ^ row % 8) * 16),
            T.address_of(a[4 * ki]),
        )


@T.macro
def wgmma_64xn_k64_rs(acc, a, b, n: int, dtype: str):
    """One 64-wide K step of a 64 x ``n`` tile into a fresh ``acc``, A from the registers
    :func:`load_a_64x64` fills and B the ``n`` x 64 K-major stage at ``b``."""
    with T.sblock("wgmma_64xn_k64_rs"):
        T.reads()
        T.writes()
        T.sblock_attr({"lexical_alloc_scope": 1})
        desc_b = T.alloc_wgmma_desc()
        T.initialize_wgmma_descriptor(desc_b, b, 1, 1, 64)
        T.warpgroup_fence_operand(acc, num_regs=n // 2)
        T.warpgroup_arrive()
        for ki in T.unroll(4):
            T.ptx_wgmma_rs(
                "float32",
                f"m64n{n}k16",
                True,
                dtype,
                dtype,
                "float32",
                a.data,
                4 * ki,
                desc_b.data,
                ki * 2,
                acc.data,
                0,
                T.Select(ki > 0, 1, 0),
                1,
                1,
            )
        T.warpgroup_commit_batch()
        T.warpgroup_fence_operand(acc, num_regs=n // 2)


@T.macro
def wgmma_8bit_64xn(acc, a, b, n: int, atoms: int, dtype: str, accumulate):
    """One K step of a 64 x ``n`` tile of an 8-bit NT GEMM, 128 * ``atoms`` of K, into ``acc``:
    fp32 for FP8 e4m3 operands, int32 for INT8.

    ``a`` and ``b`` address the step's stages; each 128-byte K slice is its own 128-byte
    swizzled atom, A's 64 x 128 bytes and B's ``n`` x 128, one after another."""
    accum = "int32" if dtype == "int8" else "float32"
    with T.sblock("wgmma_8bit_64xn"):
        T.reads()
        T.writes()
        T.sblock_attr({"lexical_alloc_scope": 1})
        desc_a = T.alloc_wgmma_desc()
        desc_b = T.alloc_wgmma_desc()
        T.initialize_wgmma_descriptor(desc_a, a, 1, 1, 64)
        T.initialize_wgmma_descriptor(desc_b, b, 1, 1, 64)
        T.warpgroup_fence_operand(acc, num_regs=n // 2)
        T.warpgroup_arrive()
        for ki in T.unroll(4 * atoms):
            T.ptx_wgmma_ss(
                accum,
                f"m64n{n}k32",
                True,
                True,
                dtype,
                dtype,
                accum,
                desc_a.data,
                ki // 4 * 64 * 8 + ki % 4 * 2,
                desc_b.data,
                ki // 4 * n * 8 + ki % 4 * 2,
                acc.data,
                0,
                T.Select(ki > 0, 1, accumulate),
                1,
                1,
            )
        T.warpgroup_commit_batch()
        T.warpgroup_fence_operand(acc, num_regs=n // 2)


@T.macro
def wgmma_128xn_k64(
    lo, hi, a, b, n: int, dtype: str, a_mn: bool, b_mn: bool, b_width: int, accumulate
):
    """One 64-wide K step of a 128 x ``n`` tile, one ``n``-wide WGMMA per 16 of K for each
    64-row half (``lo``, ``hi``). ``a_mn`` / ``b_mn`` say whether that operand's stage is
    MN-major (K outer) rather than K-major.

    K-major stages are 64-element rows in the 128-byte swizzle. An MN-major A stage is 64 x 128
    of two 64-column atoms in the 128-byte swizzle; an MN-major B stage is 64 x ``b_width`` of
    64-column atoms in the 128-byte swizzle, or of 32-column atoms in the 64-byte swizzle when
    ``b_width`` is not a multiple of 64; the WGMMA reads its first ``n`` columns."""
    b_swizzle64 = b_mn and b_width % 64 != 0
    # Descriptor steps per 16 of K, in 16-byte units.
    a_step = 128 if a_mn else 2
    b_step = (64 if b_swizzle64 else 128) if b_mn else 2
    with T.sblock("wgmma_128xn_k64"):
        T.reads()
        T.writes()
        T.sblock_attr({"lexical_alloc_scope": 1})
        desc_a = T.alloc_wgmma_desc()
        desc_b = T.alloc_wgmma_desc()
        T.initialize_wgmma_descriptor(desc_a, a, 1, 0 if a_mn else 1, 64)
        T.initialize_wgmma_descriptor(
            desc_b,
            b,
            2 if b_swizzle64 else 1,
            (256 if b_swizzle64 else 512) if b_mn else 1,
            32 if b_swizzle64 else 64,
        )
        T.warpgroup_fence_operand(lo, num_regs=n // 2)
        T.warpgroup_fence_operand(hi, num_regs=n // 2)
        T.warpgroup_arrive()
        for ki in T.unroll(4):
            for half, acc in enumerate((lo, hi)):
                T.ptx_wgmma_ss(
                    "float32",
                    f"m64n{n}k16",
                    not a_mn,
                    not b_mn,
                    dtype,
                    dtype,
                    "float32",
                    desc_a.data,
                    # The upper half's A rows start 8192 bytes into the stage.
                    half * 512 + ki * a_step,
                    desc_b.data,
                    ki * b_step,
                    acc.data,
                    0,
                    T.Select(ki > 0, 1, accumulate),
                    1,
                    1,
                )
        T.warpgroup_commit_batch()
        T.warpgroup_fence_operand(lo, num_regs=n // 2)
        T.warpgroup_fence_operand(hi, num_regs=n // 2)


def registers(buf, count: int, dtype: str = "float32"):
    """The ``count`` per-thread registers of fragment ``buf``, by index: a 64 x ``n`` WGMMA
    accumulator holds ``n`` / 2."""
    return T.make_tensor_from_addr(buf.access_ptr("rw"), (count,), dtype, storage_scope="local")


@T.macro
def store_trans_64(acc, tile, n: int, cols: int, t0: int, dtype: str):
    """Columns ``[8 * t0, 8 * t0 + cols)`` of one warpgroup's 64 x ``n`` fp32 WGMMA accumulator,
    cast to ``dtype`` and stored transposed into the ``cols`` x 64 shared tile at ``tile``, whose
    16-byte chunk ``c`` of row ``r`` sits at chunk ``c ^ (r % 8)``: one stmatrix.trans per two
    8-column groups and warp."""
    pack = tvm.ir.Op.get("tl.pack_b16")
    regs = registers(acc, n // 2)
    packed = T.alloc_local((8,), dtype)
    tx = T.get_thread_binding()
    lane = tx % 32
    for g in T.unroll(cols // 16):
        row = 16 * g + lane // 16 * 8 + lane % 8
        chunk = (tx // 32 % 4 * 2 + lane // 8 % 2) ^ (row % 8)
        for i in T.unroll(4):
            for v in T.vectorized(2):
                packed[2 * i + v] = T.cast(regs[4 * (t0 + 2 * g) + 2 * i + v], dtype)
        T.call_extern(  # lint: extern-target allow: tl.ptx_stmatrix adds a barrier per store
            "handle",
            "tl::ptx_stmatrix_m8n8_x4_trans",
            T.handle_add_byte_offset(tile, row * 128 + chunk * 16),
            T.call_intrin("uint32", pack, packed[0], packed[1]),
            T.call_intrin("uint32", pack, packed[2], packed[3]),
            T.call_intrin("uint32", pack, packed[4], packed[5]),
            T.call_intrin("uint32", pack, packed[6], packed[7]),
        )


@T.macro
def add_bias_64xn(acc, bias, n: int, start, limit, by_row: bool):
    """Add ``bias[start + c]`` to column ``c`` of one warpgroup's 64 x ``n`` fp32 WGMMA
    accumulator, or ``bias[start + r]`` to row ``r`` for a tile that holds the output
    transposed; an index past ``limit - 1`` reads ``bias[limit - 1]``."""
    regs = registers(acc, n // 2)
    tx = T.get_thread_binding()
    T.assume(start >= 0)
    if by_row:
        row = start + 16 * (tx // 32 % 4) + tx % 32 // 4
        upper = T.cast(bias[T.min(row, limit - 1)], "float32")
        lower = T.cast(bias[T.min(row + 8, limit - 1)], "float32")
        for g in T.unroll(n // 8):
            regs[4 * g] += upper
            regs[4 * g + 1] += upper
            regs[4 * g + 2] += lower
            regs[4 * g + 3] += lower
    else:
        col = start + 2 * (tx % 4)
        for g in T.unroll(n // 8):
            even = T.cast(bias[T.min(col + 8 * g, limit - 1)], "float32")
            odd = T.cast(bias[T.min(col + 8 * g + 1, limit - 1)], "float32")
            regs[4 * g] += even
            regs[4 * g + 1] += odd
            regs[4 * g + 2] += even
            regs[4 * g + 3] += odd

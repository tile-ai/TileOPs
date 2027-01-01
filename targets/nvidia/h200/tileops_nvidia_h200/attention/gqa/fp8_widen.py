"""Widening of the paged FP8 kernels' e4m3 key and value tiles into 16-bit operands."""

import tilelang.language as T

__all__ = ["widen_fp8_tile"]


@T.macro
def widen_fp8_tile(
    src, src_stage, dst, dst_stage, thread, valid_rows, threads: int, prefetch: bool
):
    """Widen one shared-memory e4m3 tile into a shared-memory float16 or bfloat16 tile.

    Stage *src_stage* of *src* widens into stage *dst_stage* of *dst*, both in the layouts
    ``make_swizzled_layout`` gives them.

    A tile is ``rows x dim`` with dim 64 or 128. Row j, 16-byte chunk q of an e4m3 row sits at
    byte ``j * dim + (q ^ x) * 16``, with x = j % 8 at dim 128 and j % 8 // 2 at dim 64. The
    16-bit tile is 64-column halves of ``rows x 64``; row j, 8-element chunk q of a half sits at
    element ``j * 64 + (q ^ (j % 8)) * 8``. Thread *thread* of *threads* widens chunk
    thread % (dim / 16) of rows thread // (dim / 16), plus multiples of threads // (dim / 16);
    a row at or past *valid_rows* is written as zero, and ``None`` keeps every row. *prefetch*
    loads all of a thread's rows before widening the first.
    """
    rows = int(src.shape[1])
    dim = int(src.shape[2])
    chunks_per_row = dim // 16
    # A multiple of 4, so row first_row + k * row_step has swizzle
    # (first_row % 8) ^ (k * row_step % 8).
    row_step = threads // chunks_per_row
    rows_per_thread = (rows + row_step - 1) // row_step
    wide_dtype = dst.dtype
    chunk = thread % chunks_per_row
    first_row = thread // chunks_per_row
    raw = T.alloc_local([rows_per_thread * 16 if prefetch else 16], src.dtype)
    if prefetch:
        narrow = T.make_tensor_from_addr(
            T.access_ptr(src[src_stage, 0, 0], "r"),
            (rows * dim,),
            src.dtype,
            storage_scope="shared.dyn",
        )
        widened = T.make_tensor_from_addr(
            T.access_ptr(dst[dst_stage, 0, 0], "w"),
            (rows * dim,),
            wide_dtype,
            storage_scope="shared.dyn",
        )
        for k in T.unroll(rows_per_thread):
            swizzle = (first_row % 8) ^ (k * row_step % 8)
            # A row past the tile loads the row a tile height before it, which it never stores.
            load_row = (
                first_row + k * row_step
                if (k + 1) * row_step <= rows
                else (first_row + k * row_step) % rows
            )
            for v in T.vectorized(16):
                raw[k * 16 + v] = narrow[
                    load_row * dim + (chunk ^ (swizzle if dim == 128 else swizzle // 2)) * 16 + v
                ]
        for k in T.unroll(rows_per_thread):
            row = first_row + k * row_step
            swizzle = (first_row % 8) ^ (k * row_step % 8)
            if (k + 1) * row_step <= rows or row < rows:
                if valid_rows is not None and row >= valid_rows:
                    for v in T.vectorized(16):
                        raw[k * 16 + v] = T.cast(0, src.dtype)
                # Columns 16 * chunk onward: 8-element chunks 2 * (chunk % 4) and the next of
                # half chunk // 4.
                for e in T.unroll(2):
                    for v in T.vectorized(8):
                        value = raw[k * 16 + e * 8 + v]
                        widened[
                            chunk // 4 * rows * 64
                            + row * 64
                            + ((2 * (chunk % 4) + e) ^ swizzle) * 8
                            + v
                        ] = (
                            T.cast(value, wide_dtype)
                            if wide_dtype == "float16"
                            else T.cast(T.cast(value, "float32"), wide_dtype)
                        )
    else:
        narrow_tile = T.make_tensor_from_addr(
            T.access_ptr(src[src_stage, 0, 0], "r"),
            (rows * dim,),
            src.dtype,
            storage_scope="shared.dyn",
        )
        widened_bytes = T.make_tensor_from_addr(
            T.access_ptr(dst[dst_stage, 0, 0], "w"),
            (rows * dim * 2,),
            "uint8",
            storage_scope="shared.dyn",
        )
        narrow = T.make_tensor_from_addr(
            T.access_ptr(narrow_tile[first_row * dim], "r"),
            (rows * dim,),
            src.dtype,
            storage_scope="shared.dyn",
        )
        widened = T.make_tensor_from_addr(
            T.access_ptr(widened_bytes[(chunk // 4 * rows * 64 + first_row * 64) * 2], "w"),
            (rows * dim,),
            wide_dtype,
            storage_scope="shared.dyn",
        )
        if valid_rows is None:
            variants = ((False, True),)
        else:
            variants = ((False, valid_rows >= rows), (True, valid_rows < rows))
        for zeroes_rows, guard in variants:
            if guard:
                for k in T.unroll(rows_per_thread):
                    row = first_row + k * row_step
                    swizzle = (first_row % 8) ^ (k * row_step % 8)
                    if (k + 1) * row_step <= rows or row < rows:
                        for v in T.vectorized(16):
                            raw[v] = narrow[
                                k * row_step * dim
                                + (chunk ^ (swizzle if dim == 128 else swizzle // 2)) * 16
                                + v
                            ]
                        for e in T.unroll(2):
                            for v in T.vectorized(8):
                                value = raw[e * 8 + v]
                                converted = (
                                    T.cast(value, wide_dtype)
                                    if wide_dtype == "float16"
                                    else T.cast(T.cast(value, "float32"), wide_dtype)
                                )
                                if zeroes_rows:
                                    converted = T.if_then_else(
                                        row < valid_rows, converted, T.cast(0, wide_dtype)
                                    )
                                widened[
                                    k * row_step * 64 + ((2 * (chunk % 4) + e) ^ swizzle) * 8 + v
                                ] = converted

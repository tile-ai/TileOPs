"""Stable blockwise inversion of the unit-lower triangular system each chunk solves."""

import tilelang.language as T

__all__ = ["inverse_program", "substitute_diagonal"]


@T.macro
def substitute_diagonal(lane, block_size, chunk_size, x, coefficient, inverse, column, dtype):
    """Column ``lane % block_size`` of the inverse of diagonal block ``lane // block_size``,
    by forward substitution in float32 registers *x*, stored to ``inverse[:, column]``.

    ``coefficient(base, row, prior)`` is the block's strictly lower entry at *row*, *prior*,
    already negated, for the block whose first row is *base*.
    """
    if lane < chunk_size:
        base = lane // block_size * block_size
        for row in T.unroll(block_size):
            value = T.alloc_var("float32")
            value = T.if_then_else(row == lane % block_size, T.float32(1.0), T.float32(0.0))
            for prior in T.unroll(row):
                value += coefficient(base, row, prior) * x[prior]
            x[row] = value
            inverse[base + row, column] = T.cast(value, dtype)
    T.sync_threads()


def inverse_program(*, chunk_size, block_size, threads, dtype, output_offset=0, seeded=False):
    """Reuse the caller's coefficient, inverse and FP32 GEMM scratch buffers.

    Each doubling level forms ``inverse (I + coeff)``. By default it adds the identity to the
    coefficient tile and masks it off again, both in place; *seeded* instead starts the
    product's accumulator from the inverse, so neither rewrite of the coefficient tile and
    none of their barriers run.
    """
    assert threads >= chunk_size, "inverse requires at least one thread per column"
    assert chunk_size % block_size == 0, "inverse requires complete diagonal blocks"

    @T.macro
    def diagonal(coeff, inverse):
        x = T.alloc_local([block_size], "float32")
        lane = T.get_thread_binding()
        substitute_diagonal(
            lane,
            block_size,
            chunk_size,
            x,
            lambda base, row, prior: T.cast(coeff[base + row, base + prior], "float32"),
            inverse,
            lane + output_offset,
            dtype,
        )

    levels = (chunk_size // block_size - 1).bit_length()

    def matrix(buffer, offset):
        return buffer[:, offset : offset + chunk_size]

    @T.macro
    def invert(coeff, inverse, scratch):
        for i, j in T.Parallel(chunk_size, chunk_size):
            inverse[i, j + output_offset] = T.cast(0, dtype)
        T.sync_threads()
        diagonal(coeff, inverse)
        for i, j in T.Parallel(chunk_size, chunk_size):
            coeff[i, j] = T.if_then_else(
                i // block_size > j // block_size, coeff[i, j], T.cast(0, dtype)
            )
        T.sync_threads()
        T.clear(scratch)
        T.gemm(matrix(coeff, 0), matrix(inverse, output_offset), scratch)
        T.sync_threads()
        for i, j in T.Parallel(chunk_size, chunk_size):
            coeff[i, j] = T.cast(scratch[i, j], dtype)
        T.sync_threads()
        for level in T.serial(levels):
            if seeded:
                # coeff stays strictly block-lower, so seeding with the inverse adds its I.
                T.copy(matrix(inverse, output_offset), scratch)
            else:
                for i, j in T.Parallel(chunk_size, chunk_size):
                    coeff[i, j] = coeff[i, j] + T.cast(T.if_then_else(i == j, 1.0, 0.0), dtype)
                T.sync_threads()
                T.clear(scratch)
            T.gemm(matrix(inverse, output_offset), matrix(coeff, 0), scratch)
            T.sync_threads()
            for i, j in T.Parallel(chunk_size, chunk_size):
                inverse[i, j + output_offset] = T.cast(scratch[i, j], dtype)
                if not seeded:
                    coeff[i, j] = T.if_then_else(
                        i // block_size > j // block_size, coeff[i, j], T.cast(0, dtype)
                    )
            T.sync_threads()
            if level < levels - 1:
                T.clear(scratch)
                T.gemm(matrix(coeff, 0), matrix(coeff, 0), scratch)
                T.sync_threads()
                for i, j in T.Parallel(chunk_size, chunk_size):
                    coeff[i, j] = T.cast(scratch[i, j], dtype)
                T.sync_threads()

    return invert

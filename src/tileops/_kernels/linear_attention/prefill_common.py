"""Program helpers the GDN, DeltaNet, KDA and GLA kernels share."""

import math

import tilelang.language as T
import torch

from tileops._kernels.constants import VECTOR_ACCESS_BYTES

# What the comparator's L2 normalization adds under the square root before taking the
# reciprocal, from `fla.modules.l2norm.l2norm_fwd`. Every GDN, DeltaNet and KDA program that
# normalizes rows must add the same thing.
L2NORM_EPS: float = 1e-6

# The edge of the blocks the chunk inverse works in; the solve that stages them and the
# macro that inverts them must agree on it.
INVERSE_BLOCK: int = 16

# Grids of fewer chunk heads, the bound on a call's chunks times its value heads, take the
# split preparation's 32-lane diagonal Gram form for normalized rows; the one-launch
# preparation, which rounds as the other form does, keeps off them.
SMALL_GRID_CHUNK_HEADS: int = 48


@T.macro
def locate_chunk(tiling, chunk, offsets, cum):
    """Locate packed chunk *chunk* from the chunk counts *tiling* summed into *cum*.

    Returns its first token, its sequence's end, and ``(1,)`` buffers holding the sequence and
    the chunk's first row within it.
    """
    lo = T.alloc_local([1], "int32")
    hi = T.alloc_local([1], "int32")
    seq = T.alloc_local([1], "int32")
    first = T.alloc_local([1], "int32")
    tiling.decode(chunk, cum, lo, hi, seq, first)
    start = T.cast(offsets[seq[0]], "int32") + first[0]
    return start, T.cast(offsets[seq[0] + 1], "int32"), seq, first


def locate_live_chunk(tiling, chunk_size, chunk, offsets, cum, live):
    """Chunk *chunk*'s first packed token and its rows, 0 past the *live* chunks.

    *live* is the live chunk count ``cum[seqs]``. A CTA past the last live chunk decodes
    that chunk, so its reads stay in bounds. A plain function, not a macro: a macro binds
    an expression argument to a local variable, while this puts a passed ``cum[seqs]`` at
    both uses, as the split programs read it.
    """
    located = locate_chunk(tiling, T.min(chunk, live - 1), offsets, cum)
    bos = located[0]
    rows = T.if_then_else(chunk < live, T.min(chunk_size, located[1] - bos), 0)
    return bos, rows


def key_head(head, group):
    """The q/k head a value head reads: q and k may hold one head per *group* value heads."""
    return head if group == 1 else head // group


def token_tensor(shape: tuple, token_stride: int | None, dtype):
    """A program parameter of *shape* ``(batch, tokens, *row)`` in *dtype*: packed when
    *token_stride* is ``None``, else each token's row packed and its tokens *token_stride*
    elements apart, as the columns of a wider projection lie."""
    if token_stride is None:
        return T.Tensor(shape, dtype)
    row = tuple(math.prod(shape[i + 1 :]) for i in range(2, len(shape)))
    return T.StridedTensor(shape, (shape[1] * token_stride, token_stride, *row), dtype)


def token_rows(tensor: torch.Tensor) -> torch.Tensor:
    """*tensor*, ``(1, tokens, *row)``, where each token's row is packed and the tokens lie
    apart by a whole number of 16-byte vectors, at least a row, as the columns of a wider
    projection do: the copy engine and the vector loads read it there. A packed copy of it
    otherwise."""
    stride, row = tensor.stride(1), tensor[0, 0].numel()
    if (
        tensor.select(1, 0).is_contiguous()
        and stride >= row
        and stride * tensor.element_size() % VECTOR_ACCESS_BYTES == 0
    ):
        return tensor
    return tensor.contiguous()


def token_stride(tensor: torch.Tensor) -> int | None:
    """The elements between two tokens of *tensor*, ``(1, tokens, *row)``, or ``None`` where
    they lie back to back."""
    row = tensor[0, 0].numel()
    return None if tensor.stride(1) == row else tensor.stride(1)


def step_size(raw, beta_sigmoid: bool, allow_neg_eigval: bool):
    """The delta-rule step size, from what the op handed the kernel.

    The sigmoid runs in float32 and the result returns to *raw*'s dtype, which is what a
    caller transforming ``beta`` itself would hand every stage. Keeping the wider value
    would give the triangular solve and the recurrence two different step sizes, since the
    solve stores it at the activation dtype and the recurrence in float32.

    Args:
        raw: The value read from ``beta``, already indexed.
        beta_sigmoid: ``beta`` carries raw logits rather than the step size.
        allow_neg_eigval: The transform is ``2 * sigmoid`` rather than ``sigmoid``.

    Returns:
        An expression in *raw*'s dtype, which is *raw* itself where no sigmoid applies.
    """
    if not beta_sigmoid:
        return raw
    scaled = T.sigmoid(T.cast(raw, "float32")) * (2.0 if allow_neg_eigval else 1.0)
    return T.Cast(raw.dtype, scaled)


def softplus(x):
    """``log(1 + exp(x))`` of a float32 expression, *x* itself above 20 as torch takes it.

    Above 20 ``softplus(x)`` is ``x`` to within float32, which is also what keeps ``exp(x)``
    from overflowing.
    """
    return T.if_then_else(x > 20.0, x, T.log1p(T.exp(x)))


def block_inverse_macro(accum_dtype: str, solve_dtype: str):
    """Four warps' inverse of a 64 x 64 unit lower-triangular matrix, in 16 x 16 blocks.

    The matrix is I + L with L strictly lower. ``lower`` holds L and ``inv`` receives the
    inverse, both as ``(4, 16, 64)`` buffers whose ``[r]`` is rows 16 r to 16 r + 15, so
    block (r, c) is ``[r, :, 16 c : 16 c + 16]``. The macro writes the inverse's blocks on
    and below the diagonal and leaves those above untouched. Each block is rounded to
    *solve_dtype* where the one-warp block solve rounds it, and its partial sums add their
    terms in that solve's order.

    Warp w inverts diagonal block w; the blocks below the diagonal follow in three steps,
    each closed by a barrier all four warps arrive at.

    Args:
        accum_dtype: The dtype each product accumulates in.
        solve_dtype: The dtype of ``lower``, ``inv`` and ``partial``.

    Returns:
        A ``T.macro`` taking ``(tx, base, lower, inv, partial, acc0, acc1, acc2, acc3,
        steps, parity)``, run by the 128 threads ``base`` to ``base + 127`` with ``tx`` the
        thread index: ``partial`` is a ``(7, 16, 16)`` scratch buffer, ``acc0`` to ``acc3``
        one 16 x 16 fragment for each warp, ``steps`` three barriers of 128 arrivals and
        ``parity`` their phase.
    """
    c = INVERSE_BLOCK

    def block(buf, r, col):
        return buf[r, :, col * c : (col + 1) * c]

    @T.macro
    def to_partial(a, b, acc, partial, slot):
        # partial[slot] = a b, rounded to the solve dtype.
        T.clear(acc)
        T.gemm(a, b, acc)
        for i, j in T.Parallel(c, c):
            partial[slot, i, j] = acc[i, j]
        T.sync_warp()

    @T.macro
    def add_partial(a, b, acc, partial, slot):
        # partial[slot] = partial[slot] + a b, the sum rounded to the solve dtype.
        T.clear(acc)
        T.gemm(a, b, acc)
        for i, j in T.Parallel(c, c):
            partial[slot, i, j] = partial[slot, i, j] + acc[i, j]
        T.sync_warp()

    @T.macro
    def to_inverse(a, b, acc, inv, r, col):
        # Block (r, col) of the inverse = -a b, rounded to the solve dtype.
        T.clear(acc)
        T.gemm(a, b, acc)
        for i, j in T.Parallel(c, c):
            inv[r, i, col * c + j] = -acc[i, j]
        T.sync_warp()

    @T.macro
    def invert(tx, base, lower, inv, partial, acc0, acc1, acc2, acc3, steps, parity):
        # Diagonal block w's inverse X solves X = I - L_ww X one row after another. Lane l
        # of warp w carries columns 2l and 2l + 1 in float32 registers; they share each
        # row of L_ww, and each column sums odd and even terms apart to shorten its chain.
        # The rows are stored once all are formed, so no row's loads wait behind the
        # previous row's stores.
        warp = (tx - base) // 32
        lane = (tx - base) % 32
        if lane < c // 2:
            x0 = T.alloc_local([c], accum_dtype)
            x1 = T.alloc_local([c], accum_dtype)
            # Row r of L_ww, read whole: a few wide loads instead of one per coefficient.
            arow = T.alloc_local([c], solve_dtype)
            col = lane * 2
            for r in T.unroll(c):
                for m in T.vectorized(c):
                    arow[m] = lower[warp, r, warp * c + m]
                e0 = T.alloc_var(accum_dtype)
                o0 = T.alloc_var(accum_dtype)
                e1 = T.alloc_var(accum_dtype)
                o1 = T.alloc_var(accum_dtype)
                e0 = T.if_then_else(r == col, T.float32(1.0), T.float32(0.0))
                e1 = T.if_then_else(r == col + 1, T.float32(1.0), T.float32(0.0))
                o0 = T.float32(0.0)
                o1 = T.float32(0.0)
                for m in T.unroll(r):
                    coef = -T.cast(arow[m], accum_dtype)
                    if m % 2 == 0:
                        e0 += coef * x0[m]
                        e1 += coef * x1[m]
                    else:
                        o0 += coef * x0[m]
                        o1 += coef * x1[m]
                x0[r] = e0 + o0
                x1[r] = e1 + o1
            for r in T.unroll(c):
                inv[warp, r, warp * c + col] = T.cast(x0[r], solve_dtype)
                inv[warp, r, warp * c + col + 1] = T.cast(x1[r], solve_dtype)
        T.barrier_arrive(steps[0])
        T.barrier_wait(steps[0], parity)

        # Step 1. Block (w, w - 1) = -X_w L_{w,w-1} X_{w-1} for w = 1, 2, 3; warp 0 forms
        # the first terms L20 X0, L30 X0 and L31 X1.
        if tx < base + 32:
            to_partial(block(lower, 2, 0), block(inv, 0, 0), acc0, partial, 4)
            to_partial(block(lower, 3, 0), block(inv, 0, 0), acc0, partial, 5)
            to_partial(block(lower, 3, 1), block(inv, 1, 1), acc0, partial, 6)
        elif tx < base + 64:
            to_partial(block(inv, 1, 1), block(lower, 1, 0), acc1, partial, 1)
            to_inverse(partial[1, :, :], block(inv, 0, 0), acc1, inv, 1, 0)
        elif tx < base + 96:
            to_partial(block(inv, 2, 2), block(lower, 2, 1), acc2, partial, 2)
            to_inverse(partial[2, :, :], block(inv, 1, 1), acc2, inv, 2, 1)
        else:
            to_partial(block(inv, 3, 3), block(lower, 3, 2), acc3, partial, 3)
            to_inverse(partial[3, :, :], block(inv, 2, 2), acc3, inv, 3, 2)
        T.barrier_arrive(steps[1])
        T.barrier_wait(steps[1], parity)

        # Step 2. T20 = -X2 (L20 X0 + L21 T10), T31 = -X3 (L31 X1 + L32 T21), and warp 0
        # adds L31 T10 to T30's sum.
        if tx < base + 32:
            add_partial(block(lower, 3, 1), block(inv, 1, 0), acc0, partial, 5)
        elif tx < base + 64:
            add_partial(block(lower, 2, 1), block(inv, 1, 0), acc1, partial, 4)
            to_inverse(block(inv, 2, 2), partial[4, :, :], acc1, inv, 2, 0)
        elif tx < base + 96:
            add_partial(block(lower, 3, 2), block(inv, 2, 1), acc2, partial, 6)
            to_inverse(block(inv, 3, 3), partial[6, :, :], acc2, inv, 3, 1)
        T.barrier_arrive(steps[2])
        T.barrier_wait(steps[2], parity)

        # Step 3. T30 = -X3 (L30 X0 + L31 T10 + L32 T20).
        if tx >= base + 96:
            add_partial(block(lower, 3, 2), block(inv, 2, 0), acc3, partial, 5)
            to_inverse(block(inv, 3, 3), partial[5, :, :], acc3, inv, 3, 0)

    return invert

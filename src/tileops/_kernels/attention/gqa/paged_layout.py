"""Storage views shared by the read-only paged GQA kernels."""

import tilelang.language as T
import torch

from tileops._kernels.constants import VECTOR_ACCESS_BYTES


def kv_pool_views(
    k: torch.Tensor, v: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, tuple[int, int, int]]:
    """Return row views and the program's page pitch (rows), row and head strides (elements).

    A physical page can start more than one logical page length after its predecessor.
    Include those intervening rows in the view, but never address them as cache tokens.
    Both views end at the last channel of the last page, even for a slice of a shared
    allocation. Zero row and head strides select the original dense tensor declaration.
    """
    pages, size, heads, dim = k.shape
    # An aligned stride can start at an unaligned channel offset. Even a dense
    # slice needs a fresh allocation in that case, which contiguous() may skip.
    if k.data_ptr() % VECTOR_ACCESS_BYTES:
        k = k.clone(memory_format=torch.contiguous_format)
    if v.data_ptr() % VECTOR_ACCESS_BYTES:
        v = v.clone(memory_format=torch.contiguous_format)
    if k.is_contiguous() and v.is_contiguous():
        return k.flatten(0, 1), v.flatten(0, 1), (size, 0, 0)

    pitch, row, head, channel = k.stride()
    if (
        k.stride() == v.stride()
        and channel == 1
        and head >= dim
        and row >= heads * head
        and pitch >= size * row
        and pitch % row == 0
        and head * k.element_size() % VECTOR_ACCESS_BYTES == 0
        and row * k.element_size() % VECTOR_ACCESS_BYTES == 0
        and pages > 0
    ):
        page_rows = pitch // row
        span = (pages - 1) * page_rows + size
        shape = (span, heads, dim)
        strides = (row, head, 1)
        layout = (page_rows, row, head) if head != dim or row != heads * dim else (page_rows, 0, 0)
        return k.as_strided(shape, strides), v.as_strided(shape, strides), layout

    # Other layouts cannot share a single aligned row map across the two operands.
    return k.contiguous().flatten(0, 1), v.contiguous().flatten(0, 1), (size, 0, 0)


def kv_pool_type(shape, dtype, row_stride: int, head_stride: int):
    """Declare the row view supplied by kv_pool_views."""
    if row_stride:
        return T.StridedTensor(shape, (row_stride, head_stride, 1), dtype)
    return T.Tensor(shape, dtype)

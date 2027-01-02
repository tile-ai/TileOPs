"""Built-in primitives, generators and `requires` predicates (docs/design/manifest.md).

This module is the list of each closed set. Each table maps a member's name, as an expression
writes it, to its implementation on Python values, whose docstring states what it computes.
"""

from __future__ import annotations

import math
import numbers
import random
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any

from tileops.manifest._dtype_rules import DTYPE_BITS, DTYPE_CATEGORY, FLOAT8_DTYPES

# The seed both conftests give the global RNG; every private workload RNG derives from it.
WORKLOAD_SEED = 1235

__all__ = [
    "GENERATORS",
    "GENERATOR_KINDS",
    "GENERATOR_RANKS",
    "GENERATOR_SHAPES",
    "PREDICATES",
    "PREDICATE_KINDS",
    "PREDICATE_RANKS",
    "PRIMITIVES",
    "PRIMITIVE_KINDS",
    "RANDOM_GENERATORS",
    "WORKLOAD_SEED",
    "flat",
    "namespace",
    "normalize_axis",
]


# The largest finite value of each floating dtype; the lowest is its negation.
_FLOAT_MAX = {
    "float16": 65504.0,
    "bfloat16": 3.3895313892515355e38,
    "float32": 3.4028234663852886e38,
    "float64": 1.7976931348623157e308,
    "float8_e4m3fn": 448.0,
    "float8_e4m3": 240.0,
    "float8_e5m2": 57344.0,
    "float8_e4m3fnuz": 240.0,
    "float8_e5m2fnuz": 57344.0,
    "float8_e8m0fnu": 1.7014118346046923e38,
}


def normalize_axis(axis: int, rank: int) -> int:
    """At rank 0, `0` and `-1` name the scalar axis; otherwise an axis lies in [-rank, rank)."""
    lo, hi = (-1, 1) if rank == 0 else (-rank, rank)
    if not lo <= axis < hi:
        raise ValueError(f"axis {axis} is out of range for rank {rank}")
    return 0 if rank == 0 else axis % rank


def _axes(dim) -> list[int]:
    return [dim] if isinstance(dim, int) else list(dim)


def broadcast(*shapes: Sequence[int]) -> tuple[int, ...]:
    """PyTorch broadcasting of the shapes; raises when they do not broadcast."""
    rank = max(len(s) for s in shapes)
    out = []
    for i in range(rank):
        dims = {s[len(s) - rank + i] for s in shapes if len(s) - rank + i >= 0} - {1}
        if len(dims) > 1:
            raise ValueError(f"shapes {shapes} are not broadcastable")
        out.append(dims.pop() if dims else 1)
    return tuple(out)


def concat(shapes: Sequence[Sequence[int]], dim: int) -> tuple[int, ...]:
    """The shape of `shapes` joined along `dim`: one positive rank, equal extents off `dim`."""
    if not shapes:
        raise ValueError("concat of no shapes")
    rank = len(shapes[0])
    if rank == 0:
        raise ValueError("a rank-0 shape has no axis to concatenate along")
    axis = normalize_axis(dim, rank)
    for shape in shapes[1:]:
        if len(shape) != rank or any(
            a != b for i, (a, b) in enumerate(zip(shape, shapes[0], strict=True)) if i != axis
        ):
            raise ValueError(f"shapes {shapes} differ off axis {dim}")
    return (*shapes[0][:axis], sum(s[axis] for s in shapes), *shapes[0][axis + 1 :])


def reduced(
    shape: Sequence[int], dim: int | Sequence[int] | None, keepdim: bool, mode: str
) -> tuple[int, ...]:
    """The shape after reducing `dim`; `None` reduces every axis, an empty sequence follows `mode`.

    `mode` is `'full'` (reduce every axis), `'noop'` (reduce none) or `'reject'` (raise).
    """
    rank = len(shape)
    if dim is None:
        axes = set(range(rank))
    elif not isinstance(dim, int) and len(dim) == 0:
        if mode == "reject":
            raise ValueError("an empty dim is rejected")
        axes = set(range(rank)) if mode == "full" else set()
    else:
        axes = {normalize_axis(d, rank) for d in _axes(dim)}
    if rank == 0:
        return ()
    return tuple(1 if i in axes else s for i, s in enumerate(shape) if keepdim or i not in axes)


def valid_axes(dim: int | Sequence[int] | None, rank: int) -> bool:
    """Whether every axis normalizes at `rank`; `None` is valid."""
    try:
        if dim is not None:
            [normalize_axis(d, rank) for d in _axes(dim)]
    except ValueError:
        return False
    return True


def unique_axes(dim: int | Sequence[int] | None, rank: int) -> bool:
    """Whether the normalized axes are distinct."""
    if dim is None or isinstance(dim, int):
        return True
    return len({normalize_axis(d, rank) for d in dim}) == len(dim)


def per_axis(
    value: int | list[int | None] | tuple[int | None, ...] | None,
    i: int,
    n: int,
    fallback: int | None = None,
) -> int:
    """Item `i` of a length-`n` sequence, a scalar itself, or `fallback` for `None`."""
    if isinstance(value, (list, tuple)):
        if len(value) != n:
            raise ValueError(f"expected {n} values, got {value}")
        value = value[i]
    if value is None:
        if fallback is None:
            raise ValueError("per_axis: the value and its fallback are both None")
        return fallback
    return value


def ceil_div(a: int, b: int) -> int:
    """`a / b` rounded up, for a positive `b`."""
    if b <= 0:
        raise ValueError(f"ceil_div needs a positive divisor, got {b}")
    return -(-a // b)


def _seq_extreme(fn):
    def extreme(values, default=None):
        """The extreme of the values, or `default` when there are none."""
        values = list(values)
        if not values:
            if default is None:
                raise ValueError(f"{fn.__name__} of an empty sequence needs a default")
            return default
        return fn(values)

    return extreme


def conv_out(length: int, kernel: int, stride: int, padding: int, dilation: int) -> int:
    """The convolution output length."""
    return (length + 2 * padding - dilation * (kernel - 1) - 1) // stride + 1


def pool_out(
    length: int, kernel: int, stride: int, padding: int, dilation: int, ceil_mode: bool
) -> int:
    """The pooling output length, never negative."""
    span = dilation * (kernel - 1) + 1
    out = (length + 2 * padding - span + (stride - 1 if ceil_mode else 0)) // stride + 1
    if ceil_mode and (out - 1) * stride >= length + padding:
        out -= 1
    return max(out, 0)


def moe_capacity(layout: Any, rows: int, experts: int) -> int:
    """Rows the layout materializes: `E * max_m` masked, `R + E * (alignment - 1)` rounded up to `alignment` aligned, else `R`."""
    if layout.kind == "masked":
        return experts * layout.max_m
    if layout.packing == "aligned":
        a = layout.alignment
        return ceil_div(rows + experts * (a - 1), a) * a
    return rows


def promote_int_to_float(dtype: str) -> str:
    """float32 for an integral dtype, else the dtype itself."""
    return "float32" if category(dtype) == "int" else dtype


def promote(dtypes: Sequence[str]) -> str:
    """`torch.promote_types` folded over a non-empty sequence of dtypes.

    It takes bool, integer and floating dtypes; a float8 dtype promotes only with itself.
    """
    if not dtypes:
        raise ValueError("promote of no dtypes")
    rank = {"bool": 0, "int": 1, "float": 2}
    unsupported = [d for d in dtypes if DTYPE_CATEGORY[d] not in rank]
    if unsupported:
        raise ValueError(f"promote of {unsupported[0]} is not supported")
    out = dtypes[0]
    for d in dtypes[1:]:
        a, b = sorted((out, d), key=lambda x: (rank[DTYPE_CATEGORY[x]], DTYPE_BITS[x]))
        if a == b:
            out = a
        elif {a, b} & FLOAT8_DTYPES:
            raise ValueError(f"{a} and {b} do not promote")
        elif DTYPE_CATEGORY[a] != DTYPE_CATEGORY[b]:
            out = b
        elif {a, b} == {"uint8", "int8"}:
            out = "int16"
        elif {a, b} == {"float16", "bfloat16"}:
            out = "float32"
        else:
            out = b
    return out


def coalesce_dtype(value: str | None, dtype: str) -> str:
    """`value` when present, else `dtype`."""
    return dtype if value is None else value


def rope_yarn_cache_rows(max_position_embeddings: int, scaling_factor: float) -> int:
    """The rows of a YaRN cos/sin cache, ``len(arange(max_position_embeddings * scaling_factor))``."""
    rows = math.ceil(max_position_embeddings * scaling_factor)
    if rows <= 0:
        raise ValueError(f"a YaRN cache of {max_position_embeddings} * {scaling_factor} has no row")
    return rows


def balanced_sizes(total: int, count: int) -> list[int]:
    """`count` sizes summing to `total`, each `total // count`, the first `total % count` one larger."""
    if count <= 0 or total < 0:
        raise ValueError(f"balanced_sizes needs count > 0 and total >= 0, got {total}, {count}")
    return [total // count + (i < total % count) for i in range(count)]


def repeat(value: int, count: int) -> list[int]:
    """`count` copies of the integer `value`."""
    if count < 0 or not isinstance(value, int) or isinstance(value, bool):
        raise ValueError(f"repeat needs an integer value and count >= 0, got {value!r}, {count}")
    return [value] * count


def category(x: str | complex) -> str:
    """`'bool'`, `'int'`, `'float'` or `'complex'`: the category of a number or a dtype name."""
    if isinstance(x, str):
        return DTYPE_CATEGORY.get(x, "int")
    if isinstance(x, bool):
        return "bool"
    if isinstance(x, numbers.Integral):
        return "int"
    return "float" if isinstance(x, numbers.Real) else "complex"


def _fits_float(v, dtype):
    if math.isinf(v):
        # Floating formats without an infinity.
        return dtype not in (
            "float8_e4m3fn",
            "float8_e4m3fnuz",
            "float8_e5m2fnuz",
            "float8_e8m0fnu",
        )
    return math.isnan(v) or -_FLOAT_MAX[dtype] <= v <= _FLOAT_MAX[dtype]


def representable(v: complex, dtype: str) -> bool:
    """Whether `v` converts to `dtype` without overflow, by PyTorch's scalar conversion rule."""
    if dtype == "bool":
        return True
    part = {"complex64": "float32", "complex128": "float64"}.get(dtype)
    if part is not None:
        return _fits_float(complex(v).real, part) and _fits_float(complex(v).imag, part)
    if isinstance(v, numbers.Complex) and not isinstance(v, numbers.Real):
        return False
    if dtype in _FLOAT_MAX:
        return _fits_float(v, dtype)
    bits = DTYPE_BITS[dtype]
    lo, hi = (
        (0, 2**bits - 1) if dtype.startswith("uint") else (-(2 ** (bits - 1)), 2 ** (bits - 1) - 1)
    )
    if isinstance(v, numbers.Integral):
        # An unsigned dtype also takes a negative int it can wrap.
        return (-hi if lo == 0 else lo) <= v <= hi
    # torch takes a float below hi + 1, which converts to hi, but none below lo.
    return math.isfinite(v) and lo <= v < hi + 1


@dataclass(frozen=True)
class _Primitive:
    """One primitive: its implementation, argument kinds and result kind."""

    fn: Callable[..., Any]
    args: tuple[str, ...]
    result: str


# Argument kinds: `Axes` is `Int | Seq[Int] | None`; `name=Kind` is an optional argument passed
# by position or name; a quoted union restricts a string argument to its members.
_PRIMITIVES: dict[str, _Primitive] = {
    "broadcast": _Primitive(broadcast, ("Shape*",), "Shape"),
    "concat": _Primitive(concat, ("Seq[Shape]", "Int"), "Shape"),
    "reduced": _Primitive(
        reduced, ("Shape", "Axes", "Bool", "'full' | 'noop' | 'reject'"), "Shape"
    ),
    "valid_axes": _Primitive(valid_axes, ("Axes", "Int"), "Bool"),
    "unique_axes": _Primitive(unique_axes, ("Axes", "Int"), "Bool"),
    "per_axis": _Primitive(
        per_axis, ("Int | Seq[Maybe[Int]] | None", "Int", "Int", "fallback=Maybe[Int]"), "Int"
    ),
    "ceil_div": _Primitive(ceil_div, ("Int", "Int"), "Int"),
    "len": _Primitive(len, ("Seq",), "Dim"),
    "prod": _Primitive(math.prod, ("Seq[Int]",), "Int"),
    "sum": _Primitive(sum, ("Seq[Int]",), "Int"),
    "max": _Primitive(_seq_extreme(max), ("Seq[Int]", "default=Maybe[Int]"), "Int"),
    "min": _Primitive(_seq_extreme(min), ("Seq[Int]", "default=Maybe[Int]"), "Int"),
    "all": _Primitive(all, ("Seq[Bool]",), "Bool"),
    "conv.out": _Primitive(conv_out, ("Int", "Int", "Int", "Int", "Int"), "Int"),
    "pool.out": _Primitive(pool_out, ("Int", "Int", "Int", "Int", "Int", "Bool"), "Dim"),
    "moe.capacity": _Primitive(moe_capacity, ("ADT", "Int", "Int"), "Dim"),
    "rope.yarn_cache_rows": _Primitive(rope_yarn_cache_rows, ("Int", "Value"), "Dim"),
    "promote_int_to_float": _Primitive(promote_int_to_float, ("DType",), "DType"),
    "coalesce_dtype": _Primitive(coalesce_dtype, ("Maybe[DType]", "DType"), "DType"),
    "promote": _Primitive(promote, ("Seq[DType]",), "DType"),
    "balanced_sizes": _Primitive(balanced_sizes, ("Int", "Int"), "Seq[Int]"),
    "repeat": _Primitive(repeat, ("Int", "Int"), "Seq[Int]"),
    "category": _Primitive(category, ("Value",), "'bool' | 'int' | 'float' | 'complex'"),
    "representable": _Primitive(representable, ("Value", "DType"), "Bool"),
}
PRIMITIVES: dict[str, Callable[..., Any]] = {n: p.fn for n, p in _PRIMITIVES.items()}
PRIMITIVE_KINDS: dict[str, tuple[tuple[str, ...], str]] = {
    n: (p.args, p.result) for n, p in _PRIMITIVES.items()
}


def namespace() -> dict[str, object]:
    """The names an expression evaluates against: every primitive, dotted ones as attributes."""
    scope: dict[str, object] = {"__builtins__": {}, "inf": math.inf}
    for name, fn in PRIMITIVES.items():
        head, _, attr = name.partition(".")
        if attr:
            scope.setdefault(head, SimpleNamespace()).__dict__[attr] = fn
        else:
            scope[name] = fn
    return scope


# ---------------------------------------------------------------- generators


def as_tensor(values: Sequence[int]) -> list[int]:
    """The non-negative list itself."""
    if any(v < 0 for v in values):
        raise ValueError(f"as_tensor needs a non-negative list, got {values}")
    return list(values)


def prefix_sum(lengths: Sequence[int]) -> list[int]:
    """`[0]` followed by the running sums of the lengths."""
    out = [0]
    for n in as_tensor(lengths):
        out.append(out[-1] + n)
    return out


def exclusive_prefix_sum(lengths: Sequence[int]) -> list[int]:
    """Item `i` is the sum of the lengths before it."""
    if not lengths:
        raise ValueError("exclusive_prefix_sum needs a non-empty list")
    return prefix_sum(lengths)[:-1]


def chunk_indices(lengths: Sequence[int], chunk: int) -> list[list[int]]:
    """One `(request, chunk)` row per `chunk`-sized piece of each length."""
    if chunk <= 0:
        raise ValueError(f"chunk must be positive, got {chunk}")
    return [[i, j] for i, n in enumerate(as_tensor(lengths)) for j in range(ceil_div(n, chunk))]


def token_indices(lengths: Sequence[int]) -> list[list[int]]:
    """One `(sequence, position)` row per token."""
    if not lengths or any(n <= 0 for n in lengths):
        raise ValueError(f"token_indices needs a non-empty positive list, got {lengths}")
    return [[i, j] for i, n in enumerate(lengths) for j in range(n)]


def packed_positions(lengths: Sequence[int]) -> list[int]:
    """Positions restarting at 0 for each sequence."""
    if not lengths or any(n <= 0 for n in lengths):
        raise ValueError(f"packed_positions needs a non-empty positive list, got {lengths}")
    return [j for n in lengths for j in range(n)]


def stacked_positions(
    lead: Sequence[int], lengths: Sequence[int], image: Sequence[int] = ()
) -> object:
    """`packed_positions(lengths)` repeated over the leading shape `lead`; `lead` empty gives it once.

    With `image` `(h, w)`, `lead` is `(3,)` and each sequence opens with an `h` by `w` image:
    its tokens take temporal position 0 and their row and column as height and width
    positions, and the text after it takes `max(h, w)` onwards on all three axes. A sequence
    shorter than the image takes its first tokens.
    """
    if any(n < 0 for n in lead):
        raise ValueError(f"stacked_positions needs non-negative leading extents, got {lead}")
    if not image:
        return full(lead, packed_positions(lengths))
    if tuple(lead) != (3,) or len(image) != 2 or min(image) <= 0:
        raise ValueError(f"an image needs lead (3,) and a positive (h, w), got {lead}, {image}")
    if not lengths or any(n <= 0 for n in lengths):
        raise ValueError(f"stacked_positions needs a non-empty positive list, got {lengths}")
    height, width = image
    grid = [(0, r, c) for r in range(height) for c in range(width)]
    rows: list[list[int]] = [[], [], []]
    for n in lengths:
        for j in range(n):
            point = grid[j] if j < len(grid) else (max(height, width) + j - len(grid),) * 3
            for axis in range(3):
                rows[axis].append(point[axis])
    return rows


def chunk_offsets(lengths: Sequence[int], chunk: int) -> list[int]:
    """The prefix sum of each length's chunk count."""
    if chunk <= 0:
        raise ValueError(f"chunk must be positive, got {chunk}")
    return prefix_sum([ceil_div(n, chunk) for n in as_tensor(lengths)])


def paged_block_table(rng: random.Random, batch: int, width: int, pool: int) -> list[list[int]]:
    """Disjoint random pages per request when the pool holds them all, else the first `width` of a permutation per request."""
    if not 0 < width <= pool:
        raise ValueError(f"paged_block_table needs 0 < width <= pool, got {width}, {pool}")
    if pool >= batch * width:
        pages = rng.sample(range(pool), batch * width)
        return [pages[b * width : (b + 1) * width] for b in range(batch)]
    return [rng.sample(range(pool), width) for _ in range(batch)]


def nsa_block_indices(
    rng: random.Random,
    lengths: Sequence[int],
    block_size: int,
    selected: int,
    heads_kv: int,
    key_lengths: Sequence[int] | None = None,
) -> list[list[list[int]]]:
    """Position `j` sees `max(ceil_div(j, block_size), 1)` blocks and draws up to `selected` distinct ones per head, ascending, padded with the sentinel `sum(key_lengths)`. A sequence's `lengths[i]` queries are the last ones of its `key_lengths[i]` keys, which default to `lengths`."""
    if not lengths or any(n <= 0 for n in lengths) or min(block_size, selected, heads_kv) <= 0:
        raise ValueError("nsa_block_indices needs positive arguments and a non-empty positive list")
    keys = lengths if key_lengths is None else key_lengths
    if len(keys) != len(lengths) or any(k < n for k, n in zip(keys, lengths, strict=False)):
        raise ValueError(
            "nsa_block_indices needs one key length per sequence, at least its queries"
        )
    sentinel = sum(keys)
    rows = []
    for n, k in zip(lengths, keys, strict=True):
        for j in range(k - n, k):
            # The sentinel exceeds every visible block, so sorting leaves the padding last.
            visible = max(ceil_div(j, block_size), 1)
            rows.append(
                [sorted(_padded_sample(rng, visible, selected, sentinel)) for _ in range(heads_kv)]
            )
    return rows


def nsa_block_counts(
    rng: random.Random, tokens: int, heads_kv: int, selected: int
) -> list[list[int]]:
    """Each count uniform in `[1, selected]`."""
    if min(tokens, heads_kv, selected) <= 0:
        raise ValueError("nsa_block_counts needs positive arguments")
    return [[rng.randint(1, selected) for _ in range(heads_kv)] for _ in range(tokens)]


def topk_ids(rng: random.Random, rows: int, k: int, experts: int) -> list[list[int]]:
    """`rows` rows of `k` distinct random values in `[0, experts)`."""
    if not 0 < k <= experts:
        raise ValueError(f"topk_ids needs 0 < K <= E, got K={k}, E={experts}")
    return [rng.sample(range(experts), k) for _ in range(rows)]


def _nest(shape: Sequence[int], leaf: Callable[[], Any]) -> Any:
    """A nested list of `shape` holding what `leaf()` returns, called in row-major order."""
    if not shape:
        return leaf()
    return [_nest(shape[1:], leaf) for _ in range(shape[0])]


def _padded_sample(rng: random.Random, visible: int, k: int, pad: int) -> list[int]:
    """Up to `k` distinct random values in `[0, visible)`, padded to `k` with `pad`."""
    picked = rng.sample(range(visible), min(k, visible))
    return picked + [pad] * (k - len(picked))


def random_ints(rng: random.Random, shape: Sequence[int], lo: int, hi: int) -> Any:
    """Independent integers in [lo, hi), nested to `shape`: a scalar at rank 0."""
    if lo >= hi and math.prod(shape) > 0:
        raise ValueError(f"random_ints needs lo < hi, got [{lo}, {hi})")
    if any(n < 0 for n in shape):
        raise ValueError(f"random_ints: shape {shape} has a negative extent")
    return _nest(tuple(shape), lambda: rng.randrange(lo, hi))


def sample_indices(rng: random.Random, n: int, hi: int) -> list[int]:
    """`n` distinct random values in `[0, hi)`."""
    if not 0 <= n <= hi:
        raise ValueError(f"sample_indices needs 0 <= n <= hi, got n={n}, hi={hi}")
    return rng.sample(range(hi), n)


def distinct_ids(rng: random.Random, shape: Sequence[int], hi: int) -> object:
    """Distinct random values in `[0, hi)` filling `shape` in row-major order."""
    if any(n < 0 for n in shape):
        raise ValueError(f"distinct_ids needs non-negative extents, got {shape}")
    values = iter(sample_indices(rng, math.prod(shape), hi))
    return _nest(tuple(shape), lambda: next(values))


def causal_topk_indices(
    rng: random.Random,
    batch: int,
    seq: int,
    heads_kv: int,
    k: int,
    extent: int,
    start: int,
    stride: int,
) -> list[list[list[list[int]]]]:
    """Per token and head, up to `k` distinct keys it can see, padded with `extent`."""
    if min(batch, seq, heads_kv, k, extent, stride) <= 0 or start < 0:
        raise ValueError(
            "causal_topk_indices needs positive B, S, H_kv, K, E, stride and start >= 0"
        )
    rows = []
    for _ in range(batch):
        per_token = []
        for t in range(seq):
            visible = min(max(1, (t + start) // stride), extent)
            per_token.append([_padded_sample(rng, visible, k, extent) for _ in range(heads_kv)])
        rows.append(per_token)
    return rows


def sparse_topk_positions(
    rng: random.Random, lengths: Sequence[int], queries: int, k: int
) -> list[list[list[int]]]:
    """Per request of length `n` and query `s`, up to `k` distinct positions in `[0, n - queries + s]`, padded with -1."""
    if queries <= 0 or k <= 0 or any(n < queries for n in lengths):
        raise ValueError(
            f"attn.sparse_topk_positions needs S_q > 0, K > 0 and every length >= S_q, "
            f"got lengths={lengths}, S_q={queries}, K={k}"
        )
    return [
        [_padded_sample(rng, n - queries + s + 1, k, -1) for s in range(queries)] for n in lengths
    ]


def key_windows(lengths: Sequence[int], first: int, count: int, side: str) -> list[int]:
    """Per query position, the first key of its sequence (`start`) or one past itself (`end`)."""
    if not lengths or any(n <= 0 for n in lengths):
        raise ValueError(f"key_windows needs a non-empty positive list, got {lengths}")
    if first < 0 or count < 0 or first + count > sum(lengths):
        raise ValueError(
            f"key_windows needs 0 <= first and first + count <= {sum(lengths)}, "
            f"got first={first}, count={count}"
        )
    if side not in ("start", "end"):
        raise ValueError(f"key_windows side must be 'start' or 'end', got {side!r}")
    starts = prefix_sum(lengths)
    out, segment = [], 0
    for p in range(first, first + count):
        while starts[segment + 1] <= p:
            segment += 1
        out.append(starts[segment] if side == "start" else p + 1)
    return out


def full(shape: Sequence[int], value: int) -> object:
    """A nested list of `shape` holding `value`."""
    if any(n < 0 for n in shape):
        raise ValueError(f"full needs non-negative extents, got {shape}")
    return _nest(tuple(shape), lambda: value)


def _segment_ids(sizes, scale=1):
    return [i for i, n in enumerate(sizes) for _ in range(n * scale)]


def moe_layout_metadata(layout: Any, rows: int, experts: int) -> list[int]:
    """Metadata of `layout` for `rows` rows split across `experts` as evenly as the layout allows."""
    if experts <= 0 or rows < 0:
        raise ValueError(f"moe.layout_metadata needs E > 0 and R >= 0, got R={rows}, E={experts}")
    if layout.kind == "masked":
        if rows != experts * layout.max_m:
            raise ValueError(f"masked metadata needs R == E * max_m, got R={rows}")
        return [layout.max_m if i % 2 == 0 else layout.max_m // 2 for i in range(experts)]
    per_row = layout.metadata_kind == "per_row"
    if layout.packing == "tight":
        sizes = balanced_sizes(rows, experts)
        return _segment_ids(sizes) if per_row else prefix_sum(sizes)[1:]
    a = layout.alignment
    if rows % a:
        raise ValueError(f"aligned metadata needs R % alignment == 0, got R={rows}, alignment={a}")
    tiles = balanced_sizes(rows // a, experts)
    if per_row:
        return _segment_ids(tiles, a)
    starts = prefix_sum(tiles)
    return [a * starts[i] + (a * t - a // 2 if t > 0 else 0) for i, t in enumerate(tiles)]


def moe_masked_routed_metadata(layout: Any, experts: int, tokens: int) -> list[int]:
    """Valid counts of a masked `layout` when `tokens` routed rows land on `experts` experts.

    `idle = round(experts * exp(-tokens / experts))` experts get no rows: the number uniform
    routing is expected to leave empty, each expert's rows being Poisson with mean
    `tokens / experts`. They sit at the evenly spaced positions
    `(k * experts + experts // 2) // idle` for `k` in `range(idle)`, so idle experts lie between
    busy ones; with no tokens every expert is idle. The busy experts, in order, split `tokens`
    two to one: even positions among them draw weight 2 and odd ones weight 1, each gets its
    share rounded down, and the rows left over go one each to the largest remainders, the lower
    position first on a tie. The counts sum to `tokens`. Where `idle` rounds to zero the counts
    are the plain two-to-one split over all experts.
    """
    if layout.kind != "masked":
        raise ValueError(f"moe.masked_routed_metadata needs a masked layout, got {layout.kind}")
    if experts <= 0 or tokens < 0:
        raise ValueError(
            f"moe.masked_routed_metadata needs E > 0 and T >= 0, got E={experts}, T={tokens}"
        )
    idle = round(experts * math.exp(-tokens / experts))
    idle_positions = {(k * experts + experts // 2) // idle for k in range(idle)}
    # The stride experts / idle is at least 1, so the positions are distinct.
    assert len(idle_positions) == idle
    busy = [i for i in range(experts) if i not in idle_positions]
    weights = [2 if j % 2 == 0 else 1 for j in range(len(busy))]
    total = sum(weights)
    counts = [0] * experts
    # For tokens >= 1, experts * exp(-tokens / experts) < experts - 0.5, so idle < experts and
    # some expert is busy; only tokens == 0 leaves busy empty and every count zero.
    if busy:
        shares = [tokens * w // total for w in weights]
        order = sorted(range(len(busy)), key=lambda j: (-(tokens * weights[j] % total), j))
        for j in order[: tokens - sum(shares)]:
            shares[j] += 1
        for i, share in zip(busy, shares, strict=True):
            counts[i] = share
    if max(counts) > layout.max_m:
        raise ValueError(
            f"moe.masked_routed_metadata gives an expert {max(counts)} rows, past "
            f"max_m={layout.max_m} (E={experts}, T={tokens})"
        )
    return counts


def _contiguous_runs(layout, routed):
    """Rows each expert's run takes in a contiguous `layout`.

    A run is its routed rows, padded to a multiple of the alignment under aligned packing.
    """
    if layout.packing == "tight":
        return routed
    return [ceil_div(n, layout.alignment) * layout.alignment for n in routed]


def moe_routed_metadata(layout: Any, experts: int, routed: Sequence[int]) -> list[int]:
    """Metadata of `layout` for routed rows.

    `routed` is `(T,)` for a masked layout, whose counts for `T` routed rows
    `moe.masked_routed_metadata` gives, and one row count per expert for a contiguous layout.

    Contiguous experts run in order; aligned packing pads each run to a multiple of the
    alignment, and per-row ids mark a run's padding rows as its expert's.
    """
    if layout.kind == "masked":
        (tokens,) = routed
        return moe_masked_routed_metadata(layout, experts, tokens)
    if len(routed) != experts or any(n < 0 for n in routed):
        raise ValueError(
            f"moe.routed_metadata needs one non-negative row count per expert, got {routed} "
            f"for E={experts}"
        )
    runs = _contiguous_runs(layout, routed)
    if layout.metadata_kind == "per_row":
        return _segment_ids(runs)
    return [start + n for start, n in zip(prefix_sum(runs), routed, strict=False)]


@dataclass(frozen=True)
class _Generator:
    """One generator and the facts the workload instantiation reads of it.

    ``args`` are its argument kinds, ``shape`` its result's shape from its arguments, ``rank``
    that shape's rank where fixed, and ``random`` whether it takes an RNG as first argument.
    """

    fn: Callable[..., Any]
    args: tuple[str, ...]
    shape: Callable[..., tuple[int, ...]]
    rank: int | None = None
    random: bool = False


# Argument kinds leave out a pseudo-random generator's RNG; `full`'s and `random_ints`' rank
# is the length of their shape.
_GENERATORS: dict[str, _Generator] = {
    "as_tensor": _Generator(as_tensor, ("Seq[Int]",), lambda L: (len(L),), rank=1),
    "prefix_sum": _Generator(prefix_sum, ("Seq[Int]",), lambda L: (len(L) + 1,), rank=1),
    "exclusive_prefix_sum": _Generator(
        exclusive_prefix_sum, ("Seq[Int]",), lambda L: (len(L),), rank=1
    ),
    "chunk_indices": _Generator(
        chunk_indices, ("Seq[Int]", "Int"), lambda L, c: (sum(ceil_div(n, c) for n in L), 2), rank=2
    ),
    "token_indices": _Generator(token_indices, ("Seq[Int]",), lambda L: (sum(L), 2), rank=2),
    "packed_positions": _Generator(packed_positions, ("Seq[Int]",), lambda L: (sum(L),), rank=1),
    "stacked_positions": _Generator(
        stacked_positions,
        ("Seq[Int]", "Seq[Int]", "image=Seq[Int]"),
        lambda lead, L, image=(): (*lead, sum(L)),
    ),
    "chunk_offsets": _Generator(
        chunk_offsets, ("Seq[Int]", "Int"), lambda L, c: (len(L) + 1,), rank=1
    ),
    "paged_block_table": _Generator(
        paged_block_table,
        ("Int", "Int", "Int"),
        lambda batch, width, pool: (batch, width),
        rank=2,
        random=True,
    ),
    "nsa_block_indices": _Generator(
        nsa_block_indices,
        ("Seq[Int]", "Int", "Int", "Int", "key_lengths=Seq[Int]"),
        lambda L, block, selected, heads, key_lengths=None: (sum(L), heads, selected),
        rank=3,
        random=True,
    ),
    "nsa_block_counts": _Generator(
        nsa_block_counts,
        ("Int", "Int", "Int"),
        lambda tokens, heads, selected: (tokens, heads),
        rank=2,
        random=True,
    ),
    "topk_ids": _Generator(
        topk_ids, ("Int", "Int", "Int"), lambda rows, k, experts: (rows, k), rank=2, random=True
    ),
    "random_ints": _Generator(
        random_ints, ("Seq[Int]", "Int", "Int"), lambda shape, lo, hi: tuple(shape), random=True
    ),
    "sample_indices": _Generator(
        sample_indices, ("Int", "Int"), lambda n, hi: (n,), rank=1, random=True
    ),
    "distinct_ids": _Generator(
        distinct_ids, ("Seq[Int]", "Int"), lambda shape, hi: tuple(shape), random=True
    ),
    "moe.layout_metadata": _Generator(
        moe_layout_metadata,
        ("ADT", "Int", "Int"),
        lambda layout, rows, experts: (
            (rows,)
            if layout.kind == "contiguous" and layout.metadata_kind == "per_row"
            else (experts,)
        ),
        rank=1,
    ),
    "moe.masked_routed_metadata": _Generator(
        moe_masked_routed_metadata,
        ("ADT", "Int", "Int"),
        lambda layout, experts, tokens: (experts,),
        rank=1,
    ),
    "moe.routed_metadata": _Generator(
        moe_routed_metadata,
        ("ADT", "Int", "Seq[Int]"),
        lambda layout, experts, routed: (
            (sum(_contiguous_runs(layout, routed)),)
            if layout.kind == "contiguous" and layout.metadata_kind == "per_row"
            else (experts,)
        ),
        rank=1,
    ),
    "causal_topk_indices": _Generator(
        causal_topk_indices,
        ("Int", "Int", "Int", "Int", "Int", "Int", "Int"),
        lambda batch, seq, heads, k, extent, start, stride: (batch, seq, heads, k),
        rank=4,
        random=True,
    ),
    "attn.sparse_topk_positions": _Generator(
        sparse_topk_positions,
        ("Seq[Int]", "Int", "Int"),
        lambda L, queries, k: (len(L), queries, k),
        rank=3,
        random=True,
    ),
    "key_windows": _Generator(
        key_windows,
        ("Seq[Int]", "Int", "Int", "'start' | 'end'"),
        lambda L, first, count, side: (count,),
        rank=1,
    ),
    "full": _Generator(full, ("Seq[Int]", "Int"), lambda shape, value: tuple(shape)),
}
# Deterministic generators take no RNG; pseudo-random ones take it as their first argument.
GENERATORS: dict[str, Callable[..., Any]] = {n: g.fn for n, g in _GENERATORS.items()}
# Every generator yields a value.
GENERATOR_KINDS: dict[str, tuple[tuple[str, ...], str]] = {
    n: (g.args, "Value") for n, g in _GENERATORS.items()
}
GENERATOR_RANKS = {n: g.rank for n, g in _GENERATORS.items() if g.rank is not None}
GENERATOR_SHAPES: dict[str, Callable[..., tuple[int, ...]]] = {
    n: g.shape for n, g in _GENERATORS.items()
}
RANDOM_GENERATORS = frozenset(n for n, g in _GENERATORS.items() if g.random)


# ---------------------------------------------------------------- requires predicates


def flat(values: object) -> list[object]:
    """The values of a nested list, in order; a value that is not a list is one value."""
    return [y for x in values for y in flat(x)] if isinstance(values, list) else [values]


def prefix_offsets(x: Sequence[int], total: int) -> bool:
    """`x` starts at 0, is non-decreasing and ends at `total`."""
    return (
        bool(x)
        and x[0] == 0
        and all(a <= b for a, b in zip(x, x[1:], strict=False))
        and x[-1] == total
    )


def max_segment(x: Sequence[int], bound: int) -> bool:
    """Adjacent differences of `x` are at most `bound`."""
    return all(b - a <= bound for a, b in zip(x, x[1:], strict=False))


def in_range(x: object, lo: int, hi: int) -> bool:
    """Every element of `x` lies in `[lo, hi)`."""
    if not isinstance(x, list):
        return lo <= x < hi
    if set(map(type, x)) == {int}:
        return lo <= min(x) and max(x) < hi
    return all(in_range(v, lo, hi) for v in x)


def sums_to(x: Sequence[int], total: int) -> bool:
    """The elements of `x` sum to `total`."""
    return sum(x) == total


def exclusive_prefix_of(x: Sequence[int], lengths: Sequence[int]) -> bool:
    """`x` has one element per length; element `i` is the sum of the lengths before it."""
    return len(x) == len(lengths) and all(v == sum(lengths[:i]) for i, v in enumerate(x))


def chunk_offsets_of(x: Sequence[int], offsets: Sequence[int], chunk: int) -> bool:
    """`x` counts, cumulatively, the `chunk`-sized pieces of each segment of `offsets`."""
    if chunk <= 0:
        return False
    sizes = [ceil_div(b - a, chunk) for a, b in zip(offsets, offsets[1:], strict=False)]
    return all(n >= 0 for n in sizes) and x == prefix_sum(sizes)


def token_rows_of(x: Sequence[Sequence[int]], offsets: Sequence[int]) -> bool:
    """Row `t` of `x` is `(i, t - offsets[i])` for the segment `i` of `offsets` holding `t`."""
    rows = [
        [i, t - offsets[i]]
        for i in range(len(offsets) - 1)
        for t in range(offsets[i], offsets[i + 1])
    ]
    return [list(row) for row in x] == rows


def paged_fits(x: Sequence[int], cu: Sequence[int], cap: int) -> bool:
    """Element `i` of `x` plus segment `i` of `cu` is at most `cap`."""
    scalars = all(isinstance(v, int) for v in (*x, *cu))
    return (
        scalars
        and len(cu) == len(x) + 1
        and all(c + (cu[i + 1] - cu[i]) <= cap for i, c in enumerate(x))
    )


def moe_layout_valid(x: Sequence[int], layout: Any, rows: int, experts: int) -> bool:
    """`x` is valid metadata of `layout` for `rows` rows and `experts` experts."""
    if layout.kind == "masked":
        return len(x) == experts and all(0 <= v <= layout.max_m for v in x)
    ordered = all(a <= b for a, b in zip(x, x[1:], strict=False))
    a = layout.alignment
    if layout.metadata_kind == "per_row":
        top = experts + (layout.packing == "aligned")
        changes = all(i % a == 0 for i in range(1, len(x)) if x[i] != x[i - 1])
        return len(x) == rows and ordered and all(0 <= v < top for v in x) and changes
    if len(x) != experts:
        return False
    if layout.packing == "tight":
        return ordered and (not x or (x[0] >= 0 and x[-1] == rows))
    ends = [0, *x]
    return all(ends[i + 1] >= ceil_div(ends[i], a) * a for i in range(len(x))) and (
        not x or x[-1] <= rows
    )


@dataclass(frozen=True)
class _Predicate:
    """One predicate and the facts its checks read.

    ``args`` are its argument kinds after the constrained tensor's contents, ``rank`` the rank
    it reads that tensor at where fixed, and ``determining`` whether it fixes the tensor's
    contents from its other arguments, so the roofline charges no read for the tensor.
    """

    fn: Callable[..., bool]
    args: tuple[str, ...]
    rank: int | None = None
    determining: bool = False


# `in_range` reads its tensor at any rank.
_PREDICATES: dict[str, _Predicate] = {
    "prefix_offsets": _Predicate(prefix_offsets, ("Int",), rank=1),
    "max_segment": _Predicate(max_segment, ("Int",), rank=1),
    "in_range": _Predicate(in_range, ("Int", "Int")),
    "sums_to": _Predicate(sums_to, ("Int",), rank=1),
    "exclusive_prefix_of": _Predicate(exclusive_prefix_of, ("Seq[Int]",), rank=1, determining=True),
    "token_rows_of": _Predicate(token_rows_of, ("Seq[Int]",), rank=2, determining=True),
    "chunk_offsets_of": _Predicate(chunk_offsets_of, ("Seq[Int]", "Int"), rank=1, determining=True),
    "attn.paged_fits": _Predicate(paged_fits, ("Seq[Int]", "Int"), rank=1),
    "moe.layout_valid": _Predicate(moe_layout_valid, ("ADT", "Int", "Int"), rank=1),
}
# The constrained tensor's contents are each predicate's first argument.
PREDICATES: dict[str, Callable[..., bool]] = {n: p.fn for n, p in _PREDICATES.items()}
# Every predicate yields a bool.
PREDICATE_KINDS: dict[str, tuple[tuple[str, ...], str]] = {
    n: (p.args, "Bool") for n, p in _PREDICATES.items()
}
PREDICATE_RANKS = {n: p.rank for n, p in _PREDICATES.items() if p.rank is not None}
DETERMINING_PREDICATES = frozenset(n for n, p in _PREDICATES.items() if p.determining)

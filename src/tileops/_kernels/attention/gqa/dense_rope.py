"""The Q/K RoPE stage that dense GQA kernels run ahead of attention."""

from collections.abc import Callable

import tilelang
import tilelang.language as T
import torch

from tileops._kernels.build_target import CUDA_COMPILE_FLAGS, target_cache
from tileops._kernels.kernel_base import CompiledProgram

__all__ = ["make_dense_qk_rope_preprocessor"]


@target_cache(maxsize=32)
@tilelang.jit(
    out_idx=[4, 5],
    pass_configs={
        tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: True,
        tilelang.PassConfigKey.TL_DISABLE_THREAD_STORAGE_SYNC: True,
    },
    compile_flags=["--use_fast_math", *CUDA_COMPILE_FLAGS],
)
def _gqa_dense_rope_qk_kernel(
    B,
    H,
    Hkv,
    Sq,
    Skv,
    D,
    max_position,
    rotary_dim,
    rope_layout,
    dtype,
    rope_dtype=None,
    out_dtype=None,
):
    rope_dtype = dtype if rope_dtype is None else rope_dtype
    out_dtype = dtype if out_dtype is None else out_dtype
    threads = 256
    num_per_thread = 4
    half = rotary_dim // 2
    q_rows = B * Sq * H
    k_rows = B * Skv * Hkv
    q_pairs = q_rows * half
    k_pairs = k_rows * half
    tail = D - rotary_dim
    q_tail = q_rows * tail
    k_tail = k_rows * tail
    walked = max(q_pairs, k_pairs, q_tail, k_tail)
    block_size = threads * num_per_thread
    co = Skv - Sq

    @T.macro
    def rotate_pair(X, XRot, RopeCos, RopeSin, pair, heads, seq_len, first_position):
        """Rotate pair ``pair`` of ``X``; a row of ``heads`` heads sits at its token's position
        plus ``first_position`` in the tables."""
        row = pair // half
        freq = pair % half
        seq = (row // heads) % seq_len
        d0 = freq if rope_layout == "neox" else freq * 2
        d1 = freq + half if rope_layout == "neox" else freq * 2 + 1
        base = row * D
        c = T.Cast("float32", RopeCos[first_position + seq, freq])
        s = T.Cast("float32", RopeSin[first_position + seq, freq])
        x0 = T.Cast("float32", X[base + d0])
        x1 = T.Cast("float32", X[base + d1])
        XRot[base + d0] = T.Cast(out_dtype, x0 * c - x1 * s)
        XRot[base + d1] = T.Cast(out_dtype, x1 * c + x0 * s)

    @T.macro
    def copy_tail(X, XRot, pair):
        """Copy element ``pair`` of the unrotated channels past ``rotary_dim``."""
        idx = pair // tail * D + rotary_dim + pair % tail
        XRot[idx] = X[idx]

    @T.prim_func
    def main(
        Q: T.Tensor([q_rows * D], dtype),
        K: T.Tensor([k_rows * D], dtype),
        RopeCos: T.Tensor([max_position, half], rope_dtype),
        RopeSin: T.Tensor([max_position, half], rope_dtype),
        QRot: T.Tensor([q_rows * D], out_dtype),
        KRot: T.Tensor([k_rows * D], out_dtype),
    ):
        with T.Kernel(T.ceildiv(walked, block_size), threads=threads) as bx:
            for tx, it in T.Parallel(threads, num_per_thread):
                pair = (bx * threads + tx) * num_per_thread + it
                if pair < q_pairs:
                    rotate_pair(Q, QRot, RopeCos, RopeSin, pair, H, Sq, co)
                if pair < k_pairs:
                    rotate_pair(K, KRot, RopeCos, RopeSin, pair, Hkv, Skv, 0)
                if tail > 0:
                    if pair < q_tail:
                        copy_tail(Q, QRot, pair)
                    if pair < k_tail:
                        copy_tail(K, KRot, pair)

    return main


class _DenseQKRoPEPreprocessor:
    """The stage that rotates Dense Q and K once before an attention implementation consumes
    them; the kernel that owns it compiles it with :meth:`build`."""

    def __init__(
        self,
        batch: int,
        heads: int,
        heads_kv: int,
        seq_len_q: int,
        seq_len_kv: int,
        dim: int,
        max_position: int,
        rotary_dim: int,
        rope_layout: str,
        dtype: str,
        rope_dtype: str | None = None,
        out_dtype: str | None = None,
    ) -> None:
        self.out_dtype = out_dtype
        self.args = (
            batch,
            heads,
            heads_kv,
            seq_len_q,
            seq_len_kv,
            dim,
            max_position,
            rotary_dim,
            rope_layout,
            dtype,
            rope_dtype,
        )

    def build(self) -> Callable:
        """The rotation, launched as ``rotate(q, k, rope_cos, rope_sin) -> (q_rot, k_rot)``."""
        program = CompiledProgram(_gqa_dense_rope_qk_kernel(*self.args, out_dtype=self.out_dtype))

        def rotate(
            q: torch.Tensor,
            k: torch.Tensor,
            rope_cos: torch.Tensor | None,
            rope_sin: torch.Tensor | None,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            if rope_cos is None or rope_sin is None:
                raise ValueError("fused RoPE requires rope_cos and rope_sin")
            q_rot, k_rot = program(q.reshape(-1), k.reshape(-1), rope_cos, rope_sin)
            return q_rot.reshape_as(q), k_rot.reshape_as(k)

        return rotate


def make_dense_qk_rope_preprocessor(
    *,
    fuse_rope: bool,
    batch: int,
    heads: int,
    heads_kv: int,
    seq_len_q: int,
    seq_len_kv: int,
    dim: int,
    max_position: int,
    rotary_dim: int,
    rope_layout: str,
    dtype: str,
    rope_dtype: str | None = None,
    out_dtype: str | None = None,
) -> _DenseQKRoPEPreprocessor | None:
    """Build the shared Dense Q/K RoPE stage when requested."""
    if not fuse_rope:
        return None
    return _DenseQKRoPEPreprocessor(
        batch,
        heads,
        heads_kv,
        seq_len_q,
        seq_len_kv,
        dim,
        max_position,
        rotary_dim,
        rope_layout,
        dtype,
        rope_dtype,
        out_dtype,
    )

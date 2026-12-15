import itertools

import tilelang
import torch
from tilelang import language as T
from tilelang.layout import make_swizzled_layout

from tileops._kernels.attention.call_spec import (
    FP8LightningIndexerCall,
    FP8LightningIndexerFwdInterface,
)
from tileops._kernels.attention.ws_roles import mark_role_branches
from tileops._kernels.build_target import CUDA_COMPILE_FLAGS, target_cache
from tileops._kernels.constants import SETMAXNREG_GRANULARITY, SM90_REGISTERS
from tileops._kernels.kernel_base import CompiledProgram, Entry, Kernel

__all__ = [
    "FP8LightningIndexerKernel",
    "FP8LightningIndexerWSKernel",
]


@target_cache(maxsize=32)
def _fp8_lightning_indexer_kernel(batch, heads, index_dim, kv_group, check_scale_sign):
    @tilelang.jit(
        pass_configs={
            tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: True,
        },
    )
    def _fp8_lightning_indexer_func(block_N, num_stages, threads, block_Q):
        dtype = T.float8_e4m3fn
        accum_dtype = T.float32
        index_dtype = T.int32

        seq_len = T.dynamic("seq_len")
        seq_len_kv = T.dynamic("seq_len_kv")

        index_q_shape = [batch, seq_len * heads, index_dim]
        index_k_shape = [batch, seq_len_kv, kv_group, index_dim]
        index_k_scale_shape = [batch, seq_len_kv, kv_group]
        logits_shape = [batch, seq_len, seq_len_kv, kv_group]

        @T.prim_func
        def _fp8_lightning_indexer_main(
            IndexQ: T.Tensor(index_q_shape, dtype),  # type: ignore
            IndexK: T.Tensor(index_k_shape, dtype),  # type: ignore
            IndexKScale: T.Tensor(index_k_scale_shape, accum_dtype),  # type: ignore
            Logits: T.Tensor(logits_shape, accum_dtype),  # type: ignore
            Weights: T.Tensor([seq_len, heads], accum_dtype),  # type: ignore
            CuSeqLenKS: T.Tensor([seq_len], index_dtype),  # type: ignore
            CuSeqLenKE: T.Tensor([seq_len], index_dtype),  # type: ignore
        ):
            heads_per_group = heads // kv_group
            with T.Kernel(T.ceildiv(seq_len, block_Q), batch, threads=threads) as (bx, by):
                index_q_shared = T.alloc_shared([block_Q * heads, index_dim], dtype)
                index_k_scale_fragment = T.alloc_fragment([block_N, kv_group], accum_dtype)
                s = T.alloc_fragment([block_N, block_Q * heads], accum_dtype)  #
                s_reshaped = T.reshape(s, (block_N, block_Q, heads_per_group, kv_group))
                logits = T.alloc_fragment([block_N, block_Q, kv_group], accum_dtype)
                weights = T.alloc_fragment([block_Q, heads], accum_dtype)
                index_k_group_shared = T.alloc_shared([block_N, index_dim], dtype)
                if kv_group > 1:
                    index_k_shared = T.alloc_shared([block_N, kv_group, index_dim], dtype)
                    index_q_group_shared = T.alloc_shared(
                        [block_Q * heads_per_group, index_dim], dtype
                    )
                    s_tmp = T.alloc_fragment([block_N, block_Q * heads_per_group], accum_dtype)

                seq_len_i = bx * block_Q
                b_i = by

                cu_k_s_min = T.alloc_var(index_dtype)
                cu_k_e_max = T.alloc_var(index_dtype)

                cu_k_s_min = 2147483647
                cu_k_e_max = -2147483648

                for bq_i in T.serial(block_Q):
                    cu_k_s_min = T.min(cu_k_s_min, T.min(CuSeqLenKS[seq_len_i + bq_i], seq_len_kv))
                for bq_i in T.serial(block_Q):
                    cu_k_e_max = T.max(cu_k_e_max, T.min(CuSeqLenKE[seq_len_i + bq_i], seq_len_kv))

                T.copy(IndexQ[b_i, seq_len_i * heads, 0], index_q_shared)
                T.copy(Weights[seq_len_i, 0], weights)

                for nbn_i in T.Pipelined(
                    T.ceildiv(cu_k_e_max - cu_k_s_min, block_N), num_stages=num_stages
                ):
                    if kv_group > 1:
                        T.copy(IndexK[b_i, cu_k_s_min + nbn_i * block_N, 0, 0], index_k_shared)
                    T.copy(
                        IndexKScale[b_i, cu_k_s_min + nbn_i * block_N, 0], index_k_scale_fragment
                    )

                    if kv_group == 1:
                        T.copy(
                            IndexK[
                                b_i,
                                cu_k_s_min + nbn_i * block_N : cu_k_s_min + (nbn_i + 1) * block_N,
                                0,
                                0:index_dim,
                            ],
                            index_k_group_shared,
                        )
                        T.gemm(
                            index_k_group_shared,
                            index_q_shared,
                            s,
                            transpose_B=True,
                            clear_accum=True,
                            policy=T.GemmWarpPolicy.FullCol,
                        )
                    else:
                        for g in T.Serial(kv_group):
                            for bn_i, d_i in T.Parallel(block_N, index_dim):
                                index_k_group_shared[bn_i, d_i] = index_k_shared[bn_i, g, d_i]  #
                            for bq_i, h_i, d_i in T.Parallel(block_Q, heads_per_group, index_dim):
                                index_q_group_shared[bq_i * heads_per_group + h_i, d_i] = (
                                    index_q_shared[bq_i * heads + g * heads_per_group + h_i, d_i]
                                )
                            T.gemm(
                                index_k_group_shared,
                                index_q_group_shared,
                                s_tmp,
                                transpose_B=True,
                                clear_accum=True,
                                policy=T.GemmWarpPolicy.FullCol,
                            )
                            for bn_i, bq_i, h_i in T.Parallel(block_N, block_Q, heads_per_group):
                                s_reshaped[bn_i, bq_i, h_i, g] = s_tmp[
                                    bn_i, bq_i * heads_per_group + h_i
                                ]

                    for bn_i, bq_i, h_i, g in T.Parallel(
                        block_N, block_Q, heads_per_group, kv_group
                    ):
                        score = s_reshaped[bn_i, bq_i, h_i, g]
                        key_scale = index_k_scale_fragment[bn_i, g]
                        signed_score = (
                            T.if_then_else(key_scale < 0, -score, score)
                            if check_scale_sign
                            else score
                        )
                        scale = T.abs(key_scale) if check_scale_sign else key_scale
                        s_reshaped[bn_i, bq_i, h_i, g] = (
                            T.max(signed_score, 0) * weights[bq_i, g * heads_per_group + h_i]
                        ) * scale

                    T.reduce_sum(s_reshaped, logits, dim=-2, clear=True)

                    for bq_i, bn_i, g in T.Parallel(block_Q, block_N, kv_group):
                        Logits[b_i, seq_len_i + bq_i, cu_k_s_min + nbn_i * block_N + bn_i, g] = (
                            logits[bn_i, bq_i, g]
                        )

        return _fp8_lightning_indexer_main

    return _fp8_lightning_indexer_func


@target_cache(maxsize=32)
@tilelang.jit
def _clean_logits_(
    threads: int = 512,
):
    batch = T.dynamic("batch")
    seq_len = T.dynamic("seq_len")
    seq_len_kv = T.dynamic("seq_len_kv")
    kv_group = T.dynamic("kv_group")

    dtype = T.float
    indices_dtype = T.int32

    @T.prim_func
    def clean_logits_kernel(
        Logits: T.Tensor([batch, seq_len, seq_len_kv, kv_group], dtype),  # type: ignore
        CuSeqLenKS: T.Tensor([seq_len], indices_dtype),  # type: ignore
        CuSeqLenKE: T.Tensor([seq_len], indices_dtype),  # type: ignore
    ):
        with T.Kernel(seq_len, batch, threads=threads) as (bx, by):
            tx = T.get_thread_binding()
            cu_k_s = T.max(T.min(CuSeqLenKS[bx], seq_len_kv), 0)
            cu_k_e = T.max(T.min(CuSeqLenKE[bx], seq_len_kv), cu_k_s)

            for n_i in T.serial(T.ceildiv(cu_k_s, threads)):
                idx = n_i * threads + tx
                if idx < cu_k_s:
                    for g in T.serial(kv_group):
                        Logits[by, bx, idx, g] = -T.infinity(dtype)
            for n_i in T.serial(T.ceildiv(seq_len_kv - cu_k_e, threads)):
                idx = cu_k_e + n_i * threads + tx
                if idx < seq_len_kv:
                    for g in T.serial(kv_group):
                        Logits[by, bx, idx, g] = -T.infinity(dtype)

    return clean_logits_kernel


class FP8LightningIndexerKernel(Kernel, FP8LightningIndexerFwdInterface):
    """FP8 lightning indexer: per-query logits over an fp8-quantized index cache.

    The index tensors are ``float8_e4m3fn``; the weights, scales and logits are ``float32``.
    """

    supported_archs: list[int] = [89, 90]
    # (block_Q, num_stages) a block takes by default, widest first. The last holds one key tile,
    # the least shared memory among these tilings.
    _TILINGS = ((4, 2), (2, 2), (1, 0))
    _BLOCK_N = 64
    _THREADS = 128

    @classmethod
    def refusal(cls, call: FP8LightningIndexerCall) -> str | None:
        """Why the call cannot fit the device's shared memory at one query a block, or ``None``."""
        if not call.smem_budget:
            return super().refusal(call)
        need = cls._default_shared_bytes(
            *cls._TILINGS[-1], call.heads, call.index_dim, call.kv_group
        )
        if need <= call.smem_budget:
            return super().refusal(call)
        return (
            f"needs {need} bytes of shared memory per block at {call.heads} heads of dim "
            f"{call.index_dim} in {call.kv_group} groups; the device gives {call.smem_budget}"
        )

    @staticmethod
    def _shared_bytes(
        block_q: int,
        block_n: int,
        stages: int,
        threads: int,
        heads: int,
        index_dim: int,
        kv_group: int,
    ) -> int:
        """Shared memory of a program, a byte an element: the block's queries, a key tile a
        pipeline stage (one tile unpipelined), with several groups one group's keys and
        queries, and a reduction workspace of 4 bytes a thread."""
        tiles = block_q * heads * index_dim + max(stages, 1) * block_n * kv_group * index_dim
        if kv_group > 1:
            tiles += block_n * index_dim + block_q * (heads // kv_group) * index_dim
        return tiles + 4 * threads

    @classmethod
    def _default_shared_bytes(
        cls, block_q: int, stages: int, heads: int, index_dim: int, kv_group: int
    ) -> int:
        """Shared memory of the default program at one of ``_TILINGS``."""
        return cls._shared_bytes(
            block_q, cls._BLOCK_N, stages, cls._THREADS, heads, index_dim, kv_group
        )

    def __init__(self, call: FP8LightningIndexerCall):
        super().__init__(device_index=call.device_index)
        self.dtype = torch.float8_e4m3fn
        self.batch = call.batch
        self.seq_len = call.seq_len
        self.heads = call.heads
        self.index_dim = call.index_dim
        self.seq_len_kv = call.seq_len_kv
        self.kv_group = call.kv_group
        self.clean_logits = call.clean_logits

        self.kernel = _fp8_lightning_indexer_kernel(
            self.batch, self.heads, self.index_dim, self.kv_group, call.check_scale_sign
        )

        self.init_config()

    @property
    def default_config(self) -> dict:
        return self._default_config_for(
            self.build_target.smem_budget,
            self.heads,
            self.index_dim,
            self.kv_group,
        )

    @classmethod
    def _default_config_for(cls, budget: int, heads: int, index_dim: int, kv_group: int) -> dict:
        """The config this kernel builds at *budget* bytes of shared memory per block."""
        block_q, stages = next(
            (
                tiling
                for tiling in cls._TILINGS
                if cls._default_shared_bytes(*tiling, heads, index_dim, kv_group) <= budget
            ),
            cls._TILINGS[-1],
        )
        return {
            "block_N": cls._BLOCK_N,
            "num_stages": stages,
            "threads": cls._THREADS,
            "block_Q": block_q,
        }

    @property
    def autotune_configs(self) -> list[dict]:
        budget = self.build_target.smem_budget
        return [
            {"block_N": n, "num_stages": st, "threads": t, "block_Q": q}
            for n, st, t, q in itertools.product((32, 64, 128), (0, 1, 2), (128, 256), (1, 2, 4))
            if self._shared_bytes(q, n, st, t, self.heads, self.index_dim, self.kv_group) <= budget
        ]

    def forward(
        self,
        IndexQ: torch.Tensor,  # type: ignore
        IndexK: torch.Tensor,  # type: ignore
        IndexKScale: torch.Tensor,  # type: ignore
        Weights: torch.Tensor,  # type: ignore
        CuSeqLenKS: torch.Tensor,  # type: ignore
        CuSeqLenKE: torch.Tensor,  # type: ignore
    ) -> torch.Tensor:
        Logits = torch.empty(
            [self.batch, self.seq_len, self.seq_len_kv, self.kv_group],
            device=IndexQ.device,
            dtype=torch.float32,
        )
        main, clean = self.program(self._compile)
        main(
            IndexQ.view(self.batch, self.seq_len * self.heads, self.index_dim),
            IndexK,
            IndexKScale,
            Logits,
            Weights,
            CuSeqLenKS,
            CuSeqLenKE,
        )
        if clean is not None:
            clean(Logits, CuSeqLenKS, CuSeqLenKE)
        return Logits

    def _compile(self, cfg: dict):
        """The indexer program compiled from *cfg* and, when logits are cleaned, the pass that
        writes -inf outside each query's window."""
        main = self.kernel(cfg["block_N"], cfg["num_stages"], cfg["threads"], cfg["block_Q"])
        clean = (
            CompiledProgram(_clean_logits_(threads=cfg["threads"])) if self.clean_logits else None
        )
        return CompiledProgram(main), clean

    @property
    def autotune_supply_prog(self):
        # TileLang passes the candidate's JIT parameters, which the inputs do not depend on.
        def supply_prog(*args, **kwargs) -> tuple[torch.Tensor, ...]:
            batch, seq_len, heads, index_dim = self.batch, self.seq_len, self.heads, self.index_dim
            seq_len_kv = self.seq_len_kv
            accum_dtype = torch.float32
            index_dtype = torch.int32
            fp8_dtype = torch.float8_e4m3fn  # IndexQ/IndexK are fp8 in the kernel signature
            # torch.randn does not support fp8 dtypes, so generate in fp16 then cast.
            IndexQ = torch.randn(
                batch, seq_len * heads, index_dim, device="cuda", dtype=torch.float16
            ).to(fp8_dtype)
            IndexK = torch.randn(
                batch, seq_len_kv, self.kv_group, index_dim, device="cuda", dtype=torch.float16
            ).to(fp8_dtype)
            IndexKScale = torch.randn(
                batch, seq_len_kv, self.kv_group, device="cuda", dtype=accum_dtype
            )
            Logits = torch.empty(
                batch, seq_len, seq_len_kv, self.kv_group, device="cuda", dtype=accum_dtype
            )
            Weights = torch.randn(seq_len, heads, device="cuda", dtype=accum_dtype)
            CuSeqLenKS = torch.zeros(seq_len, device="cuda", dtype=index_dtype)
            CuSeqLenKE = torch.full(
                (seq_len,), fill_value=seq_len_kv, device="cuda", dtype=index_dtype
            )

            return IndexQ, IndexK, IndexKScale, Logits, Weights, CuSeqLenKS, CuSeqLenKE

        return supply_prog

    def autotune(self, warmup=10, rep=10):
        super().autotune(warmup=warmup, rep=rep)


@target_cache(maxsize=32)
@tilelang.jit(
    pass_configs={
        # The roles synchronize by mbarriers; an inserted CTA-wide barrier between the serving
        # warpgroup's loop and the consumers' would deadlock them.
        tilelang.PassConfigKey.TL_DISABLE_THREAD_STORAGE_SYNC: True,
        # Every global load outside TMA reads a query row below seq_len by its clamp, and not
        # below 0 since each CTA's query block is below q_blocks. TileLang's own check, unable
        # to bound that block, puts each window and weight load behind its own branch, which
        # serializes the window loads before the CTA barrier.
        tilelang.PassConfigKey.TL_DISABLE_SAFE_MEMORY_ACCESS: True,
    },
    compile_flags=list(CUDA_COMPILE_FLAGS),
)
def _fp8_lightning_indexer_ws_kernel(
    batch,
    heads,
    index_dim,
    block_q,
    splits,
    clean_logits,
    prefetch_q,
    mixed=False,
    check_scale_sign=True,
):
    """Warp-specialized logits over 64-key tiles.

    ``mixed`` builds the one-batch-row launch that runs some query blocks whole and splits the
    rest: the launch arguments ``whole``, ``shift`` and ``per`` give its CTA mapping. Without
    it the launch arguments go unread.
    """
    dtype = T.float8_e4m3fn
    accum = T.float32
    rows = block_q * heads  # the WGMMA's N
    block_n = 64  # one m64 WGMMA a tile
    stages = 4  # two tiles in flight a consumer
    fill_n = 256  # the widest TMA box
    serving_regs = 24  # the serving warpgroup only issues TMA
    # setmaxnreg moves registers within the CTA's launch allocation: what the serving
    # warpgroup gives back goes to the two consumer warpgroups, in steps of 8.
    step = SETMAXNREG_GRANULARITY
    launch_regs = SM90_REGISTERS // 384 // step * step
    consumer_regs = (launch_regs + (launch_regs - serving_regs) // 2) // step * step
    seq_len = T.dynamic("seq_len")
    seq_len_kv = T.dynamic("seq_len_kv")

    @T.macro
    def consumer(
        wg,
        Logits,
        Weights,
        Qs,
        Ks,
        Ss,
        Win,
        q_full,
        k_full,
        k_free,
        b,
        s0,
        c0,
        count,
        in_lo,
        in_hi,
        tx,
    ):
        """Score tiles wg, wg + 2, ... of this CTA's computed range and store them."""
        T.set_max_nreg(consumer_regs, 1)
        # The m64n``rows`` WGMMA accumulator: element 4 j + 2 h + i of thread t is key row
        # 16 (t / 32) + (t % 32) / 4 + 8 h, query-head column 8 j + 2 (t % 4) + i.
        acc = T.alloc_local([rows // 2], accum)
        # Half the head weight of each accumulator column this thread holds, at 2 j + i. The
        # kernel builds without fast math, so a normal weight's subnormal half is kept.
        wt = T.alloc_local([rows // 4], accum)
        # A thread holding fewer than 16 sums splits each over two FMA chains, so at least
        # 16 FFMA chains run at once.
        chains = 2 if block_q < 8 else 1
        sums = T.alloc_local([2 * block_q * chains], accum)
        half = T.alloc_local([block_q], accum)
        logit = T.alloc_local([block_q // 2], accum)
        t = tx % 128
        for j in T.unroll(rows // 8):
            for i in T.unroll(2):
                col = 8 * j + 2 * (t % 4) + i
                query = T.min(s0 + col // heads, seq_len - 1)
                wt[2 * j + i] = Weights[query, col % heads] * 0.5
        # The offset of this thread's first stored logit at the walk's first key: query
        # (t % 4) / 2 at tile row 16 (t / 32) + (t % 32) / 4 + 8 (t % 2); a tile adds its first
        # key, each next stored logit two queries.
        row = 16 * (t // 32) + (t % 32) // 4 + 8 * (t % 2)
        off = T.alloc_var("int64", init=T.Cast("int64", s0 + (t % 4) // 2) * seq_len_kv + row)
        out = T.make_tensor_from_addr(
            T.access_ptr(Logits[b, 0, 0], "w"), (seq_len * seq_len_kv,), accum
        )
        # Ks and Qs tiles are K-major with an ``index_dim``-byte swizzle: 128B is layout 1,
        # 64B layout 2; 8 rows lie ``index_dim * 8`` bytes apart.
        swizzle = 1 if index_dim == 128 else 2
        if count > 0:
            T.mbarrier_wait_parity(q_full[0], 0)
        mine = T.ceildiv(count - wg, 2)
        # Unrolled by the two stages this warpgroup owns, so each one's addresses are constants.
        for jj2 in T.serial(T.ceildiv(mine, 2)):
            for u in T.unroll(2):
                jj = 2 * jj2 + u
                if jj < mine:
                    stage = wg + 2 * u
                    T.mbarrier_wait_parity(k_full[stage], jj2 % 2)
                    with T.sblock("score"):
                        T.reads()
                        T.writes()
                        T.sblock_attr({"lexical_alloc_scope": 1})
                        desc_k = T.alloc_wgmma_desc()
                        desc_q = T.alloc_wgmma_desc()
                        T.initialize_wgmma_descriptor(
                            desc_k,
                            T.access_ptr(Ks[stage, 0, 0], "r", extent=block_n * index_dim),
                            swizzle,
                            1,
                            index_dim // 2,
                        )
                        T.initialize_wgmma_descriptor(
                            desc_q, T.access_ptr(Qs, "r"), swizzle, 1, index_dim // 2
                        )
                        T.warpgroup_fence_operand(acc, num_regs=rows // 2)
                        T.warpgroup_arrive()
                        for ki in T.unroll(index_dim // 32):
                            T.ptx_wgmma_ss(
                                accum,
                                f"m64n{rows}k32",
                                True,
                                True,
                                "e4m3",
                                "e4m3",
                                "fp32",
                                desc_k.data,
                                ki * 2,
                                desc_q.data,
                                ki * 2,
                                acc.data,
                                0,
                                T.Select(ki > 0, 1, 0),
                                1,
                                1,
                            )
                        T.warpgroup_commit_batch()
                        T.warpgroup_fence_operand(acc, num_regs=rows // 2)
                    # The signs of this thread's two key rows, read while the WGMMA runs: the
                    # head sums start on the accumulator as soon as it lands.
                    sgn0 = T.alloc_var(accum, init=1.0)
                    sgn1 = T.alloc_var(accum, init=1.0)
                    if check_scale_sign:
                        row0 = row - 8 * (t % 2)  # the thread's rows: row0 and row0 + 8
                        sgn0 = T.if_then_else(Ss[stage, row0] < 0, -1.0, 1.0)
                        sgn1 = T.if_then_else(Ss[stage, row0 + 8] < 0, -1.0, 1.0)
                    k0 = T.alloc_var("int32", init=(c0 + wg + 2 * jj) * block_n)
                    interior = T.alloc_var("bool", init=k0 >= in_lo and k0 + block_n <= in_hi)
                    T.wait_wgmma(0)
                    # The tile's last read of the stage is the scale of this thread's row: the
                    # stage goes back to the producer before the epilogue.
                    key_scale = T.alloc_var(accum, init=Ss[stage, row])
                    T.mbarrier_arrive(k_free[stage])
                    # A logit is the head sum of relu(score * key_scale) * weight. With sgn the
                    # sign of the key scale, that is key_scale times the head sum of
                    # (score + sgn |score|) * weight / 2; sum 2 q + h is query q at row half h.
                    for q in T.unroll(block_q):
                        for h in T.unroll(2):
                            sgn = T.if_then_else(h == 0, sgn0, sgn1)
                            for c in T.unroll(chains):
                                sums[(2 * q + h) * chains + c] = 0.0
                            for jq in T.unroll(heads // 8):
                                for i in T.unroll(2):
                                    j = q * (heads // 8) + jq
                                    x = acc[4 * j + 2 * h + i]
                                    s = (2 * q + h) * chains + i % chains
                                    sums[s] = (T.abs(x) * sgn + x) * wt[2 * j + i] + sums[s]
                            if chains == 2:
                                sums[2 * (2 * q + h)] += sums[2 * (2 * q + h) + 1]
                    # The four lanes that share a row reduce-scatter its sums over lane bits 1
                    # then 0: sum 4 m + t % 4, query 2 m + (t % 4) / 2 at row half t % 2, stays
                    # with lane t.
                    up = t % 4 >= 2
                    for m in T.unroll(block_q // 2):
                        for p in T.unroll(2):
                            lo_v = sums[(4 * m + p) * chains]
                            up_v = sums[(4 * m + 2 + p) * chains]
                            half[2 * m + p] = T.if_then_else(up, up_v, lo_v) + T.shfl_xor(
                                T.if_then_else(up, lo_v, up_v), 2
                            )
                    odd = t % 2 == 1
                    for m in T.unroll(block_q // 2):
                        logit[m] = key_scale * (
                            T.if_then_else(odd, half[2 * m + 1], half[2 * m])
                            + T.shfl_xor(T.if_then_else(odd, half[2 * m], half[2 * m + 1]), 1)
                        )
                    # Logit m is query 2 m + (t % 4) / 2 at row ``row``, two queries past the
                    # previous one. A row past seq_len gets an address but no store.
                    if interior:
                        for m in T.unroll(block_q // 2):
                            out[off + k0 + T.Cast("int64", 2 * m) * seq_len_kv] = logit[m]
                    else:
                        for m in T.unroll(block_q // 2):
                            q = 2 * m + (t % 4) // 2
                            key = k0 + row
                            if key < seq_len_kv and s0 + q < seq_len:
                                out[off + k0 + T.Cast("int64", 2 * m) * seq_len_kv] = (
                                    T.if_then_else(
                                        key < Win[0, q] or key >= Win[1, q],
                                        -T.infinity(accum),
                                        logit[m],
                                    )
                                    if clean_logits
                                    else logit[m]
                                )

    @T.prim_func
    def main(
        IndexQ: T.Tensor([batch, seq_len * heads, index_dim], dtype),  # type: ignore
        IndexK: T.Tensor([batch, seq_len_kv, index_dim], dtype),  # type: ignore
        IndexKScale: T.Tensor([batch, seq_len_kv], accum),  # type: ignore
        Logits: T.Tensor([batch, seq_len, seq_len_kv], accum),  # type: ignore
        Weights: T.Tensor([seq_len, heads], accum),  # type: ignore
        CuSeqLenKS: T.Tensor([seq_len], "int32"),  # type: ignore
        CuSeqLenKE: T.Tensor([seq_len], "int32"),  # type: ignore
        whole: T.int32,
        shift: T.int32,
        per: T.int32,
    ):
        q_blocks = T.ceildiv(seq_len, block_q)
        grid = whole + T.shift_left(q_blocks - whole, shift) if mixed else q_blocks * splits
        with T.Kernel(grid, batch, threads=384) as (bx, b):
            tiles = T.ceildiv(seq_len_kv, block_n)
            if mixed:
                # Query blocks below `whole` run on one CTA each and own every key tile; each
                # later one splits its tiles over 2^shift CTAs, `per` a CTA. A power-of-two
                # split keeps division off the prologue.
                qi = T.alloc_var("int32", init=bx)
                t0 = T.alloc_var("int32", init=0)
                t1 = T.alloc_var("int32", init=tiles)
                if bx >= whole:
                    qi = whole + T.shift_right(bx - whole, shift)
                    t0 = T.min(T.bitwise_and(bx - whole, T.shift_left(1, shift) - 1) * per, tiles)
                    t1 = T.min(t0 + per, tiles)
            else:
                qi = bx // splits
                sp = bx % splits
            # The longest windows start first: a causal window grows with its query.
            qb = q_blocks - 1 - qi
            s0 = qb * block_q
            Qs = T.alloc_shared([rows, index_dim], dtype)
            Ks = T.alloc_shared([stages, block_n, index_dim], dtype)
            Ss = T.alloc_shared([stages, block_n], accum)
            Neg = T.alloc_shared([block_q, fill_n], accum)
            NegN = T.alloc_shared([block_q, block_n], accum)
            Win = T.alloc_shared([2, block_q], "int32")
            T.annotate_layout({Qs: make_swizzled_layout(Qs), Ks: make_swizzled_layout(Ks)})
            q_full = T.alloc_barrier([32])
            k_full = T.alloc_barrier([32] * stages)
            k_free = T.alloc_barrier([128] * stages)
            tx = T.get_thread_binding()
            if prefetch_q or mixed:  # noqa: SIM102
                if tx >= 256 and tx < 288:
                    T.tma_copy(IndexQ[b, s0 * heads : s0 * heads + rows, :], Qs, barrier=q_full[0])
                    T.mbarrier_arrive(q_full[0])
            if tx < block_q:
                # A row past seq_len has an empty window.
                s = T.min(s0 + tx, seq_len - 1)
                lo = T.max(T.min(CuSeqLenKS[s], seq_len_kv), 0)
                hi = T.max(T.min(CuSeqLenKE[s], seq_len_kv), lo)
                Win[0, tx] = T.if_then_else(s0 + tx < seq_len, lo, seq_len_kv)
                Win[1, tx] = T.if_then_else(s0 + tx < seq_len, hi, 0)
            T.sync_threads()
            mark_role_branches()
            lo_b = T.alloc_var("int32", init=seq_len_kv)
            hi_b = T.alloc_var("int32", init=0)
            # [in_lo, in_hi): keys inside every row's window, empty when a row is past seq_len.
            in_lo = T.alloc_var("int32", init=0)
            in_hi = T.alloc_var("int32", init=seq_len_kv)
            for q in T.unroll(block_q):
                lo_b = T.min(lo_b, Win[0, q])
                hi_b = T.max(hi_b, Win[1, q])
                in_lo = T.max(in_lo, Win[0, q])
                in_hi = T.min(in_hi, Win[1, q])
            if not clean_logits:
                # Without -inf, only the tensor's own end bounds a store.
                in_lo = 0
                in_hi = T.if_then_else(s0 + block_q <= seq_len, seq_len_kv, 0)
            if not mixed:
                # Split sp owns key tiles [t0, t1); it scores [c0, c0 + count) and fills the
                # rest. Variables, not expressions: inlined into every index and guard, the
                # expressions cost layout inference minutes of proofs.
                share = T.ceildiv(tiles, splits)
                t0 = T.alloc_var("int32", init=T.min(sp * share, tiles))
                t1 = T.alloc_var("int32", init=T.min(t0 + share, tiles))
            c0 = T.alloc_var("int32", init=T.max(t0, lo_b // block_n))
            count = T.alloc_var("int32", init=0)
            if lo_b < hi_b:
                count = T.max(T.min(t1, T.ceildiv(hi_b, block_n)) - c0, 0)
            if count == 0:
                c0 = t1
            if tx >= 256:
                T.set_max_nreg(serving_regs, 0)
                p = tx - 256
                if p < 32:
                    if prefetch_q or mixed:
                        if count == 0:
                            # A pending TMA load must complete before CTA exit.
                            T.mbarrier_wait_parity(q_full[0], 0)
                    elif count > 0:
                        T.tma_copy(
                            IndexQ[b, s0 * heads : s0 * heads + rows, :], Qs, barrier=q_full[0]
                        )
                        T.mbarrier_arrive(q_full[0])
                    for j in T.serial(count):
                        stage = j % stages
                        k0 = (c0 + j) * block_n
                        T.mbarrier_wait_parity(k_free[stage], ((j // stages) % 2) ^ 1)
                        T.tma_copy(
                            IndexK[b, k0 : k0 + block_n, :],
                            Ks[stage, :, :],
                            barrier=k_full[stage],
                        )
                        T.tma_copy(
                            IndexKScale[b, k0 : k0 + block_n],
                            Ss[stage, :],
                            barrier=k_full[stage],
                        )
                        T.mbarrier_arrive(k_full[stage])
                elif clean_logits:
                    # Keys outside every window: TMA stores from an -inf tile, clipped at
                    # seq_len and seq_len_kv.
                    for i, k in T.Parallel(block_q, fill_n):
                        Neg[i, k] = -T.infinity(accum)
                    for i, k in T.Parallel(block_q, block_n):
                        NegN[i, k] = -T.infinity(accum)
                    T.fence_proxy_async()
                    T.sync_threads(1, 96)
                    if p == 32:
                        for part in T.unroll(2):
                            k_lo = T.if_then_else(part == 0, t0, c0 + count) * block_n
                            k_hi = T.if_then_else(part == 0, c0, t1) * block_n
                            wide = (k_hi - k_lo) // fill_n
                            for f in T.serial(wide):
                                k = k_lo + f * fill_n
                                T.tma_copy(Neg, Logits[b, s0 : s0 + block_q, k : k + fill_n])
                            for f in T.serial((k_hi - k_lo - wide * fill_n) // block_n):
                                k = k_lo + wide * fill_n + f * block_n
                                T.tma_copy(
                                    NegN,
                                    Logits[b, s0 : s0 + block_q, k : k + block_n],
                                )
                        T.tma_store_wait()
            with T.ws(0):
                consumer(
                    0,
                    Logits,
                    Weights,
                    Qs,
                    Ks,
                    Ss,
                    Win,
                    q_full,
                    k_full,
                    k_free,
                    b,
                    s0,
                    c0,
                    count,
                    in_lo,
                    in_hi,
                    tx,
                )
            with T.ws(1):
                consumer(
                    1,
                    Logits,
                    Weights,
                    Qs,
                    Ks,
                    Ss,
                    Win,
                    q_full,
                    k_full,
                    k_free,
                    b,
                    s0,
                    c0,
                    count,
                    in_lo,
                    in_hi,
                    tx,
                )

    return main


class FP8LightningIndexerWSKernel(Kernel, FP8LightningIndexerFwdInterface):
    """SM90 warp-specialized lightning indexer over one key group.

    A CTA holds 256 query-head rows, ``256 // heads`` queries. When the query blocks fall short
    of the multiprocessors, each block's keys split over CTAs.
    """

    supported_archs: list[int] = [90]
    preferred_over = frozenset({"fp8_lightning_indexer_kernel"})
    _ROWS = 256  # query-head rows a CTA holds: the WGMMA's N

    @classmethod
    def refusal(cls, call: FP8LightningIndexerCall) -> str | None:
        """Why *call* is outside this implementation's region, or ``None`` when it is inside."""
        if call.kv_group != 1:
            return "scores one key group"
        if call.heads % 8 or cls._ROWS % call.heads or (cls._ROWS // call.heads) % 2:
            return "requires heads a multiple of 8 dividing 128"
        if call.index_dim not in (64, 128):
            return "requires index dimension 64 or 128"
        if call.seq_len_kv % 4:
            return "requires seq_len_kv a multiple of 4, the TMA stride of a logit row"
        return super().refusal(call)

    @classmethod
    def splits_for(cls, call: FP8LightningIndexerCall) -> int:
        """CTAs a query block's keys split over: one while the blocks fill the multiprocessors,
        else enough to fill them, with at least two tiles a CTA. A split costs a CTA its own
        q load and prologue, which costs more than idle multiprocessors past one block
        each."""
        q_blocks = -(-call.seq_len // (cls._ROWS // call.heads))
        if q_blocks >= call.sm_count:
            return 1
        tiles = -(-call.seq_len_kv // 64)  # the kernel's 64-key tiles
        return max(1, min(-(-call.sm_count // q_blocks), tiles // 2))

    @classmethod
    def partial_wave_for(cls, call: FP8LightningIndexerCall) -> tuple[int, int] | None:
        """``(whole, pieces)`` when the call's query blocks leave a partial last wave on one
        batch row: the first ``whole`` blocks run on one CTA each and every later one splits its
        key tiles over ``pieces`` CTAs, a power of two. A piece costs a CTA prologue, so blocks
        split only at 512 key tiles or more, into at most 16 pieces of at least 64 tiles.
        ``None`` keeps every block whole."""
        q_blocks = -(-call.seq_len // (cls._ROWS // call.heads))
        tiles = -(-call.seq_len_kv // 64)  # the kernel's 64-key tiles
        if call.batch != 1 or q_blocks < call.sm_count or tiles < 512:
            return None
        partial = q_blocks % call.sm_count
        if not partial:
            return None
        return q_blocks - partial, min(16, 1 << ((tiles // 64).bit_length() - 1))

    @classmethod
    def entry_for(cls, call: FP8LightningIndexerCall) -> Entry:
        splits = cls.splits_for(call)
        partial_wave = cls.partial_wave_for(call)
        index = call.device_index
        return (call, splits, partial_wave, index), lambda: cls(call, splits, partial_wave)

    def __init__(
        self,
        call: FP8LightningIndexerCall,
        splits: int = 1,
        partial_wave: tuple[int, int] | None = None,
    ) -> None:
        super().__init__(device_index=call.device_index)
        self.dtype = torch.float8_e4m3fn
        self.batch = call.batch
        self.seq_len = call.seq_len
        self.heads = call.heads
        self.index_dim = call.index_dim
        self.seq_len_kv = call.seq_len_kv
        self.clean_logits = call.clean_logits
        if partial_wave is None:
            self.launch_args = (0, 0, 0)  # unread
        else:
            whole, pieces = partial_wave
            tiles = -(-call.seq_len_kv // 64)
            self.launch_args = (whole, pieces.bit_length() - 1, -(-tiles // pieces))
        self.splits = splits
        self.partial_wave = partial_wave
        self.check_scale_sign = call.check_scale_sign
        self.program(self._compile)

    def _compile(self, cfg: dict):
        """The program ``forward`` launches; it reads no configuration."""
        self.kernel = kernel = _fp8_lightning_indexer_ws_kernel(
            self.batch,
            self.heads,
            self.index_dim,
            self._ROWS // self.heads,
            self.splits,
            self.clean_logits,
            prefetch_q=self.seq_len_kv <= 4096 * self.splits,
            mixed=self.partial_wave is not None,
            check_scale_sign=self.check_scale_sign,
        )
        return kernel

    def forward(
        self,
        IndexQ: torch.Tensor,
        IndexK: torch.Tensor,
        IndexKScale: torch.Tensor,
        Weights: torch.Tensor,
        CuSeqLenKS: torch.Tensor,
        CuSeqLenKE: torch.Tensor,
    ) -> torch.Tensor:
        batch, seq_len, heads, index_dim = IndexQ.shape
        seq_len_kv = IndexK.shape[1]
        logits = torch.empty(
            [batch, seq_len, seq_len_kv, 1], device=IndexQ.device, dtype=torch.float32
        )
        self.program(self._compile)(
            IndexQ.view(batch, seq_len * heads, index_dim),
            IndexK.view(batch, seq_len_kv, index_dim),
            IndexKScale.view(batch, seq_len_kv),
            logits.view(batch, seq_len, seq_len_kv),
            Weights,
            CuSeqLenKS,
            CuSeqLenKE,
            *self.launch_args,
        )
        return logits

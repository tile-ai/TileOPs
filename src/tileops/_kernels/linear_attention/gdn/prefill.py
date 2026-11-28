"""Dense Gated DeltaNet (GDN) inference prefill, equal-length or packed."""

import collections
import math
from typing import Any

import tilelang
import torch

from tileops._kernels.build_target import target_cache
from tileops._kernels.constants import VECTOR_ACCESS_BYTES
from tileops._kernels.kernel_base import CompiledProgram, Entry, Kernel
from tileops._kernels.linear_attention.call_spec import (
    GDNCall,
    GDNFwdInterface,
    head_count_refusal,
)
from tileops._kernels.linear_attention.chunk_plan import CHUNK_SIZE
from tileops._kernels.linear_attention.gdn.prefill_forward import (
    forward_value_tile,
    fused_gdr_fwd,
    fused_gdr_fwd_program,
)
from tileops._kernels.linear_attention.gdn.prefill_fused import (
    FUSED_PREFILL_DIM,
    chunk_products_program,
    fused_gdr_prefill,
    fused_gdr_prefill_program,
)
from tileops._kernels.linear_attention.gdn.prefill_prepare import (
    correct_initial_states,
    correct_initial_states_program,
    fused_gdr_h,
    fused_gdr_h_program,
    get_warmup_chunks,
    prefill_blocksolve_A_bthd,
    prefill_blocksolve_A_bthd_tl,
    prefill_chunk_local_cumsum_bthd_tl,
    prefill_solve_warpgroup,
    prefill_solve_warpgroup_tl,
    warmup_chunks_program,
)

__all__ = ["GDNDensePrefillFwdKernel"]


def _token_rows(tensor: torch.Tensor) -> torch.Tensor:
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


def _token_stride(tensor: torch.Tensor) -> int | None:
    """The elements between two tokens of *tensor*, ``(1, tokens, *row)``, or ``None`` where
    they lie back to back."""
    row = tensor[0, 0].numel()
    return None if tensor.stride(1) == row else tensor.stride(1)


class GDNDensePrefillFwdKernel(Kernel, GDNFwdInterface):
    """SM90 BTHD inference prefill: the one-kernel prefill, the chunk-products pass and the
    walk over half heads it feeds, or the block solve and the partitioned walk. ``q``,
    ``k``, ``v``, ``g`` and ``beta`` are read in place when each token's row is packed and
    their tokens lie a whole number of 16-byte vectors apart and at least a row."""

    supported_archs = [90]

    @classmethod
    def refusal(cls, call: GDNCall) -> str | None:
        """Why this kernel does not serve *call*, or ``None`` when it does.

        Prefill in chunks of 64 tokens over a 64- or 128-wide square state, equal-length or
        packed, with a row that is not a whole chunk, with grouped value heads, with the
        state key-major or value-major, in batch order or in the slots of a state pool, and
        with the Q/K normalization, the gate and the beta transform taken in kernel.
        """
        if call.rollback:
            return "keeps one state a sequence; num_accepted_tokens is not served"
        heads = head_count_refusal(call.heads, call.value_heads)
        if heads is not None:
            return heads
        if call.dim_k != call.dim_v or call.dim_k not in (64, 128):
            return "does not support K and V other than matching 64 or 128"
        if call.seq_len < 1 or (call.seq_len == 1 and not call.varlen):
            return "serves prefill, which is more than one token per sequence"
        return super().refusal(call)

    @classmethod
    def entry_for(cls, call: GDNCall) -> Entry:
        index = call.device_index
        arguments = dict(
            batch=call.batch,
            heads=call.heads,
            value_heads=call.value_heads,
            seq_len=call.seq_len,
            num_sequences=call.num_sequences,
            varlen=call.varlen,
            dim=call.dim_k,
            scale=call.scale,
            dtype=call.dtype,
            state_v_first=call.state_v_first,
            l2norm=call.l2norm,
            gate_in_kernel=call.gate_in_kernel,
            beta_sigmoid=call.beta_sigmoid,
            allow_neg_eigval=call.allow_neg_eigval,
            pooled=call.pooled,
            device_index=index,
        )
        return tuple(sorted(arguments.items(), key=lambda item: item[0])), lambda: cls(**arguments)

    def __init__(
        self,
        batch: int,
        heads: int,
        value_heads: int,
        seq_len: int,
        num_sequences: int,
        varlen: bool,
        dim: int,
        scale: float,
        dtype: torch.dtype,
        state_v_first: bool = False,
        l2norm: bool = False,
        gate_in_kernel: bool = False,
        beta_sigmoid: bool = False,
        allow_neg_eigval: bool = False,
        pooled: bool = False,
        *,
        device_index: int | None = None,
    ) -> None:
        super().__init__(device_index=device_index)
        self.batch = batch
        self.heads = heads
        self.value_heads = value_heads
        self.seq_len = seq_len
        self.num_sequences = num_sequences
        # A packed call reads the caller's int64 offsets and an equal-length one the
        # int32 offsets this kernel builds, so the two compile different programs.
        self.varlen = varlen
        self.dim = dim
        self.scale = scale
        self.dtype = dtype
        # The layout decides which axis the recurrence accumulates along, so it belongs to
        # the build identity.
        self.state_v_first = state_v_first
        # Each transform the op left to the kernel changes what every stage is built to
        # read, so all four belong to the build identity rather than to a launch argument.
        self.l2norm = l2norm
        self.gate_in_kernel = gate_in_kernel
        self.beta_sigmoid = beta_sigmoid
        self.allow_neg_eigval = allow_neg_eigval
        # A pool is read and written through each sequence's slot, which every pass that
        # touches a state is built for.
        self.pooled = pooled

    @staticmethod
    @target_cache(maxsize=32)
    def _partition_metadata(
        raw_sequence_lengths: tuple[int, ...],
        max_local_chunks: int,
        device_idx: int | None,
    ) -> tuple[torch.Tensor, ...]:
        """Build shape-only partition metadata once per static workload."""
        device = "cuda" if device_idx is None else f"cuda:{device_idx}"
        raw_offsets = [0]
        for length in raw_sequence_lengths:
            raw_offsets.append(raw_offsets[-1] + length)
        raw_cu_seqlens = torch.tensor(
            raw_offsets, dtype=torch.int32, device=device, requires_grad=False
        )
        cp_cu_seqlens = []
        ht_mask = []
        seq_map_c2r = []
        seq_map_r2c = [0]
        split_tokens = max_local_chunks * CHUNK_SIZE
        for raw_idx, (raw_start, raw_end) in enumerate(
            zip(raw_offsets, raw_offsets[1:], strict=False)
        ):
            start = raw_start
            while start < raw_end:
                cp_cu_seqlens.append(start)
                ht_mask.append(False)
                seq_map_c2r.append(raw_idx)
                start += split_tokens
            ht_mask[-1] = True
            seq_map_r2c.append(len(cp_cu_seqlens))
        cp_cu_seqlens.append(raw_offsets[-1])
        return (
            raw_cu_seqlens,
            torch.tensor(cp_cu_seqlens, dtype=torch.int32, device=device),
            torch.tensor(seq_map_c2r, dtype=torch.int32, device=device),
            torch.tensor(seq_map_r2c, dtype=torch.int32, device=device),
            torch.tensor(ht_mask, dtype=torch.bool, device=device),
        )

    @staticmethod
    @target_cache(maxsize=64)
    def _local_chunks(
        chunks: tuple[int, ...],
        num_heads: int,
        dim: int,
        state_v_first: bool,
        sm_count: int,
    ) -> int:
        """The partition width, in chunks, that minimizes the modeled time of a split call.

        The forward lasts its waves times the width in chunk steps, a step on a narrowed value
        tile costing two thirds of one; each piece of the longest sequence adds half a step for
        its correction link and passes. The widest of equal costs wins, for the fewest passes.
        """
        longest = max(chunks)
        counts = collections.Counter(chunks)
        best_cost, best_width = math.inf, longest
        for width in range(4, longest + 1):
            # Every cost is at least two thirds of its width, so no wider one can win.
            if 2 * width > 3 * best_cost:
                break
            grid = num_heads * sum(n * -(-c // width) for c, n in counts.items())
            tile = forward_value_tile(grid, dim, state_v_first, sm_count)
            waves = -(-grid * (dim // tile) // sm_count)
            step = 1.0 if tile == dim else 2 / 3
            cost = waves * width * step + 0.5 * -(-longest // width)
            if cost <= best_cost:
                best_cost, best_width = cost, width
        return best_width

    @staticmethod
    def _uniform_length(sequence_lengths: tuple[int, ...] | None) -> int:
        """The one length every sequence has, or 0 when they differ or are unknown.

        Packed sequences of one length are the same bytes as an equal-length batch, so the
        block solve addresses their chunks by arithmetic instead of searching the offsets.
        """
        if not sequence_lengths or len(set(sequence_lengths)) != 1 or sequence_lengths[0] <= 0:
            return 0
        return sequence_lengths[0]

    @staticmethod
    def _partition_pays(
        sequence_lengths: tuple[int, ...],
        num_heads: int,
        sm_count: int,
    ) -> bool:
        """Whether splitting the sequences shortens the recurrence enough to repay its passes.

        An unsplit call lasts about as long as its long walks, those over half the longest,
        one CTA a (sequence, value head). Splitting spreads them over idle SMs but adds warmup
        and correction passes, so the sequences stay whole when the long walks already hold
        more than half the SMs, or more than a quarter over walks of at most 32 chunks.
        """
        chunks = [tilelang.cdiv(length, CHUNK_SIZE) for length in sequence_lengths]
        longest = max(chunks)
        long_walks = num_heads * sum(1 for count in chunks if 2 * count > longest)
        # Walks this short gain too little from spreading to repay the passes at a quarter
        # of the SMs busy.
        short_walk_chunks = 32
        if 2 * long_walks > sm_count:
            return False
        return not (4 * long_walks > sm_count and longest <= short_walk_chunks)

    def _fused_split(
        self,
        num_tokens: int,
        num_heads: int,
        sequence_lengths: tuple[int, ...] | None,
    ) -> int:
        """How many CTAs walk each (sequence, value head) in one kernel, or 0 when the solve
        pass and the partitioned walk outrun it.

        The one-kernel prefill forms each chunk's inverse on the SM that walks the chunk, so
        it needs walks for most SMs: it serves the call when all walks together hold more
        than three quarters of the SMs, or when the walks of more than half the longest
        length hold more than half the SMs and the sequences stay whole. Walks that fit in
        half the SMs instead split each head's value rows over two CTAs, fed by a pass that
        forms every chunk's products first. They serve the call when the CTAs of the long
        walks hold more than half the SMs and either the longest sequence runs at most 256
        chunks or all the CTAs hold more than three quarters of the SMs; with the queries and
        keys normalized in kernel, which slows the partitioned walk, 384 chunks or three
        fifths of the SMs. Past that length, fewer CTAs leave a partitioned walk enough idle
        SMs to win.
        """
        if not sequence_lengths or any(length <= 0 for length in sequence_lengths):
            return 0
        sm_count = self.build_target.sm_count
        longest = max(sequence_lengths)
        long_walks = num_heads * sum(1 for length in sequence_lengths if 2 * length > longest)
        walks = num_heads * len(sequence_lengths)
        if 4 * walks > 3 * sm_count:
            return 1
        if 2 * walks <= sm_count:
            short = tilelang.cdiv(longest, CHUNK_SIZE) <= (384 if self.l2norm else 256)
            busy = (10 if self.l2norm else 8) * walks > 3 * sm_count
            return 2 if 4 * long_walks > sm_count and (short or busy) else 0
        whole = self._width(num_tokens, num_heads, sequence_lengths) is None
        return 1 if 2 * long_walks > sm_count and whole else 0

    def _products_grouped(self, num_tokens: int) -> bool:
        """Whether a chunk-products CTA serves every value head of its key head over
        *num_tokens* packed tokens, reading the chunk's queries and keys once: when those CTAs
        hold the SMs more than twice over; fewer would leave SMs idle, so each then serves one
        value head."""
        tiles = num_tokens // CHUNK_SIZE + self.num_sequences
        return tiles * self.heads > 2 * self.build_target.sm_count

    def _width(
        self,
        num_tokens: int,
        num_heads: int,
        sequence_lengths: tuple[int, ...] | None,
    ) -> int | None:
        """The partition width in chunks, or ``None`` when the sequences are walked whole."""
        if sequence_lengths is None or any(length <= 0 for length in sequence_lengths):
            return None
        num_chunks = tilelang.cdiv(num_tokens, CHUNK_SIZE)
        if not (
            (num_heads <= 40 or (num_heads <= 64 and num_chunks >= 128))
            and self._partition_pays(sequence_lengths, num_heads, self.build_target.sm_count)
        ):
            return None
        chunks = tuple(tilelang.cdiv(length, CHUNK_SIZE) for length in sequence_lengths)
        width = self._local_chunks(
            chunks, num_heads, self.dim, self.state_v_first, self.build_target.sm_count
        )
        return width if max(chunks) > width else None

    def _split(
        self,
        num_tokens: int,
        num_heads: int,
        sequence_lengths: tuple[int, ...] | None,
        device_index: int | None,
    ) -> tuple[torch.Tensor, ...] | None:
        """Where the sequences split, or ``None`` when they are walked whole.

        Splitting needs every length on the host, so a packed call without a host copy of the
        offsets keeps its sequences whole. Splits land on chunk boundaries, so only a
        sequence's last partition is short, and the warmup pass skips it.
        """
        width = self._width(num_tokens, num_heads, sequence_lengths)
        if width is None:
            return None
        return self._partition_metadata(sequence_lengths, width, device_index)

    def _partitioned_initial_state(
        self,
        programs: tuple,
        k: torch.Tensor,
        v: torch.Tensor,
        A: torch.Tensor,
        g: torch.Tensor,
        beta: torch.Tensor,
        k_rnorm: torch.Tensor | None,
        initial_state: torch.Tensor | None,
        split: tuple[torch.Tensor, ...],
        state_indices: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """The state each partition starts from, and the offsets the recurrence walks."""
        _, _, warmup_program, states_program, correct_program, _ = programs
        (
            raw_cu_seqlens,
            cp_cu_seqlens_t,
            seq_map_c2r_t,
            seq_map_r2c_t,
            ht_mask_t,
        ) = split
        num_warmup_chunks, fallback_mask = get_warmup_chunks(
            warmup_program,
            g=g,
            cu_seqlens=cp_cu_seqlens_t,
            ht_mask=ht_mask_t,
        )
        ht, mt = fused_gdr_h(
            states_program,
            k=k,
            v=v,
            a=A,
            g=g,
            b=beta,
            cu_seqlens=cp_cu_seqlens_t,
            num_warmup_chunks=num_warmup_chunks,
            k_rnorm=k_rnorm,
        )
        cp_h0 = correct_initial_states(
            correct_program,
            raw_h0=initial_state,
            ht_buffer=ht,
            mt_buffer=mt,
            fallback_mask=fallback_mask,
            seq_map_r2c=seq_map_r2c_t,
            state_v_first=self.state_v_first,
            state_indices=state_indices,
        )
        return cp_h0, cp_cu_seqlens_t, seq_map_c2r_t, raw_cu_seqlens

    def _programs(
        self,
        cfg: dict[str, Any],
        offsets_dtype: torch.dtype,
        beta_dtype: torch.dtype,
        state_dtype: torch.dtype | None,
        solve: str,
        uniform: int,
        partitions: int,
        strides: tuple,
    ) -> tuple:
        """The programs one launch runs, ``None`` for a pass it skips: the gate cumsum, the
        one-kernel prefill or the block solve, the warmup, partition and correction passes,
        and the forward, whose place the chunk-products pass takes under ``"products"``.

        *solve* is ``"fused"`` for the one-kernel prefill, ``"products"`` for the
        chunk-products pass and the walk over half heads it feeds, else ``"warpgroup"`` or
        ``"blocksolve"`` for the solve pass over rows of length *uniform* (0 when they
        differ); *partitions* is how many partitions the sequences are split into, 0 when
        they are walked whole; *state_dtype* is the initial state's dtype, ``None`` without
        one; *strides* holds the elements between two tokens of ``q``, ``k``, ``v``, ``g``
        and ``beta``, each ``None`` where that tensor is packed.
        """
        q_stride, k_stride, v_stride, g_stride, beta_stride = strides
        total = self.batch * self.seq_len
        heads, value_heads, dim, dtype = self.heads, self.value_heads, self.dim, self.dtype
        dtype_name, offsets_name = self.dtype_to_str(dtype), self.dtype_to_str(offsets_dtype)
        # The cumsum writes the gate in float32, which every later pass reads.
        gate_dtype = torch.float32
        if solve == "products":
            walk = fused_gdr_prefill_program(
                value_heads,
                heads,
                self.scale,
                dtype,
                None,
                None,
                offsets_dtype,
                state_dtype is not None,
                False,
                state_v_first=self.state_v_first,
                pooled=self.pooled,
                strides=(q_stride, k_stride, v_stride, None),
                products=True,
            )
            products = chunk_products_program(
                value_heads,
                heads,
                self.num_sequences,
                self.scale,
                dtype,
                dtype,
                beta_dtype,
                offsets_dtype,
                gate_in_kernel=self.gate_in_kernel,
                beta_sigmoid=self.beta_sigmoid,
                allow_neg_eigval=self.allow_neg_eigval,
                l2norm=self.l2norm,
                heads_per_cta=value_heads // heads if self._products_grouped(total) else 1,
                strides=(q_stride, k_stride, g_stride, beta_stride),
            )
            return None, CompiledProgram(walk), None, None, None, CompiledProgram(products)
        cumsum = prefill_chunk_local_cumsum_bthd_tl(
            total,
            self.num_sequences,
            value_heads,
            CHUNK_SIZE,
            dtype_name,
            offsets_name,
            self.gate_in_kernel,
            g_stride,
        )
        if solve == "fused":
            prefill = fused_gdr_prefill_program(
                value_heads,
                heads,
                self.scale,
                dtype,
                gate_dtype,
                beta_dtype,
                offsets_dtype,
                state_dtype is not None,
                False,
                state_v_first=self.state_v_first,
                beta_sigmoid=self.beta_sigmoid,
                allow_neg_eigval=self.allow_neg_eigval,
                pooled=self.pooled,
                l2norm=self.l2norm,
                strides=(q_stride, k_stride, v_stride, beta_stride),
            )
            return CompiledProgram(cumsum), CompiledProgram(prefill), None, None, None, None
        if solve == "warpgroup":
            inverse = prefill_solve_warpgroup_tl(
                total,
                total // uniform,
                value_heads,
                heads,
                dim,
                dtype_name,
                self.beta_sigmoid,
                self.allow_neg_eigval,
                uniform,
                k_stride,
                beta_stride,
            )
        else:
            inverse = prefill_blocksolve_A_bthd_tl(
                total,
                self.num_sequences,
                value_heads,
                heads,
                CHUNK_SIZE,
                dim,
                dtype_name,
                offsets_name,
                use_gate=False,
                l2norm=self.l2norm,
                beta_sigmoid=self.beta_sigmoid,
                allow_neg_eigval=self.allow_neg_eigval,
                uniform_seq_len=uniform,
                k_stride=k_stride,
                beta_stride=beta_stride,
            )
        warmup = states = correct = None
        start_dtype = state_dtype
        if partitions:
            start_dtype = torch.float32 if state_dtype is None else state_dtype
            warmup = CompiledProgram(
                warmup_chunks_program(value_heads, gate_dtype, torch.bool, torch.int32)
            )
            states = CompiledProgram(
                fused_gdr_h_program(
                    value_heads,
                    heads,
                    dim,
                    dtype,
                    gate_dtype,
                    beta_dtype,
                    torch.int32,
                    l2norm=self.l2norm,
                    beta_sigmoid=self.beta_sigmoid,
                    allow_neg_eigval=self.allow_neg_eigval,
                    k_stride=k_stride,
                    v_stride=v_stride,
                    b_stride=beta_stride,
                )
            )
            correct = CompiledProgram(
                correct_initial_states_program(
                    value_heads,
                    dim,
                    start_dtype,
                    dtype,
                    torch.int32,
                    torch.bool,
                    state_dtype is not None,
                    self.state_v_first,
                    pooled=self.pooled,
                )
            )
        forward = fused_gdr_fwd_program(
            value_heads,
            heads,
            dim,
            partitions or self.num_sequences,
            self.scale,
            dtype,
            gate_dtype,
            beta_dtype,
            torch.int32 if partitions else offsets_dtype,
            h0_dtype=start_dtype,
            is_cp=bool(partitions),
            state_v_first=self.state_v_first,
            l2norm=self.l2norm,
            beta_sigmoid=self.beta_sigmoid,
            allow_neg_eigval=self.allow_neg_eigval,
            pooled=self.pooled,
            sm_count=self.build_target.sm_count,
            q_stride=q_stride,
            k_stride=k_stride,
            v_stride=v_stride,
            b_stride=beta_stride,
        )
        return (
            CompiledProgram(cumsum),
            CompiledProgram(inverse),
            warmup,
            states,
            correct,
            CompiledProgram(forward),
        )

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        g: torch.Tensor,
        beta: torch.Tensor,
        initial_state: torch.Tensor | None = None,
        cu_seqlens: torch.Tensor | None = None,
        cu_seqlens_cpu: torch.Tensor | None = None,
        A_log: torch.Tensor | None = None,
        dt_bias: torch.Tensor | None = None,
        state_indices: torch.Tensor | None = None,
        num_accepted_tokens: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        del num_accepted_tokens
        self._require_devices(q=q, k=k, v=v, g=g, beta=beta)
        batch, seq_len = q.shape[:2]
        value_heads, dim_v = v.shape[2:]
        q, k, v, g, beta = (
            _token_rows(tensor.reshape(1, batch * seq_len, *tensor.shape[2:]))
            for tensor in (q, k, v, g, beta)
        )
        lengths: tuple[int, ...] | None
        if cu_seqlens is None:
            # An equal-length call is a packed call whose offsets step by the row length:
            # the bytes are the same, so one set of kernels serves both.
            cu_seqlens = torch.arange(
                0, (batch + 1) * seq_len, seq_len, dtype=torch.int32, device=q.device
            )
            lengths = (seq_len,) * batch
        elif cu_seqlens_cpu is not None:
            lengths = tuple(int(length) for length in (cu_seqlens_cpu[1:] - cu_seqlens_cpu[:-1]))
        else:
            lengths = None
        device_index = q.device.index
        value_split = (
            self._fused_split(batch * seq_len, value_heads, lengths)
            if dim_v == FUSED_PREFILL_DIM
            else 0
        )
        if value_split:
            solve, uniform, split = "products" if value_split == 2 else "fused", 0, None
        else:
            uniform = self._uniform_length(lengths)
            # An SM holds about seven warp-group solves at once; below about one such wave
            # of (chunk, head) pairs each pair's step chain decides and the one-warp solve
            # is as fast.
            warp_group_pairs = 8 * self.build_target.sm_count
            pairs = (
                len(lengths) * tilelang.cdiv(uniform, CHUNK_SIZE) * value_heads if uniform else 0
            )
            # The warp-group solve serves bfloat16 rows of one length, whose chunks it
            # addresses by arithmetic; a normalized key takes the one-warp solve for the norms
            # the later passes read.
            warp_group = (
                pairs >= warp_group_pairs and not self.l2norm and self.dtype == torch.bfloat16
            )
            solve = "warpgroup" if warp_group else "blocksolve"
            split = self._split(k.shape[1], value_heads, lengths, device_index)
        programs = self.program(
            self._programs,
            cu_seqlens.dtype,
            beta.dtype,
            None if initial_state is None else initial_state.dtype,
            solve,
            uniform,
            0 if split is None else split[1].shape[0] - 1,
            tuple(_token_stride(tensor) for tensor in (q, k, v, g, beta)),
        )
        cumsum, solve_program = programs[:2]
        if solve == "products":
            o, final_state = fused_gdr_prefill(
                solve_program,
                q,
                k,
                v,
                g,
                beta,
                cu_seqlens,
                initial_state=initial_state,
                state_indices=state_indices,
                products=programs[-1],
                gate_parameters=(A_log, dt_bias) if self.gate_in_kernel else (),
            )
            return o.reshape(batch, seq_len, value_heads, dim_v), final_state
        g = cumsum(g, cu_seqlens, A_log, dt_bias) if self.gate_in_kernel else cumsum(g, cu_seqlens)
        if solve == "fused":
            o, final_state = fused_gdr_prefill(
                solve_program,
                q,
                k,
                v,
                g,
                beta,
                cu_seqlens,
                initial_state=initial_state,
                state_indices=state_indices,
            )
            return o.reshape(batch, seq_len, value_heads, dim_v), final_state
        if solve == "warpgroup":
            inverse = prefill_solve_warpgroup(solve_program, k, beta)
            k_rnorm = None
        else:
            inverse, k_rnorm = prefill_blocksolve_A_bthd(
                solve_program, k, g, beta, cu_seqlens, CHUNK_SIZE, l2norm=self.l2norm
            )
        if split is None:
            initial, offsets, cp_seq_map, raw_offsets = (
                initial_state,
                cu_seqlens,
                None,
                cu_seqlens,
            )
        else:
            initial, offsets, cp_seq_map, raw_offsets = self._partitioned_initial_state(
                programs, k, v, inverse, g, beta, k_rnorm, initial_state, split, state_indices
            )
        o, final_state = fused_gdr_fwd(
            programs[-1],
            q,
            k,
            v,
            inverse,
            g,
            beta,
            initial_state=initial,
            cu_seqlens=offsets,
            cp_seq_map=cp_seq_map,
            raw_cu_seqlens=raw_offsets,
            state_v_first=self.state_v_first,
            k_rnorm=k_rnorm,
            state_indices=state_indices,
            pool=initial_state if self.pooled else None,
        )
        return o.reshape(batch, seq_len, value_heads, dim_v), final_state

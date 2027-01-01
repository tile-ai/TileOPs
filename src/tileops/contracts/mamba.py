"""The facts of one Mamba-2 call that its in-tree kernels select and build on, and the kernel
interfaces their implementations inherit.
"""

import dataclasses
from abc import abstractmethod

import torch

from tileops._kernels.call_spec import CallSpec
from tileops._kernels.kernel_base import KernelInterface

__all__ = [
    "CausalConv1dCall",
    "CausalConv1dFwdInterface",
    "CausalConv1dUpdateCall",
    "CausalConv1dUpdateFwdInterface",
    "SSDChunkCouplingCall",
    "SSDChunkCouplingFwdInterface",
    "SSDChunkCumsumCall",
    "SSDChunkCumsumFwdInterface",
    "SSDChunkScanCall",
    "SSDChunkScanFwdInterface",
    "SSDChunkStateCall",
    "SSDChunkStateFwdInterface",
    "SSDDecodeCall",
    "SSDDecodeFwdInterface",
    "SSDStatePassingCall",
    "SSDStatePassingFwdInterface",
    "SelectiveScanCall",
    "SelectiveScanFwdInterface",
]


@dataclasses.dataclass(frozen=True)
class CausalConv1dCall(CallSpec):
    """One prefill convolution over packed sequences; their count and lengths are runtime data.

    ``weight_dtype`` is that of the weight and bias, ``state_len`` the token columns of a
    state, ``dilation`` the token spacing of the filter taps, ``pooled`` whether
    ``cache_indices`` maps each sequence to its state, and ``x_stride`` the elements between
    two tokens of ``x``.
    """

    dim: int = 0
    width: int = 0
    dtype: torch.dtype | None = None
    has_bias: bool = False
    has_init: bool = False
    silu: bool = True
    weight_dtype: torch.dtype | None = None
    state_len: int = 0
    dilation: int = 1
    pooled: bool = False
    x_stride: int = 0


@dataclasses.dataclass(frozen=True)
class CausalConv1dUpdateCall(CallSpec):
    """One decode step of the convolution, one token a sequence; the batch is runtime data.

    ``weight_dtype``, ``state_len``, ``dilation`` and ``pooled`` are those of
    ``CausalConv1dCall``, ``pooled`` following ``conv_state_indices``; ``varlen`` is whether
    ``query_start_loc`` packs several tokens a sequence, and ``rollback`` whether
    ``num_accepted_tokens`` is passed. ``x_stride`` is the distance between tokens.
    ``state_strides`` gives the slot, channel and history strides of a non-dense pool.
    ``round_products`` rounds each tap product to ``weight_dtype`` before float32
    accumulation. It is always false for float32 weights.
    """

    dim: int = 0
    width: int = 0
    dtype: torch.dtype | None = None
    has_bias: bool = False
    silu: bool = True
    weight_dtype: torch.dtype | None = None
    state_len: int = 0
    dilation: int = 1
    pooled: bool = False
    varlen: bool = False
    rollback: bool = False
    x_stride: int = 0
    state_strides: tuple[int, int, int] | None = None
    round_products: bool = False


@dataclasses.dataclass(frozen=True)
class SSDChunkCouplingCall(CallSpec):
    """One CB producer call, as the op knows it after reading its inputs."""

    batch: int = 0
    seq_len: int = 0
    n_groups: int = 0
    d_state: int = 0
    chunk_len: int = 0
    dtype: torch.dtype | None = None


@dataclasses.dataclass(frozen=True)
class SSDChunkCumsumCall(CallSpec):
    """One dA_cumsum call, with the dt transform the op fixed at construction."""

    batch: int = 0
    seq_len: int = 0
    n_heads: int = 0
    chunk_len: int = 0
    has_dt_bias: bool = False
    dt_softplus: bool = False
    dt_min: float = 0.0
    dt_max: float = float("inf")
    out_dtype: torch.dtype | None = None


@dataclasses.dataclass(frozen=True)
class SSDChunkScanCall(CallSpec):
    """One fused chunk-output call, as the op knows it after reading its inputs."""

    batch: int = 0
    num_chunks: int = 0
    chunk_len: int = 0
    n_heads: int = 0
    d_head: int = 0
    d_state: int = 0
    n_groups: int = 0
    dtype: torch.dtype | None = None


@dataclasses.dataclass(frozen=True)
class SSDChunkStateCall(CallSpec):
    """One chunk-state call, as the op knows it after reading its inputs."""

    batch: int = 0
    num_chunks: int = 0
    chunk_len: int = 0
    n_heads: int = 0
    d_head: int = 0
    d_state: int = 0
    n_groups: int = 0
    dtype: torch.dtype | None = None


@dataclasses.dataclass(frozen=True)
class SSDDecodeCall(CallSpec):
    """One recurrent decode step, as the op knows it after reading its inputs."""

    batch: int = 0
    n_heads: int = 0
    d_head: int = 0
    d_state: int = 0
    n_groups: int = 0
    dtype: torch.dtype | None = None


@dataclasses.dataclass(frozen=True)
class SSDStatePassingCall(CallSpec):
    """One inter-chunk scan, as the op knows it after reading its inputs."""

    batch: int = 0
    num_chunks: int = 0
    n_heads: int = 0
    d_state: int = 0
    has_initial_states: bool = False


@dataclasses.dataclass(frozen=True)
class SelectiveScanCall(CallSpec):
    """One Mamba-1 selective scan; the batch is runtime data, the sequence length is not."""

    dim: int = 0
    seqlen: int = 0
    dstate: int = 0
    groups: int = 1
    dtype: torch.dtype | None = None
    has_skip: bool = False
    has_gate: bool = False
    has_bias: bool = False
    has_seq_idx: bool = False
    has_init: bool = False
    softplus: bool = True


class CausalConv1dFwdInterface(KernelInterface):
    """The depthwise causal convolution of packed sequences, each carrying a convolution state."""

    request = CausalConv1dCall

    @abstractmethod
    def forward(
        self,
        x: torch.Tensor,
        weight: torch.Tensor,
        conv_state: torch.Tensor,
        cu_seqlens: torch.Tensor,
        bias: torch.Tensor | None = None,
        has_initial_state: torch.Tensor | None = None,
        cache_indices: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Convolve each sequence along the token axis and advance its dilated history.

        ``s = (call.width - 1) * call.dilation`` is the history span. A sequence's first
        outputs read preceding tokens from its first ``s`` state columns where
        ``has_initial_state`` is set, and zeros otherwise; filter taps are spaced by
        ``call.dilation`` tokens. Every tensor is on ``call.device`` and contiguous but
        *x*; *conv_state* is written in place, no other input is.

        Args:
            x: ``(total, call.dim)`` in ``call.dtype``, the sequences packed token-major, its
                channels contiguous and its tokens ``call.x_stride`` elements apart.
            weight: ``(call.dim, call.width)`` in ``call.weight_dtype``.
            conv_state: ``(batch, call.dim, call.state_len)`` in ``call.dtype``, or
                ``(pool, call.dim, call.state_len)`` under ``call.pooled``, with
                ``call.state_len >= s``. The first ``s`` columns become the trailing
                history, including prior tokens or zeros for a short sequence. Columns
                beyond ``s`` and the entire state of an empty sequence remain unchanged.
            cu_seqlens: ``int32`` ``(batch + 1,)`` packed offsets, from 0 to ``total``.
            bias: ``(call.dim,)`` in ``call.weight_dtype``, passed exactly when ``call.has_bias``.
            has_initial_state: ``bool`` ``(batch,)``, passed exactly when ``call.has_init``.
            cache_indices: ``int32`` ``(batch,)``, passed exactly when ``call.pooled``:
                sequence ``s``'s state is ``conv_state[cache_indices[s]]``, the slots other
                than -1 distinct across the call. A slot of -1 is never written, and its
                sequence's outputs are unspecified.

        Returns:
            A new ``(total, call.dim)`` output in ``call.dtype``, SiLU applied when ``call.silu``.
        """


class CausalConv1dUpdateFwdInterface(KernelInterface):
    """One decode token of the depthwise causal convolution, advancing each sequence's state."""

    request = CausalConv1dUpdateCall

    @abstractmethod
    def forward(
        self,
        x: torch.Tensor,
        weight: torch.Tensor,
        conv_state: torch.Tensor,
        bias: torch.Tensor | None = None,
        conv_state_indices: torch.Tensor | None = None,
        num_accepted_tokens: torch.Tensor | None = None,
        query_start_loc: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Convolve each sequence's new tokens with its state, then shift the tokens into it.

        Every tensor is on ``call.device``. The call records the layout of x and conv_state.
        All other arguments are contiguous. Only *conv_state* is written in place.
        ``s = (call.width - 1) * call.dilation`` is a state's history.

        Args:
            x: ``(batch, call.dim)`` in ``call.dtype``, one token a sequence; ``(tokens,
                call.dim)``, the sequences packed, under ``call.varlen``.
            weight: ``(call.dim, call.width)`` in ``call.weight_dtype``.
            conv_state: ``(batch, call.dim, call.state_len)`` in ``call.dtype``, or
                ``(pool, call.dim, call.state_len)`` under ``call.pooled``: its first ``s``
                columns the tokens before *x*, the history the next call reads.
            bias: ``(call.dim,)`` in ``call.weight_dtype``, passed exactly when
                ``call.has_bias``.
            conv_state_indices: ``int32`` ``(batch,)``, passed exactly when ``call.pooled``:
                sequence ``b``'s state is ``conv_state[conv_state_indices[b]]``, the slots
                other than -1 distinct across the call. A slot of -1 is never written, and its
                sequence's outputs are unspecified.
            num_accepted_tokens: ``int32`` ``(batch,)``, passed exactly when ``call.rollback``:
                sequence ``b`` with ``a = num_accepted_tokens[b]`` and ``q`` tokens reads its
                history from column ``a - 1``, and its first ``s + q - 1`` columns become the
                last that many of the history and its tokens.
            query_start_loc: ``int32`` ``(batch + 1,)`` packed offsets, passed exactly when
                ``call.varlen``.

        Returns:
            A new output shaped like *x* in ``call.dtype``, SiLU applied when ``call.silu``.
        """


class SSDChunkCouplingFwdInterface(KernelInterface):
    """The causally masked per-chunk ``C @ B^T`` matrix of one Mamba-2 layer."""

    request = SSDChunkCouplingCall

    @abstractmethod
    def forward(self, C_mat: torch.Tensor, B_mat: torch.Tensor) -> torch.Tensor:
        """Contract each chunk's C rows with its B rows; nothing is written in place.

        Both tensors are contiguous on ``call.device`` in ``call.dtype``.

        Args:
            C_mat: ``(batch, seq_len, n_groups, d_state)``.
            B_mat: The same, for the keys.

        Returns:
            A new ``(batch, seq_len // chunk_len, n_groups, chunk_len, chunk_len)`` tensor in
            ``call.dtype``, zero above the diagonal of each chunk.
        """


class SSDChunkCumsumFwdInterface(KernelInterface):
    """The chunk-local inclusive prefix sum of ``dA = dt * A``, with the dt transform applied
    and dt clamped to ``[call.dt_min, call.dt_max]``.
    """

    request = SSDChunkCumsumCall

    @abstractmethod
    def forward(
        self, dt: torch.Tensor, A: torch.Tensor, dt_bias: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Transform dt, then scan ``dt * A`` within each chunk; nothing is written in place.

        Every tensor is ``float32`` on ``call.device``; *dt* and *A* are contiguous, and the
        op passes *dt_bias* as the caller gave it.

        Args:
            dt: ``(batch, seq_len, n_heads)`` raw step sizes.
            A: ``(n_heads,)`` State Space Model (SSM) decay parameters.
            dt_bias: ``(n_heads,)`` per-head bias, passed exactly when ``call.has_dt_bias``.

        Returns:
            New ``(dt_out, dA_cumsum)``, both ``(batch, n_heads, num_chunks, chunk_len)``:
            ``dt_out`` in ``call.out_dtype``, float16 or bfloat16, ``dA_cumsum`` in ``float32``
            and computed from the ``float32`` dt before the cast.
        """


class SSDChunkScanFwdInterface(KernelInterface):
    """State-Space Dual (SSD) chunk output: the history term and the intra-chunk term in one pass."""

    request = SSDChunkScanCall

    @abstractmethod
    def forward(
        self,
        x: torch.Tensor,
        cb: torch.Tensor,
        dA_cumsum: torch.Tensor,
        C: torch.Tensor,
        prev_states: torch.Tensor,
        dt: torch.Tensor,
    ) -> torch.Tensor:
        """Add each chunk's history contribution to its causal decay; nothing is written in place.

        Every tensor is contiguous on ``call.device``.

        Args:
            x: ``(batch, seq_len, n_heads, d_head)`` in ``call.dtype``.
            cb: ``(batch, num_chunks, n_groups, chunk_len, chunk_len)`` in ``call.dtype``.
            dA_cumsum: ``float32`` ``(batch, n_heads, num_chunks, chunk_len)``.
            C: ``(batch, seq_len, n_groups, d_state)`` in ``call.dtype``.
            prev_states: ``float32`` ``(batch, num_chunks, n_heads, d_head, d_state)``.
            dt: ``(batch, n_heads, num_chunks, chunk_len)`` in ``call.dtype``.

        Returns:
            A new ``float32`` ``(batch, seq_len, n_heads, d_head)`` output.
        """


class SSDChunkStateFwdInterface(KernelInterface):
    """The State-Space Dual (SSD) state each chunk ends in."""

    request = SSDChunkStateCall

    @abstractmethod
    def forward(
        self,
        x: torch.Tensor,
        Bmat: torch.Tensor,
        dt: torch.Tensor,
        dA_cumsum: torch.Tensor,
    ) -> torch.Tensor:
        """Accumulate each chunk's decayed outer products; nothing is written in place.

        Every tensor is contiguous on ``call.device``.

        Args:
            x: ``(batch, seq_len, n_heads, d_head)`` in ``call.dtype``.
            Bmat: ``(batch, seq_len, n_groups, d_state)`` in ``call.dtype``.
            dt: ``(batch, n_heads, num_chunks, chunk_len)`` in ``call.dtype``.
            dA_cumsum: ``float32`` ``(batch, n_heads, num_chunks, chunk_len)``.

        Returns:
            A new ``float32`` ``(batch, num_chunks, n_heads, d_head, d_state)`` state.
        """


class SSDDecodeFwdInterface(KernelInterface):
    """One State-Space Dual (SSD) recurrent decode step over a caller-owned state."""

    request = SSDDecodeCall

    @abstractmethod
    def forward(
        self,
        A: torch.Tensor,
        dt: torch.Tensor,
        x: torch.Tensor,
        B_in: torch.Tensor,
        C_in: torch.Tensor,
        state: torch.Tensor,
    ) -> torch.Tensor:
        """Advance the state by one token and read the output off it.

        Every tensor is contiguous on ``call.device``. *state* is written in place; no other
        input is.

        Args:
            A: ``float32`` ``(n_heads, d_head, d_state)`` decay parameters, at most zero.
            dt: ``float32`` ``(batch, n_heads, d_head)`` post-softplus step sizes.
            x: ``(batch, n_heads, d_head)`` in ``call.dtype``.
            B_in: ``(batch, n_groups, d_state)`` in ``call.dtype``.
            C_in: The same, for the output projection.
            state: ``float32`` ``(batch, n_heads, d_head, d_state)``, advanced in place.

        Returns:
            A new ``float32`` ``(batch, n_heads, d_head)`` output, without the skip
            connection or the output gate.
        """


class SSDStatePassingFwdInterface(KernelInterface):
    """The State-Space Dual (SSD) inter-chunk scan over chunk-end states."""

    request = SSDStatePassingCall

    @abstractmethod
    def forward(
        self,
        states: torch.Tensor,
        dA_chunk_cumsum: torch.Tensor,
        initial_states: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Carry each chunk's state into the next; nothing is written in place.

        Every tensor is contiguous on ``call.device``.

        Args:
            states: ``float32`` ``(batch, num_chunks, n_heads, d_state)``.
            dA_chunk_cumsum: ``float32`` ``(batch, n_heads, num_chunks)``.
            initial_states: ``float32`` ``(batch, n_heads, d_state)`` when
                ``call.has_initial_states``; otherwise ``None``, and the built program
                starts from zero.

        Returns:
            New ``(prev_states, final_states)`` in ``float32``: the state before each chunk,
            ``(batch, num_chunks, n_heads, d_state)``, and the state after the last one,
            ``(batch, n_heads, d_state)``.
        """


class SelectiveScanFwdInterface(KernelInterface):
    """The Mamba-1 S6 selective scan: a per-channel, per-state first-order recurrence."""

    request = SelectiveScanCall

    @abstractmethod
    def forward(
        self,
        u: torch.Tensor,
        delta: torch.Tensor,
        A: torch.Tensor,
        B_in: torch.Tensor,
        C_in: torch.Tensor,
        D_in: torch.Tensor | None = None,
        z: torch.Tensor | None = None,
        delta_bias: torch.Tensor | None = None,
        seq_idx: torch.Tensor | None = None,
        initial_states: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run the recurrence over the sequence axis; nothing is written in place.

        With ``dt = softplus(delta + delta_bias)`` (no softplus without ``call.softplus``)
        and channel ``d`` in group ``g = d // (dim / groups)``::

            h[t] = exp(dt[d, t] * A[d, :]) * h[t - 1] + dt[d, t] * u[d, t] * B_in[g, :, t]
            y[d, t] = sum_n C_in[g, n, t] * h[t, n] + D_in[d] * u[d, t]
            y[d, t] *= silu(z[d, t])

        ``h`` starts from ``initial_states`` or zeros, and restarts from zeros where
        ``seq_idx`` changes. Every tensor is contiguous on ``call.device``.

        Args:
            u: ``(batch, call.dim, call.seqlen)`` in ``call.dtype``.
            delta: same shape and dtype as *u*.
            A: ``float32`` ``(call.dim, call.dstate)``.
            B_in: ``(batch, call.groups, call.dstate, call.seqlen)`` in ``call.dtype``.
            C_in: same shape and dtype as *B_in*.
            D_in: ``float32`` ``(call.dim,)``, passed exactly when ``call.has_skip``.
            z: like *u*, passed exactly when ``call.has_gate``.
            delta_bias: ``float32`` ``(call.dim,)``, passed exactly when ``call.has_bias``.
            seq_idx: ``int32`` ``(batch, call.seqlen)``, passed exactly when ``call.has_seq_idx``.
            initial_states: ``float32`` ``(batch, call.dim, call.dstate)``, passed exactly
                when ``call.has_init``.

        Returns:
            New ``(y, final_states)``: *y* like *u*, *final_states* ``float32``
            ``(batch, call.dim, call.dstate)``, the state after the last step.
        """

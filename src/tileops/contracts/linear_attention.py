"""The facts of one DeltaNet, Gated DeltaNet (GDN) or Gated Linear Attention (GLA) call that its
in-tree kernels select and build on, and the kernel interfaces their implementations inherit.
"""

import dataclasses
from abc import abstractmethod

import torch

from tileops._kernels.call_spec import CallSpec
from tileops._kernels.kernel_base import KernelInterface

__all__ = [
    "DeltaNetCall",
    "DeltaNetChunkBwdInterface",
    "DeltaNetChunkCall",
    "DeltaNetChunkFwdInterface",
    "DeltaNetDecodeCall",
    "DeltaNetDecodeFwdInterface",
    "DeltaNetFwdInterface",
    "GDNCall",
    "GDNFwdInterface",
    "GLACall",
    "GLAChunkBwdInterface",
    "GLAChunkCall",
    "GLAChunkFwdInterface",
    "GLADecodeCall",
    "GLADecodeFwdInterface",
    "GLAFwdInterface",
    "KDACall",
    "KDAFwdInterface",
    "StateInput",
    "dense_refusal",
    "extents_refusal",
    "head_count_refusal",
    "square_state_refusal",
    "unsupported_refusal",
]


def head_count_refusal(*counts: int) -> str | None:
    """Why no in-tree linear-attention kernel serves these head counts, or ``None``.

    An odd count above one is declined: no model splits its state that way.
    """
    for count in counts:
        if count != 1 and count % 2:
            return f"requires an even head count or a single head, got {count}"
    return None


def square_state_refusal(call: CallSpec) -> str | None:
    """Why no in-tree linear-attention kernel serves this state's width, or ``None``: each
    serves a square state 64 or 128 wide.
    """
    if call.dim_k != call.dim_v or call.dim_k not in (64, 128):
        return "does not support K and V other than matching 64 or 128"
    return None


def unsupported_refusal(*pairs: tuple[str, bool]) -> str | None:
    """``"does not support "`` and the name of each ``(name, present)`` pair that is present,
    or ``None`` when none is.
    """
    unsupported = [name for name, present in pairs if present]
    if unsupported:
        return "does not support " + ", ".join(unsupported)
    return None


class StateInput:
    """A kernel built to read ``initial_state`` exactly when ``has_initial_state``; a build
    that reads none is handed the one-element float32 ``_unread`` its constructor makes.
    """

    has_initial_state: bool
    _unread: torch.Tensor

    def _state_in(self, initial_state: torch.Tensor | None) -> torch.Tensor:
        """The state the build's launches read: the caller's, or one they never read."""
        if not self.has_initial_state:
            return self._unread
        if initial_state is None:
            raise ValueError("the build reads initial_state, but the call passed none")
        return initial_state


@dataclasses.dataclass(frozen=True)
class DeltaNetChunkCall(CallSpec):
    """One chunked DeltaNet training call, forward or backward."""

    batch: int = 0
    heads: int = 0
    seq_len: int = 0
    chunk_size: int = 0
    dim_k: int = 0
    dim_v: int = 0
    dtype: torch.dtype | None = None


@dataclasses.dataclass(frozen=True)
class DeltaNetDecodeCall(CallSpec):
    """One DeltaNet decode step, as the op knows it after reading its inputs."""

    batch: int = 0
    heads: int = 0
    dim_k: int = 0
    dim_v: int = 0
    dtype: torch.dtype | None = None


@dataclasses.dataclass(frozen=True)
class DeltaNetCall(CallSpec):
    """One ungated DeltaNet inference call, with the recurrence semantics the op fixed."""

    batch: int = 0
    seq_len: int = 0
    heads: int = 0
    dim_k: int = 0
    dim_v: int = 0
    dtype: torch.dtype | None = None
    scale: float = 0.0
    l2norm: bool = False
    varlen: bool = False
    has_initial_state: bool = False
    num_sequences: int = 0


@dataclasses.dataclass(frozen=True)
class GLAChunkCall(CallSpec):
    """One chunked GLA training call, forward or backward."""

    batch: int = 0
    seq_len: int = 0
    heads: int = 0
    dim_k: int = 0
    dim_v: int = 0
    chunk_size: int = 0
    scale: float = 0.0
    dtype: torch.dtype | None = None
    has_initial_state: bool = False


@dataclasses.dataclass(frozen=True)
class GLADecodeCall(CallSpec):
    """One GLA decode step, as the op knows it after reading its inputs."""

    batch: int = 0
    heads: int = 0
    dim_k: int = 0
    dim_v: int = 0
    scale: float = 0.0
    dtype: torch.dtype | None = None


@dataclasses.dataclass(frozen=True)
class GDNCall(CallSpec):
    """One GDN inference call, with the recurrence semantics the op fixed.

    ``pooled`` is whether ``state_indices`` maps each sequence to its slots of a state
    pool, and ``rollback`` whether ``num_accepted_tokens`` is passed with a slot a token;
    ``drafts`` is then the slots of each sequence, the most tokens it holds.
    For pooled single-step decode and prefill, ``slot_stride`` counts elements between successive
    packed slots. Zero selects the contiguous declaration.
    """

    batch: int = 0
    seq_len: int = 0
    heads: int = 0
    value_heads: int = 0
    dim_k: int = 0
    dim_v: int = 0
    dtype: torch.dtype | None = None
    scale: float = 0.0
    has_initial_state: bool = False
    varlen: bool = False
    state_v_first: bool = False
    l2norm: bool = False
    gate_in_kernel: bool = False
    beta_sigmoid: bool = False
    allow_neg_eigval: bool = False
    num_sequences: int = 0
    pooled: bool = False
    rollback: bool = False
    drafts: int = 0
    slot_stride: int = 0


@dataclasses.dataclass(frozen=True)
class KDACall(CallSpec):
    """One Kimi Delta Attention (KDA) call, with the recurrence semantics the op fixed: the
    gated delta rule with one log-space decay per key channel.
    """

    batch: int = 0
    seq_len: int = 0
    # Independent recurrences the call carries: the batch size, or the packed
    # sequence count under `varlen`, which `cu_seqlens`'s own shape states.
    sequences: int = 0
    heads: int = 0
    value_heads: int = 0
    dim_k: int = 0
    dim_v: int = 0
    dtype: torch.dtype | None = None
    scale: float = 0.0
    has_initial_state: bool = False
    varlen: bool = False
    state_v_first: bool = False
    l2norm: bool = False
    gate_in_kernel: bool = False
    beta_sigmoid: bool = False
    allow_neg_eigval: bool = False
    lower_bound: float | None = None
    has_dt_bias: bool = False
    # As GDNCall.
    pooled: bool = False
    rollback: bool = False
    drafts: int = 0

    @property
    def chunk_refusal(self) -> str | None:
        """Why no in-tree Kimi Delta Attention program serves this call, or ``None``.

        Every implementation asks this first, then refuses the lengths, widths and state
        layouts it does not serve.
        """
        reason = unsupported_refusal(
            ("use_beta_sigmoid_in_kernel=True", self.beta_sigmoid),
            ("allow_neg_eigval=True", self.allow_neg_eigval),
        ) or head_count_refusal(self.heads, self.value_heads)
        if reason is not None:
            return reason
        if self.value_heads % self.heads != 0:
            return f"requires HV a multiple of H, got {self.value_heads} and {self.heads}"
        # The chunk-local half stages the value tile in the buffers it sized for a
        # key tile, so the two widths have to agree, as they do in every model that
        # runs this recurrence.
        return square_state_refusal(self)


class DeltaNetChunkFwdInterface(KernelInterface):
    """Chunked ungated delta rule, forward, keeping what the backward reads."""

    request = DeltaNetChunkCall

    @abstractmethod
    def forward(
        self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, beta: torch.Tensor
    ) -> tuple[torch.Tensor, ...]:
        """Run the chunked recurrence; nothing is written in place.

        Every tensor is on ``call.device`` in ``call.dtype``, in BHSD layout; the op passes
        them as the caller gave them, so an implementation reads their strides.

        Args:
            q: ``(batch, heads, seq_len, dim_k)``.
            k: ``(batch, heads, seq_len, dim_k)``.
            v: ``(batch, heads, seq_len, dim_v)``.
            beta: ``(batch, heads, seq_len)`` delta-rule step sizes.

        Returns:
            New ``(o, S, Aw, Au, w, u)``: the output ``(batch, heads, seq_len, dim_v)``, the
            ``float32`` chunk boundary states ``(batch, heads, num_chunks + 1, dim_k, dim_v)``,
            the two inverse matrices ``(batch, heads, seq_len, chunk_size)``, and the WY
            vectors ``(batch, heads, seq_len, dim_k)`` and ``(batch, heads, seq_len, dim_v)``.
            Every one but ``S`` is in ``call.dtype``.
        """


class DeltaNetChunkBwdInterface(KernelInterface):
    """Chunked ungated delta rule, backward, from what the forward kept."""

    request = DeltaNetChunkCall

    @abstractmethod
    def forward(
        self,
        do: torch.Tensor,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        beta: torch.Tensor,
        S: torch.Tensor,
        Aw: torch.Tensor,
        Au: torch.Tensor,
        w: torch.Tensor,
        u: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Propagate *do* back through the chunked recurrence; nothing is written in place.

        Every tensor is on ``call.device`` in BHSD layout, in ``call.dtype`` but the
        ``float32`` *S*; the last five are what the forward returned. The op passes them as
        the caller gave them, so an implementation reads their strides.

        Args:
            do: ``(batch, heads, seq_len, dim_v)`` gradient of the output.
            q: ``(batch, heads, seq_len, dim_k)``.
            k: ``(batch, heads, seq_len, dim_k)``.
            v: ``(batch, heads, seq_len, dim_v)``.
            beta: ``(batch, heads, seq_len)``.
            S: ``float32`` ``(batch, heads, num_chunks + 1, dim_k, dim_v)`` boundary states.
            Aw: ``(batch, heads, seq_len, chunk_size)``.
            Au: ``(batch, heads, seq_len, chunk_size)``.
            w: ``(batch, heads, seq_len, dim_k)``.
            u: ``(batch, heads, seq_len, dim_v)``.

        Returns:
            New ``(dq, dk, dv, dbeta)`` shaped like *q*, *k*, *v* and *beta*.
        """


class DeltaNetDecodeFwdInterface(KernelInterface):
    """One ungated delta-rule step over a caller-owned recurrent state."""

    request = DeltaNetDecodeCall

    @abstractmethod
    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        beta: torch.Tensor,
        state: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Advance the state by one token and read the output off it; nothing is written in place.

        Every tensor is on ``call.device`` in ``call.dtype``, in BHD layout; the op passes
        them as the caller gave them, so an implementation reads their strides.

        Args:
            q: ``(batch, heads, dim_k)``.
            k: ``(batch, heads, dim_k)``.
            v: ``(batch, heads, dim_v)``.
            beta: ``(batch, heads)`` delta-rule step size.
            state: ``(batch, heads, dim_k, dim_v)`` recurrent state.

        Returns:
            New ``(o, new_state)``: ``(batch, heads, dim_v)`` and a new state shaped like
            *state*, both in ``call.dtype`` with ``float32`` accumulation.
        """


class DeltaNetFwdInterface(KernelInterface):
    """Ungated delta rule for inference: one prefill or decode step over caller-owned state."""

    request = DeltaNetCall

    @abstractmethod
    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        beta: torch.Tensor,
        initial_state: torch.Tensor | None = None,
        cu_seqlens: torch.Tensor | None = None,
        cu_seqlens_cpu: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run the recurrence from *initial_state* over the call's sequence.

        Every tensor is contiguous on ``call.device`` but ``cu_seqlens_cpu``, and nothing is
        written in place. ``beta`` already carries the transformed update strength.

        Args:
            q: ``(batch, seq_len, heads, dim_k)`` in ``call.dtype``.
            k: ``(batch, seq_len, heads, dim_k)`` in ``call.dtype``.
            v: ``(batch, seq_len, heads, dim_v)`` in ``call.dtype``.
            beta: ``(batch, seq_len, heads)`` in ``call.dtype``.
            initial_state: ``float32`` ``(batch, heads, dim_k, dim_v)``, or ``None`` for zero.
            cu_seqlens: ``int64`` packed sequence offsets, passed exactly when ``call.varlen``.
            cu_seqlens_cpu: The same offsets on the CPU, or ``None``.

        Returns:
            New ``(o, final_state)``: ``o`` shaped like *v* in ``call.dtype``, and the
            ``float32`` ``(batch, heads, dim_k, dim_v)`` state after the last step.
        """


class GLAChunkFwdInterface(KernelInterface):
    """Chunked Gated Linear Attention (GLA), forward, keeping the states the backward reads."""

    request = GLAChunkCall

    @abstractmethod
    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        g: torch.Tensor,
        initial_state: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Run the chunked gated recurrence; nothing is written in place.

        Every tensor is on ``call.device`` in BTHD layout; the op passes them as the caller
        gave them, so an implementation reads their strides.

        Args:
            q: ``(batch, seq_len, heads, dim_k)`` in ``call.dtype``.
            k: ``(batch, seq_len, heads, dim_k)`` in ``call.dtype``.
            v: ``(batch, seq_len, heads, dim_v)`` in ``call.dtype``.
            g: ``(batch, seq_len, heads, dim_k)`` log-space forget gates in ``call.dtype``.
            initial_state: ``float32`` ``(batch, heads, dim_k, dim_v)``, passed exactly
                when ``call.has_initial_state``.

        Returns:
            New ``(o, final_state, h)``: the output shaped like *v* in ``call.dtype``, the
            ``float32`` ``(batch, heads, dim_k, dim_v)`` state after the last chunk, and the
            ``float32`` ``(batch, num_chunks + 1, heads, dim_k, dim_v)`` state entering each
            chunk, then the final state. ``final_state`` shares no storage with ``h``.
        """


class GLAChunkBwdInterface(KernelInterface):
    """Chunked Gated Linear Attention (GLA), backward, from the forward's hidden states."""

    request = GLAChunkCall

    @abstractmethod
    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        g: torch.Tensor,
        h: torch.Tensor,
        do: torch.Tensor,
        dht: torch.Tensor,
        has_initial_state: bool = False,
    ) -> tuple[torch.Tensor | None, ...]:
        """Propagate *do* and *dht* back through the recurrence; nothing is written in place.

        Every tensor is on ``call.device`` in BTHD layout; the op passes them as the caller
        gave them, so an implementation reads their strides.

        Args:
            q: ``(batch, seq_len, heads, dim_k)`` in ``call.dtype``.
            k: ``(batch, seq_len, heads, dim_k)`` in ``call.dtype``.
            v: ``(batch, seq_len, heads, dim_v)`` in ``call.dtype``.
            g: ``(batch, seq_len, heads, dim_k)`` log-space forget gates in ``call.dtype``.
            h: ``float32`` ``(batch, num_chunks + 1, heads, dim_k, dim_v)`` from the forward.
            do: ``(batch, seq_len, heads, dim_v)`` gradient of the output.
            dht: ``float32`` ``(batch, heads, dim_k, dim_v)`` gradient of the final state.
            has_initial_state: ``call.has_initial_state``, repeated at the launch because
                it decides whether the first chunk's gradient is kept, not what is built.

        Returns:
            New ``float32`` ``(dq, dk, dv, dg, dinitial_state)``: the first four shaped like
            *q*, *k*, *v* and *g*; ``dinitial_state`` ``(batch, heads, dim_k, dim_v)``, the
            gradient of the initial state, or ``None`` without *has_initial_state*.
        """


class GLADecodeFwdInterface(KernelInterface):
    """One Gated Linear Attention (GLA) step over a caller-owned recurrent state."""

    request = GLADecodeCall

    @abstractmethod
    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        gk: torch.Tensor,
        state: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Advance the state by one token and read the output off it; nothing is written in place.

        Every tensor is on ``call.device`` in ``call.dtype``, in BHD layout; the op passes
        them as the caller gave them, so an implementation reads their strides.

        Args:
            q: ``(batch, heads, dim_k)``.
            k: ``(batch, heads, dim_k)``.
            v: ``(batch, heads, dim_v)``.
            gk: ``(batch, heads, dim_k)`` log-space key gate.
            state: ``(batch, heads, dim_k, dim_v)`` recurrent state.

        Returns:
            New ``(o, new_state)``: ``(batch, heads, dim_v)`` and a new state shaped like
            *state*, both in ``call.dtype`` with ``float32`` accumulation.
        """


class GDNFwdInterface(KernelInterface):
    """Gated delta rule for inference: one prefill or decode step over caller-owned state."""

    request = GDNCall

    @abstractmethod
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
        out: torch.Tensor | None = None,
        has_initial_state: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run the recurrence from *initial_state* over the call's sequence.

        Every tensor is on ``call.device`` but ``cu_seqlens_cpu``, and contiguous but *q*,
        *k*, *v*, *g* and *beta*, which come in the caller's layout, and a state pool
        with a nonzero ``call.slot_stride``. The pool and optional output are written in place.
        Unless ``call.gate_in_kernel``, *g* already carries the
        log-space decay; unless ``call.beta_sigmoid``, *beta* already carries the update
        strength.

        Args:
            q: ``(batch, seq_len, heads, dim_k)`` in ``call.dtype``.
            k: ``(batch, seq_len, heads, dim_k)`` in ``call.dtype``.
            v: ``(batch, seq_len, value_heads, dim_v)`` in ``call.dtype``.
            g: ``(batch, seq_len, value_heads)`` in ``call.dtype``.
            beta: ``(batch, seq_len, value_heads)`` in ``call.dtype``.
            initial_state: ``float32`` ``(n, value_heads, dim_k, dim_v)``, value-major
                ``(n, value_heads, dim_v, dim_k)`` when ``call.state_v_first``, or ``None``
                for zero. A pool has one row per physical slot. Otherwise ``n`` is the
                batch size or the packed sequence count under ``call.varlen``.
            cu_seqlens: ``int64`` packed sequence offsets, passed exactly when ``call.varlen``.
            cu_seqlens_cpu: The same offsets on the CPU, or ``None``.
            A_log: ``float32`` ``(value_heads,)``, passed exactly when ``call.gate_in_kernel``.
            dt_bias: ``float32`` ``(value_heads,)``, passed exactly when ``call.gate_in_kernel``.
            state_indices: ``int32`` ``(n,)``, passed exactly when ``call.pooled``: sequence
                ``i`` starts from ``initial_state[state_indices[i]]`` and its final state is
                written back there. *initial_state* is then a pool of states, one a slot, the
                slots other than -1 distinct across the call. Under ``call.rollback`` it is
                ``(n, L)``, one slot a token: the state after token ``t`` of sequence ``i`` is
                written to ``initial_state[state_indices[i, t]]``, a sequence holding at most
                ``L`` tokens. A slot of -1 is never written; a sequence starting from
                it has unspecified outputs and leaves unspecified states in its other slots.
            num_accepted_tokens: ``int32`` ``(n,)``, passed exactly when ``call.rollback``:
                sequence ``i`` starts from ``initial_state[state_indices[i, a - 1]]``, ``a`` its
                entry, at least 1 and at most ``L``.
            out: Optional contiguous destination shaped like *v*.
            has_initial_state: Optional pooled prefill mask. False skips reading a slot.

        Returns:
            ``(o, final_state)``: *out* or a new ``o`` shaped like *v* in ``call.dtype``, and the
            ``float32`` state after the last step, laid out like *initial_state*; under
            ``call.pooled``, *initial_state* itself, updated in place.
        """


class KDAFwdInterface(KernelInterface):
    """Kimi Delta Attention for inference: prefill or decode over caller-owned state."""

    request = KDACall

    @abstractmethod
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
        """Run the recurrence from *initial_state* over the call's sequence.

        Every tensor is on ``call.device`` but ``cu_seqlens_cpu``, and contiguous but *q*,
        *k*, *v*, *g* and *beta*, which come in the caller's layout. Nothing is written in
        place but a state pool. Unless ``call.gate_in_kernel``,
        *g* already carries the log-space decay of each key channel; unless
        ``call.beta_sigmoid``, *beta* already carries the update strength.

        Args:
            q: ``(batch, seq_len, heads, dim_k)`` in ``call.dtype``.
            k: ``(batch, seq_len, heads, dim_k)`` in ``call.dtype``.
            v: ``(batch, seq_len, value_heads, dim_v)`` in ``call.dtype``.
            g: ``(batch, seq_len, value_heads, dim_k)`` log-space per-channel
                decay in ``call.dtype``.
            beta: ``(batch, seq_len, value_heads)`` in ``call.dtype``.
            initial_state: ``float32`` ``(n, value_heads, dim_k, dim_v)``,
                value-major ``(n, value_heads, dim_v, dim_k)`` when
                ``call.state_v_first``, or ``None`` for zero. ``n`` is the batch
                size, or the packed sequence count under ``call.varlen``.
            cu_seqlens: ``int64`` packed sequence offsets, passed exactly when
                ``call.varlen``.
            cu_seqlens_cpu: The same offsets on the CPU, or ``None``.
            A_log: ``float32`` ``(value_heads,)``, passed exactly when
                ``call.gate_in_kernel``.
            dt_bias: ``float32`` ``(value_heads * dim_k,)``, or ``None``.
            state_indices: As ``GDNFwdInterface.forward`` takes it.
            num_accepted_tokens: As ``GDNFwdInterface.forward`` takes it.

        Returns:
            As ``GDNFwdInterface.forward`` returns.
        """


@dataclasses.dataclass(frozen=True)
class GLACall(CallSpec):
    """One inference call, as the op knows it after reading its inputs."""

    batch: int = 0
    seq_len: int = 0
    heads: int = 0
    dim_k: int = 0
    dim_v: int = 0
    dtype: torch.dtype | None = None
    scale: float = 0.0
    varlen: bool = False
    # Whether the call supplies initial_state, rather than starting the recurrence from zero.
    has_initial_state: bool = False
    num_sequences: int = 0


class GLAFwdInterface(KernelInterface):
    """Gated Linear Attention (GLA) for inference: one prefill or decode step over caller-owned state."""

    request = GLACall

    @abstractmethod
    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        g: torch.Tensor,
        initial_state: torch.Tensor | None = None,
        cu_seqlens: torch.Tensor | None = None,
        cu_seqlens_cpu: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run the recurrence from *initial_state* over the call's sequence.

        Every tensor is contiguous on ``call.device`` but ``cu_seqlens_cpu``, and nothing
        is written in place.

        Args:
            q: ``(batch, seq_len, heads, dim_k)`` in ``call.dtype``.
            k: ``(batch, seq_len, heads, dim_k)`` in ``call.dtype``.
            v: ``(batch, seq_len, heads, dim_v)`` in ``call.dtype``.
            g: ``(batch, seq_len, heads, dim_k)`` log-space gate in ``call.dtype``.
            initial_state: ``float32`` ``(batch, heads, dim_k, dim_v)``, or ``None`` for zero.
            cu_seqlens: ``int64`` packed sequence offsets, passed exactly when ``call.varlen``.
            cu_seqlens_cpu: The same offsets on the CPU, or ``None``.

        Returns:
            New ``(o, final_state)``: ``o`` shaped like *v* in ``call.dtype``, and the
            ``float32`` ``(batch, heads, dim_k, dim_v)`` state after the last step.
        """


def dense_refusal(call: GLACall) -> str | None:
    """Why *call* is not a dense (not packed) call with K = V in {64, 128} in fp16 or bf16."""
    if call.varlen:
        return "serves a dense call, not a packed one"
    return extents_refusal(call)


def extents_refusal(call: GLACall) -> str | None:
    """Why the in-tree GLA kernels do not compile *call*'s head count, widths and dtype."""
    reason = head_count_refusal(call.heads) or square_state_refusal(call)
    if reason is not None:
        return reason
    if call.dtype not in (torch.float16, torch.bfloat16):
        return f"requires float16 or bfloat16, got {call.dtype}"
    return None

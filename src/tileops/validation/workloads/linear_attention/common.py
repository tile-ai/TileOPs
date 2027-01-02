"""Input values and recurrence bookkeeping shared by the linear-attention workloads.

A manifest call fixes shapes, dtypes and presence; the helpers here condition the values
the call does not determine, and resolve the sequences and state slots a reference reads.
"""

from collections.abc import Callable

import torch

from tileops.validation.workloads.numerics import (
    Custom,
    assert_close,
    assert_normalized_error,
    assert_rounded,
)
from tileops.validation.workloads.sequence_metadata import segment_lengths
from tileops.validation.workloads.workload_base import CallWorkload


def step_sizes(like: torch.Tensor) -> torch.Tensor:
    """Delta-rule step sizes in ``[0, 0.5)``, with *like*'s shape and dtype."""
    return torch.rand(like.shape, device=like.device).to(like.dtype) * 0.5


def log_gates(like: torch.Tensor) -> torch.Tensor:
    """Log-space forget gates in ``(-1, 0]``, with *like*'s shape and dtype."""
    return -torch.rand(like.shape, device=like.device).to(like.dtype)


def small(t: torch.Tensor | None, scale: float = 0.1) -> torch.Tensor | None:
    """*t* times *scale*; ``None`` stays ``None``."""
    return None if t is None else t * scale


def recurrence_verification(
    tol: float, state_tol: float, *, single_step: float | None = None, normalized: bool = False
) -> Custom:
    """``(o, final_state)`` within atol *tol* and *state_tol*, rtol *tol*; *normalized* adds
    the normalized-error bound, which rejects a cleared low-amplitude output.

    With *single_step*, one step keeps its state in FP32: the output may take one adjacent
    stored value after two FP32 reduction orders, then both meet *single_step*.
    """
    if single_step is not None:

        def validate_step(got, expected):
            assert_rounded(got[0], expected[0], atol=single_step)
            assert_close(got[1], expected[1], atol=single_step, rtol=single_step)

        return Custom(validate_step, "single-step FP32 state and one-rounding-unit output")

    def validate(got, expected):
        assert_close(got[0], expected[0], atol=tol, rtol=tol)
        assert_close(got[1], expected[1], atol=state_tol, rtol=tol)
        if normalized:
            assert_normalized_error(got, expected)

    return Custom(validate, "output and accumulated FP32 state")


def sequences(
    q: torch.Tensor, cu_seqlens: torch.Tensor | None, cu_seqlens_cpu: torch.Tensor | None
) -> tuple[list[int], list[int], list[int]]:
    """The batch row, first token and length of every sequence of a ``[B, T, ...]`` call.

    Without offsets each batch row is one sequence; with them, row 0 packs one sequence per
    offset span.
    """
    if cu_seqlens is None:
        return list(range(q.shape[0])), [0] * q.shape[0], [q.shape[1]] * q.shape[0]
    bounds = (cu_seqlens if cu_seqlens_cpu is None else cu_seqlens_cpu).tolist()
    lengths = segment_lengths(bounds)
    return [0] * len(lengths), bounds[:-1], lengths


def longest_first(
    q: torch.Tensor,
    v: torch.Tensor,
    rows: list[int],
    starts: list[int],
    lengths: list[int],
    initial_state: torch.Tensor | None,
    state_v_first: bool,
    dtype: torch.dtype,
) -> tuple[list[int], torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """The call's sequences longest first, so those still running at any step are a prefix.

    Returns the order and, in that order, each sequence's batch row, first token and length,
    and its ``[V heads, K, V]`` starting state in *dtype*: zero when *initial_state* is
    ``None``, transposed from ``[V, K]`` with *state_v_first*.
    """
    order = sorted(range(len(lengths)), key=lambda sequence: -lengths[sequence])
    row, start, length = (
        torch.tensor([values[s] for s in order], dtype=torch.long, device=q.device)
        for values in (rows, starts, lengths)
    )
    if initial_state is None:
        state = torch.zeros(
            len(order), v.shape[2], q.shape[-1], v.shape[-1], dtype=dtype, device=q.device
        )
    else:
        state = initial_state[order].to(dtype)
        state = state.transpose(-1, -2).contiguous() if state_v_first else state
    return order, row, start, length, state


def key_chunks(q, k, v, lengths, order, row, start, length, *, chunk, dtype, l2norm):
    """Each step of :func:`longest_first`'s sequences, ``chunk`` tokens at a time.

    Yields the running sequence count, their batch rows ``r`` and token indices ``t``
    (``[running, chunk]``), which of those tokens are ``valid``, that mask in *dtype*, and the
    query and key chunks ``[running, chunk, value heads, K]`` in *dtype*, L2-normalized with
    *l2norm*; value head ``h`` reads the key head its group shares.
    """
    group = v.shape[2] // q.shape[2]
    offset = torch.arange(chunk, device=q.device)
    running = len(order)
    for first in range(0, max(lengths, default=0), chunk):
        while lengths[order[running - 1]] <= first:
            running -= 1
        r = row[:running, None]
        valid = first + offset < length[:running, None]
        t = (start[:running, None] + first + offset).clamp(max=q.shape[1] - 1)
        mask = valid.to(dtype)[..., None]
        q_c = q[r, t].to(dtype).repeat_interleave(group, dim=2)
        k_c = k[r, t].to(dtype).repeat_interleave(group, dim=2)
        if l2norm:
            q_c = q_c * torch.rsqrt(q_c.square().sum(-1, keepdim=True) + 1e-6)
            k_c = k_c * torch.rsqrt(k_c.square().sum(-1, keepdim=True) + 1e-6)
        yield running, r, t, valid, mask, q_c, k_c


def in_call_order(state: torch.Tensor, order: list[int], state_v_first: bool) -> torch.Tensor:
    """The float32 states of :func:`longest_first`'s *order* back in the call's order and
    layout."""
    final = torch.empty_like(state)
    final[order] = state
    return (final.transpose(-1, -2) if state_v_first else final).float()


def read_states(pool: torch.Tensor, slots: torch.Tensor) -> torch.Tensor:
    """The states *slots* name in *pool*; a slot of -1 names none and reads zeros."""
    states = pool.new_zeros((slots.numel(), *pool.shape[1:]))
    kept = slots >= 0
    states[kept] = pool[slots[kept]]
    return states


def write_states(pool: torch.Tensor, slots: torch.Tensor, states: torch.Tensor) -> None:
    """Store ``states[i]`` in ``pool[slots[i]]``; a slot of -1 is never written."""
    kept = slots >= 0
    pool[slots[kept]] = states[kept]


def on_state_pool(
    reference: Callable[[torch.Tensor | None], tuple[torch.Tensor, torch.Tensor]],
    initial_state: torch.Tensor | None,
    state_indices: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """``(o, final_state)`` of *reference* run from *initial_state*, or, with *state_indices*,
    from the pool slots they name.

    The pool is updated in place: each sequence's slot takes its final state, and every other
    slot keeps the state it held. A slot of -1 is never written.
    """
    if state_indices is None:
        return reference(initial_state)
    slots = state_indices.long()
    o, final_state = reference(read_states(initial_state, slots))
    pool = initial_state.clone()
    write_states(pool, slots, final_state)
    return o, pool


def on_drafts(
    step: Callable[..., tuple[torch.Tensor, torch.Tensor]],
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    pool: torch.Tensor,
    cu_seqlens: torch.Tensor | None,
    cu_seqlens_cpu: torch.Tensor | None,
    state_indices: torch.Tensor,
    num_accepted_tokens: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """``(o, pool)`` of the verification of drafts on a state pool: sequence ``n`` starts from
    slot ``state_indices[n, num_accepted_tokens[n] - 1]`` and the state after its token ``t``
    goes to slot ``state_indices[n, t]``; every other slot keeps its state. A slot of -1 is
    never written, and a sequence starting from one writes none of its slots.

    ``step(q, k, v, g, beta, state)`` is one token of the recurrence, each tensor a row a
    sequence; all sequences still running step together, so a sequence's tokens see the state
    exactly as one-token decode calls leave it.
    """
    rows, starts, lengths = sequences(q, cu_seqlens, cu_seqlens_cpu)
    slots = state_indices.long()
    first = slots[torch.arange(len(lengths), device=q.device), num_accepted_tokens.long() - 1]
    state = read_states(pool, first)
    slots = slots.masked_fill((first < 0)[:, None], -1)
    pool = pool.clone()
    output = torch.empty_like(v)
    for t in range(max(lengths, default=0)):
        live = [n for n, length in enumerate(lengths) if length > t]
        n = torch.tensor(live, dtype=torch.long, device=q.device)
        r = torch.tensor([rows[i] for i in live], dtype=torch.long, device=q.device)
        c = torch.tensor([starts[i] + t for i in live], dtype=torch.long, device=q.device)
        out, state[n] = step(*(x[r, c][:, None] for x in (q, k, v, g, beta)), state[n])
        output[r, c] = out[:, 0]
        write_states(pool, slots[n, t], state[n])
    return output, pool


class GatedDeltaCall(CallWorkload):
    """A manifest call of a gated delta-rule op: Gated DeltaNet (GDN), or Kimi Delta Attention
    (KDA) with per-channel decay.

    A subclass names its recurrence (``reference``), the log gates it draws when the call
    passes them precomputed (``gates``), the ``A_log`` and ``dt_bias`` it draws when the
    kernel computes the gate (``decay_parameters``), and the call indices its recurrence
    reads beyond the shared ones (``extra_flags``).
    """

    extra_flags: tuple[str, ...] = ()

    @staticmethod
    def reference(*inputs, **flags):
        raise NotImplementedError

    @staticmethod
    def gates(like: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    @staticmethod
    def decay_parameters(a_log: torch.Tensor, dt_bias: torch.Tensor | None) -> tuple:
        raise NotImplementedError

    def gen_inputs(self):
        q, k, v, g, beta, initial_state, cu_seqlens, cu_seqlens_cpu, a_log, dt_bias, *serving = (
            super().gen_inputs()
        )
        raw_gate = self.call.indices["use_gate_in_kernel"]
        if raw_gate:
            a_log, dt_bias = self.decay_parameters(a_log, dt_bias)
        return (
            small(q),
            small(k),
            small(v),
            g if raw_gate else self.gates(g),
            beta if self.call.indices["use_beta_sigmoid_in_kernel"] else step_sizes(beta),
            small(initial_state, 0.01),
            cu_seqlens,
            cu_seqlens_cpu,
            a_log,
            dt_bias,
            *serving,
        )

    def ref_program(
        self,
        q,
        k,
        v,
        g,
        beta,
        initial_state,
        cu_seqlens,
        cu_seqlens_cpu,
        a_log,
        dt_bias,
        state_indices=None,
        num_accepted_tokens=None,
        has_initial_state=None,
    ):
        p = self.call.indices
        flags = dict(
            scale=p["scale"],
            raw_gate=p["use_gate_in_kernel"],
            beta_sigmoid=p["use_beta_sigmoid_in_kernel"],
            allow_neg_eigval=p["allow_neg_eigval"],
            l2norm=p["use_qk_l2norm_in_kernel"],
            state_v_first=p["state_v_first"],
            **{name: p[name] for name in self.extra_flags},
        )
        reference = self.reference
        if num_accepted_tokens is not None:
            return on_drafts(
                lambda *step: reference(*step, None, None, a_log, dt_bias, **flags),
                q,
                k,
                v,
                g,
                beta,
                initial_state,
                cu_seqlens,
                cu_seqlens_cpu,
                state_indices,
                num_accepted_tokens,
            )

        def run(state):
            if has_initial_state is not None:
                state = state.masked_fill(~has_initial_state[:, None, None, None], 0)
            return reference(
                q, k, v, g, beta, state, cu_seqlens, cu_seqlens_cpu, a_log, dt_bias, **flags
            )

        return on_state_pool(
            run,
            initial_state,
            state_indices,
        )

from dataclasses import dataclass

import torch

from tileops.validation.workloads.device import run_device
from tileops.validation.workloads.linear_attention.common import (
    GatedDeltaCall,
    in_call_order,
    key_chunks,
    log_gates,
    longest_first,
    sequences,
)
from tileops.validation.workloads.numerics import (
    Custom,
    assert_close,
    assert_normalized_error,
    assert_rounded,
    zeroed_input,
)
from tileops.validation.workloads.sequence_metadata import make_cu_seqlens
from tileops.validation.workloads.workload_base import WorkloadBase

__all__ = ["GDNFwdCall", "GDNFwdWorkload"]


def _decay_parameters(a_log: torch.Tensor, dt_bias: torch.Tensor) -> tuple[torch.Tensor, ...]:
    """``A_log`` and ``dt_bias`` shaped like *a_log* and *dt_bias*: log decay rates in
    ``[1, 16]`` and inverse-softplus time steps in ``[1e-3, 0.1]``."""
    rates = torch.empty_like(a_log).uniform_(1.0, 16.0)
    steps = torch.empty_like(dt_bias).uniform_(1e-3, 0.1)
    return rates.log(), steps.expm1().log()


@dataclass(eq=False)
class GDNFwdWorkload(WorkloadBase):
    """BTHD Gated DeltaNet (GDN) inference prefill or decode, equal-length or packed.

    ``sequence_lengths`` packs the rows into one ``B = 1`` token axis and makes the call
    carry ``cu_seqlens``; ``value_heads`` gives the recurrence more heads than the key
    carries, with key head ``h // (value_heads // heads)`` serving value head ``h``.
    ``l2norm``, ``raw_gate`` and ``beta_sigmoid`` hand each of Q and K, the gate and the
    step size over untransformed, and ``raw_gate`` adds ``A_log`` and ``dt_bias`` to the
    call.
    """

    batch: int
    seq_len: int
    heads: int
    dim: int
    dtype: torch.dtype
    scale: float | None = None
    has_initial_state: bool = False
    value_heads: int | None = None
    sequence_lengths: tuple[int, ...] | None = None
    l2norm: bool = False
    raw_gate: bool = False
    beta_sigmoid: bool = False
    allow_neg_eigval: bool = False
    state_v_first: bool = False

    def __post_init__(self) -> None:
        self.value_heads = self.heads if self.value_heads is None else self.value_heads

    def gen_inputs(self) -> tuple[torch.Tensor | None, ...]:
        packed = self.sequence_lengths is not None
        rows = (1, sum(self.sequence_lengths)) if packed else (self.batch, self.seq_len)
        q = torch.randn((*rows, self.heads, self.dim), device=run_device(), dtype=self.dtype) * 0.1
        k = torch.randn((*rows, self.heads, self.dim), device=run_device(), dtype=self.dtype) * 0.1
        shape = (*rows, self.value_heads, self.dim)
        v = torch.randn(shape, device=run_device(), dtype=self.dtype) * 0.1
        g = (
            torch.randn(shape[:3], device=run_device(), dtype=self.dtype)
            if self.raw_gate
            else -torch.rand(shape[:3], device=run_device(), dtype=self.dtype)
        )
        beta = (
            torch.randn(shape[:3], device=run_device(), dtype=self.dtype)
            if self.beta_sigmoid
            else torch.rand(shape[:3], device=run_device(), dtype=self.dtype) * 0.5
        )
        initial_state = (
            torch.randn(
                len(self.sequence_lengths) if packed else self.batch,
                self.value_heads,
                self.dim,
                self.dim,
                device=run_device(),
                dtype=torch.float32,
            )
            * 0.01
            if self.has_initial_state
            else None
        )
        offsets = make_cu_seqlens(self.sequence_lengths, dtype=torch.int64) if packed else None
        if self.raw_gate:
            a_log, dt_bias = _decay_parameters(
                *(torch.empty(self.value_heads, device=run_device()) for _ in range(2))
            )
            return (
                q,
                k,
                v,
                g,
                beta,
                initial_state,
                offsets,
                None if offsets is None else offsets.cpu(),
                a_log,
                dt_bias,
            )
        if not packed:
            return (
                (q, k, v, g, beta) if initial_state is None else (q, k, v, g, beta, initial_state)
            )
        return q, k, v, g, beta, initial_state, offsets, offsets.cpu()

    def ref_program(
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
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return gdn_ref(
            q,
            k,
            v,
            g,
            beta,
            initial_state,
            cu_seqlens,
            cu_seqlens_cpu,
            A_log,
            dt_bias,
            scale=self.scale,
            raw_gate=self.raw_gate,
            beta_sigmoid=self.beta_sigmoid,
            allow_neg_eigval=self.allow_neg_eigval,
            l2norm=self.l2norm,
            state_v_first=self.state_v_first,
        )

    def verification(self, *inputs):
        return gated_verification(
            inputs,
            l2norm=self.l2norm,
            state_v_first=self.state_v_first,
        )


class GDNFwdCall(GatedDeltaCall):
    """A manifest call sharing the focused workload's FP32 recurrence and verification."""

    gates = staticmethod(log_gates)
    decay_parameters = staticmethod(_decay_parameters)

    def gen_inputs(self):
        inputs = super().gen_inputs()
        if not self.call.case_id.startswith("qwen3.6-27b-dec-padded-"):
            return inputs
        # vLLM's hybrid cache leaves four heads' worth of space between slots.
        pool = inputs[5]
        storage = pool.new_empty((pool.shape[0], 52, *pool.shape[2:]))
        return (*inputs[:5], storage[:, :48].copy_(pool), *inputs[6:])

    @staticmethod
    def reference(*inputs, **flags):
        return gdn_ref(*inputs, **flags)

    def verification(self, *inputs):
        p = self.call.indices
        return gated_verification(
            inputs,
            l2norm=p["use_qk_l2norm_in_kernel"],
            state_v_first=p["state_v_first"],
        )


def gdn_ref(
    q,
    k,
    v,
    g,
    beta,
    initial_state=None,
    cu_seqlens=None,
    cu_seqlens_cpu=None,
    a_log=None,
    dt_bias=None,
    *,
    scale=None,
    raw_gate=False,
    beta_sigmoid=False,
    allow_neg_eigval=False,
    l2norm=False,
    state_v_first=False,
):
    """``(o, final_state)`` of the gated delta rule over the sequences the call's offsets
    bound: an FP32 step per token for a decode call, else exact FP64 chunks."""
    scale = q.shape[-1] ** -0.5 if scale is None else scale
    rows, starts, lengths = sequences(q, cu_seqlens, cu_seqlens_cpu)
    if raw_gate:
        g = -torch.exp(a_log) * torch.nn.functional.softplus(g.float() + dt_bias)
    if beta_sigmoid:
        beta = torch.sigmoid(beta.float()) * (2.0 if allow_neg_eigval else 1.0)
    longest = max(lengths, default=0)
    chunk, dtype = (1, torch.float32) if longest <= 1 else (64, torch.float64)
    order, row, start, length, state = longest_first(
        q, v, rows, starts, lengths, initial_state, state_v_first, dtype
    )
    output = torch.empty_like(v)
    inclusive = torch.ones(chunk, chunk, dtype=torch.bool, device=q.device).tril()
    strict = inclusive.tril(-1)
    for running, r, t, valid, mask, q_c, k_c in key_chunks(
        q, k, v, lengths, order, row, start, length, chunk=chunk, dtype=dtype, l2norm=l2norm
    ):
        live = state[:running]
        if chunk == 1:
            q_t, k_t = q_c[:, 0] * scale, k_c[:, 0]
            decay = g[r, t][:, 0].float().exp()
            old_value = torch.einsum("nhkv,nhk->nhv", live, k_t)
            value = beta[r, t][:, 0].float().unsqueeze(-1) * (
                v[r, t][:, 0].float() - decay.unsqueeze(-1) * old_value
            )
            live = decay[..., None, None] * live + k_t.unsqueeze(-1) * value.unsqueeze(-2)
            out = torch.einsum("nhk,nhkv->nhv", q_t, live)[:, None]
        else:
            # Padding carries no key, value or step size and no decay, so it leaves the state.
            q_c, k_c = (x.transpose(1, 2) for x in (q_c * scale, k_c * mask[..., None]))
            v_c = (v[r, t].to(dtype) * mask[..., None]).transpose(1, 2)
            log_decay = (g[r, t].to(dtype) * mask).transpose(1, 2).cumsum(-1)
            step = (beta[r, t].to(dtype) * mask).transpose(1, 2)
            gap = log_decay[..., :, None] - log_decay[..., None, :]
            system = (
                step[..., None]
                * gap.masked_fill(~strict, -torch.inf).exp()
                * (k_c @ k_c.transpose(-1, -2))
            )
            rhs = step[..., None] * (v_c - log_decay.exp()[..., None] * (k_c @ live))
            written = torch.linalg.solve_triangular(system, rhs, upper=False, unitriangular=True)
            attention = gap.masked_fill(~inclusive, -torch.inf).exp() * (
                q_c @ k_c.transpose(-1, -2)
            )
            out = (log_decay.exp()[..., None] * (q_c @ live) + attention @ written).transpose(1, 2)
            carry = (log_decay[..., -1:] - log_decay).exp()[..., None]
            live = (
                log_decay[..., -1].exp()[..., None, None] * live
                + (k_c * carry).transpose(-1, -2) @ written
            )
        state[:running] = live
        output[r.expand_as(t)[valid], t[valid]] = out[valid].to(q.dtype)
    return output, in_call_order(state, order, state_v_first)


def gated_verification(
    inputs,
    *,
    l2norm=False,
    state_v_first=False,
):
    q = inputs[0]
    if q.shape[1] == 1:
        tol = 6e-7 if q.dtype == torch.float16 else 1e-7
        if q.shape[-1] == 64:
            tol = 1e-5
        if state_v_first or l2norm:
            tol = 4e-8
        output_atol, state_atol, rtol = tol, tol, tol
    else:
        output_atol = rtol = 1e-3 if q.dtype == torch.float16 else 1.6e-2
        state_atol = (
            1e-4
            if q.shape[1] == 64
            and q.shape[-1] == 128
            and all(value is None for value in inputs[5:])
            else output_atol
        )

    def validate(got, expected):
        compare_output = assert_rounded if q.shape[1] == 1 else assert_close
        compare_output(got[0], expected[0], atol=output_atol, rtol=rtol)
        assert_close(got[1], expected[1], atol=state_atol, rtol=rtol)
        if q.shape[1] != 1:
            # The absolute bounds can exceed small outputs; the normalized-error bound
            # rejects a cleared tensor.
            assert_normalized_error(got, expected)

    controls = ()
    if q.shape[1] == 1:
        controls = (zeroed_input(0, "query-zeroed"),)
        # A single token from zero state does not depend on the gate.
        if len(inputs) > 5 and inputs[5] is not None:
            controls += (zeroed_input(3, "gate-zeroed"),)
    return Custom(
        validate,
        "output and FP32 recurrence state, including input transforms",
        controls=controls,
    )

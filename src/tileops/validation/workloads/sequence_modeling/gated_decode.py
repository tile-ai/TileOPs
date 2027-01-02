"""Torch references with the gated decoder's explicit BF16 storage boundaries."""

import torch
import torch.nn.functional as F

from tileops.validation.workloads.numerics import (
    Custom,
    assert_close,
    assert_normalized_error,
    reference_tolerance,
    zeroed_input,
)
from tileops.validation.workloads.workload_base import CallWorkload


def _bf(x):
    return x.to(torch.bfloat16)


def _linear(x, weight):
    return _bf(x.float() @ weight.float().T)


def _inject(branch, residual, logits):
    gate = _bf(torch.sigmoid(logits.float()))
    gate = _bf(gate.float() * 2)
    update = _bf(gate.float().unsqueeze(-1) * branch.float().unsqueeze(1))
    return _bf(residual.float() + update.flatten(1).float())


class GatedResidualMixWorkload(CallWorkload):
    """Grouped normalization, low-rank mixing and raw injection logits."""

    def gen_inputs(self):
        residual, norm_weight, joint, up = super().gen_inputs()
        return residual, norm_weight * 0.1, joint * 0.01, up * 0.02

    def _normalize(self, residual, norm_weight):
        """Each stream's RMSNorm with ``1 + norm_weight``, rounded to BF16."""
        x = residual.float().view(residual.shape[0], *norm_weight.shape)
        inv = torch.rsqrt(x.square().mean(-1, keepdim=True) + self.arguments()["eps"])
        return _bf(x * inv * (1 + norm_weight.float())).view(residual.shape)

    def ref_program(self, residual, norm_weight, joint_weight, up_weight):
        b = residual.shape[0]
        s, d = norm_weight.shape
        r = up_weight.shape[1]
        n = self._normalize(residual, norm_weight)
        down = _bf(F.silu(_linear(n, joint_weight[:r]).float()))
        mix = _bf(torch.sigmoid(_linear(down, up_weight).float()))
        products = _bf(mix.float() * n.float())
        mixed = _bf(products.view(b, s, d).float().mean(1))
        return mixed, _linear(n, joint_weight[r:])

    def torch_program(self, residual, norm_weight, joint_weight, up_weight):
        b = residual.shape[0]
        s, d = norm_weight.shape
        r = up_weight.shape[1]
        normed = self._normalize(residual, norm_weight)
        low = F.silu(F.linear(normed, joint_weight[:r]))
        mix = torch.sigmoid(F.linear(low, up_weight))
        mixed = (mix * normed).view(b, s, d).mean(1)
        return mixed, F.linear(normed, joint_weight[r:])


class GatedResidualProjectionWorkload(CallWorkload):
    """Linear branch projection followed by gated residual injection."""

    def gen_inputs(self):
        x, weight, residual, logits = super().gen_inputs()
        return x, weight * 0.01, residual, logits

    def ref_program(self, branch, weight, residual, logits):
        return _inject(_linear(branch, weight), residual, logits)

    def torch_program(self, branch, weight, residual, logits):
        projected = F.linear(branch, weight)
        gates = torch.sigmoid(logits) * 2
        return residual + (gates.unsqueeze(-1) * projected.unsqueeze(1)).flatten(1)


class MoEResidualMergeWorkload(CallWorkload):
    """Shared sigmoid gate, routed sum and residual injection."""

    def ref_program(self, shared, routed, shared_logit, logits, residual):
        gate = _bf(torch.sigmoid(shared_logit.float()))
        branch = _bf(routed.float() + _bf(shared.float() * gate.float()).float())
        return _inject(branch, residual, logits)

    def torch_program(self, shared, routed, shared_logit, logits, residual):
        branch = routed + shared * torch.sigmoid(shared_logit)
        gates = torch.sigmoid(logits) * 2
        return residual + (gates.unsqueeze(-1) * branch.unsqueeze(1)).flatten(1)


class FusedGatedDeltaNetDecodeWorkload(CallWorkload):
    """A projected GDN step, including both observable mutable states."""

    def verification(self, *inputs):
        def validate(got, expected):
            for actual, target in zip(got[:2], expected[:2], strict=True):
                assert_close(actual, target, **reference_tolerance(torch.bfloat16))
            # BF16 projection rounding propagates into the FP32 recurrence. Bound
            # both its elementwise error and its energy-relative error.
            assert_close(got[2], expected[2], atol=1e-4, rtol=1e-3)
            assert_normalized_error(got[2], expected[2], bound=1e-6)

        return Custom(
            validate,
            "BF16 projected output/history and FP32 recurrence with projection rounding",
            controls=(
                zeroed_input(0, "input-zeroed"),
                zeroed_input(4, "recurrent-state-zeroed"),
            ),
        )

    def gen_inputs(self):
        x, weight, conv_w, conv, state, a_log, dt_bias, norm = super().gen_inputs()
        return (
            x * 0.1,
            weight * 0.02,
            conv_w * 0.2,
            conv * 0.1,
            state * 0.01,
            a_log * 0.1,
            dt_bias,
            norm,
        )

    def ref_program(
        self, x, in_weight, conv_weight, conv_state, state, a_log, dt_bias, norm_weight
    ):
        return self._step(
            _linear(x, in_weight),
            conv_weight,
            conv_state.clone(),
            state.clone(),
            a_log,
            dt_bias,
            norm_weight,
        )

    def torch_program(
        self, x, in_weight, conv_weight, conv_state, state, a_log, dt_bias, norm_weight
    ):
        return self._step(
            F.linear(x, in_weight), conv_weight, conv_state, state, a_log, dt_bias, norm_weight
        )

    def _step(self, proj, conv_weight, conv_state, state, a_log, dt_bias, norm_weight):
        b, hv, k, _ = state.shape
        c = conv_weight.shape[0]
        hq = (c - hv * k) // (2 * k)
        raw, z, beta, a = proj.split((c, hv * k, hv, hv), -1)
        history = torch.cat((conv_state, raw.unsqueeze(-1)), -1)
        convolved = (history.float() * conv_weight.float()).sum(-1)
        mixed = _bf(F.silu(convolved))
        conv_state.copy_(history[..., 1:])
        q, key, v = mixed.split((hq * k, hq * k, hv * k), -1)
        q, key = q.view(b, hq, k).float(), key.view(b, hq, k).float()
        q = q * torch.rsqrt(q.square().sum(-1, keepdim=True) + 1e-6) * k**-0.5
        key = key * torch.rsqrt(key.square().sum(-1, keepdim=True) + 1e-6)
        q, key = q.repeat_interleave(hv // hq, 1), key.repeat_interleave(hv // hq, 1)
        decay = torch.exp(-torch.exp(a_log) * F.softplus(a.float() + dt_bias))
        decayed = state * decay[..., None, None]
        old = (decayed * key[..., :, None]).sum(-2)
        delta = torch.sigmoid(beta.float())[..., None] * (v.view(b, hv, k).float() - old)
        state.copy_(decayed + key[..., :, None] * delta[..., None, :])
        out = _bf((state * q[..., :, None]).sum(-2))
        inv = torch.rsqrt(out.float().square().mean(-1, keepdim=True) + self.arguments()["eps"])
        gated = _bf(
            out.float()
            * inv
            * norm_weight.view(hv, k).float()
            * torch.sigmoid(z.view(b, hv, k).float())
        ).view(b, hv * k)
        return gated, conv_state, state


class IndexedMoEResidualWorkload(CallWorkload):
    """Routed experts with a shared final slot and gated residual injection."""

    def gen_inputs(self):
        x, gu, down, weights, ids, shared, logits, residual = super().gen_inputs()
        return x, gu * 0.02, down * 0.02, weights.softmax(-1), ids, shared, logits, residual

    def ref_program(self, x, gate_up, down, weights, ids, shared_logit, logits, residual):
        projected = (gate_up[ids].float() @ x[:, None, :, None].float()).squeeze(-1)
        gate, up = projected.chunk(2, -1)
        mid = _bf(F.silu(gate) * up)
        routes = _bf((down[ids].float() @ mid.float().unsqueeze(-1)).squeeze(-1))
        routed = _bf(torch.bmm(weights.unsqueeze(1), routes.float()).squeeze(1))
        gate, up = _linear(x, gate_up[-1]).chunk(2, -1)
        shared = _linear(_bf(F.silu(gate.float()) * up.float()), down[-1])
        branch = routed + shared * torch.sigmoid(shared_logit)
        return _inject(branch, residual, logits)

    def torch_program(self, x, gate_up, down, weights, ids, shared_logit, logits, residual):
        projected = (gate_up[ids] @ x[:, None, :, None]).squeeze(-1)
        gate, up = projected.chunk(2, -1)
        mid = F.silu(gate) * up
        routes = (down[ids] @ mid.unsqueeze(-1)).squeeze(-1)
        routed = _bf(torch.bmm(weights.unsqueeze(1), routes.float()).squeeze(1))
        gate, up = F.linear(x, gate_up[-1]).chunk(2, -1)
        shared = F.linear(F.silu(gate) * up, down[-1])
        return _inject(routed + shared * torch.sigmoid(shared_logit), residual, logits)


class IndexedAttentionDecodeWorkload(CallWorkload):
    """Append one row and gather the selected keys in slot order."""

    def _select(self, k, v, blocks, position, k_cache, v_cache):
        batch = torch.arange(k.shape[0], device=k.device)
        k_cache[batch, position] = k
        v_cache[batch, position] = v
        lanes = torch.arange(4, device=k.device)
        rows = (blocks.long().unsqueeze(-1) * 4 + lanes).flatten(1)
        live = (rows >= 0) & (rows <= position[:, None])
        rows = rows.masked_fill(~live, 0)

        def gather(cache):
            selected = cache[batch[:, None], rows]
            return selected.masked_fill(~live[..., None, None], 0).transpose(1, 2)

        return gather(k_cache), gather(v_cache), live[:, None, None, :]

    def ref_program(self, q, k, v, gate, blocks, position, k_cache, v_cache):
        keys, values = k_cache.clone(), v_cache.clone()
        key, value, live = self._select(k, v, blocks, position, keys, values)
        groups = q.shape[1] // k.shape[1]
        queries = q.float().unflatten(1, (k.shape[1], groups))
        scores = (queries @ key.float().transpose(-1, -2)) * q.shape[-1] ** -0.5
        weights = scores.masked_fill(~live, -torch.inf).softmax(-1).masked_fill(~live, 0)
        attended = _bf(weights @ value.float()).flatten(1, 2)
        return attended * _bf(torch.sigmoid(gate.float())), keys, values

    def torch_program(self, q, k, v, gate, blocks, position, k_cache, v_cache):
        key, value, live = self._select(k, v, blocks, position, k_cache, v_cache)
        attended = F.scaled_dot_product_attention(
            q.unsqueeze(2), key, value, attn_mask=live, enable_gqa=True
        )
        return attended.squeeze(2) * torch.sigmoid(gate), k_cache, v_cache

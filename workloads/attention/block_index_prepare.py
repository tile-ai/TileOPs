"""Independent normalization, rotation and ring-state oracle for block-indexer preparation."""

import torch

from workloads.numerics import Custom, reference_tolerance
from workloads.workload_base import CallWorkload


def block_index_prepare(
    q,
    raw_key,
    q_weight,
    k_weight,
    positions,
    cos_sin,
    raw_ring,
    block_keys,
    eps,
    *,
    precision=torch.float64,
):
    """One token per request; mutate only its raw slot and a block it completes.

    The reference computes norm statistics in FP64; the torch timing program uses FP32.
    Both preserve the model's BF16 pool, norm and individual rotary-product boundaries.
    """

    def normalized_rotated(x, weight, rows):
        xf = x.to(precision)
        normalized = (
            xf * torch.rsqrt(xf.square().mean(-1, keepdim=True) + eps) * (1 + weight.to(precision))
        ).to(x.dtype)
        r = cos_sin.shape[1]
        c, s = cos_sin[rows].to(x.dtype).chunk(2, dim=-1)
        c, s = torch.cat((c, c), -1)[:, None], torch.cat((s, s), -1)[:, None]
        a, b = normalized[..., :r].chunk(2, dim=-1)
        leading = normalized[..., :r] * c + torch.cat((-b, a), -1) * s
        return torch.cat((leading, normalized[..., r:]), -1)

    query = normalized_rotated(q, q_weight, positions)
    batch, ratio = raw_ring.shape[:2]
    b = torch.arange(batch, device=q.device)
    raw_ring[b, positions % ratio] = raw_key
    # Pool every request in torch; only completed blocks are committed. This fixed-shape
    # program has no device-to-host reads and can be timed under CUDA graph replay.
    v0, v1, v2, v3 = raw_ring.float().unbind(1)
    mean = ((v0 + v2) + (v1 + v3)) * 0.25
    key = normalized_rotated(mean.to(q.dtype)[:, None], k_weight, positions // ratio * ratio)[:, 0]
    if block_keys.shape[1]:
        row = (positions // ratio).clamp_max(block_keys.shape[1] - 1)
        block_keys[b, row] = torch.where(
            ((positions + 1) % ratio == 0)[:, None], key, block_keys[b, row]
        )
    ends = ((positions + 1) // ratio).int()[:, None]
    tail = torch.where(((positions + 1) % ratio != 0)[:, None], ends, -1)
    return query, torch.zeros_like(ends), ends, tail


def block_index_prepare_result(subject, *inputs):
    """Include both mutated caches in the observable result."""
    return (*subject(*inputs), inputs[6], inputs[7])


class BlockIndexPrepareCall(CallWorkload):
    """Manifest inputs with outputs and complete cache effects checked together."""

    def ref_program(self, *inputs):
        args = (*inputs[:6], inputs[6].clone(), inputs[7].clone())
        return (*block_index_prepare(*args, self.call.params["eps"]), args[6], args[7])

    def torch_program(self, *inputs):
        return (
            *block_index_prepare(*inputs, self.call.params["eps"], precision=torch.float32),
            inputs[6],
            inputs[7],
        )

    def verification(self, *inputs):
        ring_before, blocks_before = inputs[6].clone(), inputs[7].clone()

        def validate(got, expected):
            for i, (actual, reference) in enumerate(zip(got, expected, strict=True)):
                if i in (0, 5):
                    torch.testing.assert_close(
                        actual, reference, **reference_tolerance(torch.bfloat16)
                    )
                else:
                    torch.testing.assert_close(actual, reference, rtol=0, atol=0)
            # Every cache element not written by this step must remain bitwise unchanged.
            positions = inputs[4].tolist()
            for b, p in enumerate(positions):
                ring, blocks = got[4][b], got[5][b]
                for slot in range(ring.shape[0]):
                    if slot != p % ring.shape[0]:
                        assert torch.equal(
                            ring[slot].view(torch.int16), ring_before[b, slot].view(torch.int16)
                        )
                keep = torch.ones(blocks.shape[0], dtype=torch.bool, device=blocks.device)
                if (p + 1) % ring.shape[0] == 0:
                    keep[p // ring.shape[0]] = False
                assert torch.equal(
                    blocks[keep].view(torch.int16), blocks_before[b, keep].view(torch.int16)
                )

        return Custom(validate, "queries, device bounds, raw ring and completed-block cache")

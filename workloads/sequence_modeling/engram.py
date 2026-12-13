import torch
import torch.nn.functional as F

from workloads.device import run_device
from workloads.numerics import Exact, zeroed_input
from workloads.workload_base import WorkloadBase

__all__ = [
    "CONV_KERNEL_SIZE",
    "EngramGateConvBwdWorkload",
    "EngramGateConvFwdWorkload",
    "engram_gate_conv_fwd_torch",
    "ref_engram_gate_conv_bwd",
]


CONV_KERNEL_SIZE = 4


class _EngramGateConvWorkload(WorkloadBase):
    """The forward inputs of a GateConv over ``[M, seq_len, d]`` tokens."""

    def __init__(self, M, seq_len, d, dtype, eps=1e-6):
        self.M = M
        self.seq_len = seq_len
        self.d = d
        self.dtype = dtype
        self.eps = eps

    def gen_inputs(self) -> tuple[torch.Tensor, ...]:
        H = torch.randn(self.M, self.seq_len, self.d, dtype=self.dtype, device=run_device())
        k = torch.randn(self.M, self.seq_len, self.d, dtype=self.dtype, device=run_device()) * 0.1
        v = torch.randn(self.M, self.seq_len, self.d, dtype=self.dtype, device=run_device()) * 0.1
        rms_w_h = torch.ones(self.d, dtype=self.dtype, device=run_device())
        rms_w_v = torch.ones(self.d, dtype=self.dtype, device=run_device())
        conv_w = torch.randn(CONV_KERNEL_SIZE, self.d, dtype=self.dtype, device=run_device()) * 0.02
        return H, k, v, rms_w_h, rms_w_v, conv_w


class EngramGateConvFwdWorkload(_EngramGateConvWorkload):
    def ref_program(self, H, k, v, rms_w_h, rms_w_v, conv_w):
        return engram_gate_conv_fwd_torch(H, k, v, rms_w_h, rms_w_v, conv_w, self.eps)

    def verification(self, *inputs):
        atol = 0.1 if inputs[0].dtype == torch.float16 else 0.2
        return Exact(controls=(zeroed_input(0, "first-input-zeroed"),), atol=atol, rtol=0.1)


class EngramGateConvBwdWorkload(_EngramGateConvWorkload):
    def gen_inputs(self) -> tuple[torch.Tensor, ...]:
        """The output gradient, the forward inputs, and the intermediates the reference
        forward saves."""
        forward_inputs = super().gen_inputs()
        dY = torch.randn(self.M, self.seq_len, self.d, dtype=self.dtype, device=run_device()) * 0.1
        _, *saved = engram_gate_conv_fwd_torch(*forward_inputs, self.eps)
        return (dY, *forward_inputs, *saved)

    def ref_program(self, *inputs):
        """The gradients from ``(dY, H, k, v, rms_w_h, rms_w_v, conv_w)`` and the saved
        ``(vhat, alpha, rrms_h, rrms_k, rrms_v)``."""
        return ref_engram_gate_conv_bwd(*inputs, self.eps)

    def verification(self, *inputs):
        atol = 0.2 if inputs[0].dtype == torch.float16 else 0.3
        return Exact(controls=(zeroed_input(0, "first-input-zeroed"),), atol=atol, rtol=0.2)


def _rmsnorm(x, w, eps=1e-6):
    """Returns (normed, rrms)."""
    x_f = x.float()
    rrms = (x_f**2).mean(dim=-1, keepdim=True).add(eps).rsqrt()
    normed = x_f * rrms * w.float()
    return normed, rrms.squeeze(-1)


def engram_gate_conv_fwd_torch(H, k, v, rms_w_h, rms_w_v, conv_w, eps=1e-6):
    """PyTorch reference for Engram GateConv forward."""
    M, T, d = H.shape

    h_norm, rrms_h = _rmsnorm(H, rms_w_h, eps)
    k_norm, rrms_k = _rmsnorm(k, rms_w_h, eps)

    dot = (h_norm * k_norm).sum(dim=-1, keepdim=True)
    alpha = torch.sigmoid(dot / (d**0.5))

    v_hat = alpha * v.float()

    v_hat_norm, rrms_v = _rmsnorm(v_hat.to(H.dtype), rms_w_v, eps)

    v_perm = v_hat_norm.float().permute(0, 2, 1)
    v_padded = F.pad(v_perm, (conv_w.shape[0] - 1, 0))
    conv_w_expanded = conv_w.float().T.unsqueeze(1)
    conv_out = F.conv1d(v_padded, conv_w_expanded, groups=d).permute(0, 2, 1)

    Y = F.silu(conv_out) + v_hat.float()

    return (
        Y.to(H.dtype),
        v_hat.to(H.dtype),
        alpha.squeeze(-1).float(),
        rrms_h.float(),
        rrms_k.float(),
        rrms_v.float(),
    )


def ref_engram_gate_conv_bwd(
    dY, H, k, v, rms_w_h, rms_w_v, conv_w, vhat, alpha, rrms_h, rrms_k, rrms_v, eps=1e-6
):
    """PyTorch reference backward via autograd."""
    M, T, d = H.shape

    H_ag = H.float().detach().requires_grad_(True)
    k_ag = k.float().detach().requires_grad_(True)
    v_ag = v.float().detach().requires_grad_(True)
    w_h_ag = rms_w_h.float().detach().requires_grad_(True)
    w_v_ag = rms_w_v.float().detach().requires_grad_(True)
    cw_ag = conv_w.float().detach().requires_grad_(True)

    h_norm, _ = _rmsnorm(H_ag, w_h_ag, eps)
    k_norm, _ = _rmsnorm(k_ag, w_h_ag, eps)

    dot = (h_norm * k_norm).sum(dim=-1, keepdim=True)
    alpha_ag = torch.sigmoid(dot / (d**0.5))
    v_hat_ag = alpha_ag * v_ag
    v_hat_norm, _ = _rmsnorm(v_hat_ag, w_v_ag, eps)

    v_perm = v_hat_norm.permute(0, 2, 1)
    v_padded = F.pad(v_perm, (conv_w.shape[0] - 1, 0))
    cw_expanded = cw_ag.T.unsqueeze(1)
    conv_out = F.conv1d(v_padded, cw_expanded, groups=d).permute(0, 2, 1)
    Y_ag = F.silu(conv_out) + v_hat_ag

    # On this thread, not autograd's engine thread: a benchmark timing this
    # reference cannot attribute kernels launched where its iteration id was
    # never pushed. Same gradients either way.
    with torch.autograd.set_multithreading_enabled(False):
        Y_ag.backward(dY.float())

    return (
        H_ag.grad.to(H.dtype),
        k_ag.grad.to(H.dtype),
        v_ag.grad.to(H.dtype),
        w_h_ag.grad,
        w_v_ag.grad,
        cw_ag.grad,
    )

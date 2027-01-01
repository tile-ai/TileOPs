"""What the linear-attention kernels share: the calls they refuse and their state argument."""

import torch

from tileops.contracts.linear_attention import DeltaNetCall, GDNCall, GLACall, KDACall


def head_count_refusal(*counts: int) -> str | None:
    """Why these head counts are not served, or ``None``: each is 1 or even."""
    for count in counts:
        if count != 1 and count % 2:
            return f"requires an even head count or a single head, got {count}"
    return None


def square_state_refusal(call: DeltaNetCall | GDNCall | KDACall | GLACall) -> str | None:
    """Why this state is not served, or ``None``: it is square, 64 or 128 wide."""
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


def kda_refusal(call: KDACall) -> str | None:
    """Why no Kimi Delta Attention kernel of TileOPs serves this call, or ``None``.

    Every implementation asks this first, then refuses the lengths, widths and state
    layouts it does not serve.
    """
    reason = unsupported_refusal(
        ("use_beta_sigmoid_in_kernel=True", call.beta_sigmoid),
        ("allow_neg_eigval=True", call.allow_neg_eigval),
    ) or head_count_refusal(call.heads, call.value_heads)
    if reason is not None:
        return reason
    if call.value_heads % call.heads != 0:
        return f"requires HV a multiple of H, got {call.value_heads} and {call.heads}"
    # The chunk-local half stages the value tile in buffers sized for a key tile.
    return square_state_refusal(call)


def gla_refusal(call: GLACall) -> str | None:
    """Why TileOPs' GLA kernels do not compile *call*'s head count, widths and dtype."""
    reason = head_count_refusal(call.heads) or square_state_refusal(call)
    if reason is not None:
        return reason
    if call.dtype not in (torch.float16, torch.bfloat16):
        return f"requires float16 or bfloat16, got {call.dtype}"
    return None


def gla_dense_refusal(call: GLACall) -> str | None:
    """Why *call* is not a dense (not packed) call with K = V in {64, 128} in fp16 or bf16."""
    if call.varlen:
        return "serves a dense call, not a packed one"
    return gla_refusal(call)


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

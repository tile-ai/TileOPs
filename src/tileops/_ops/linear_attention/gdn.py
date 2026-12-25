from collections.abc import Mapping
from typing import ClassVar

import torch

from tileops._kernels.constants import VECTOR_ACCESS_BYTES
from tileops._kernels.kernel_base import Kernel, KernelInterface
from tileops._kernels.linear_attention import (
    GDNCall,
    GDNChunkPrefillFwdKernel,
    GDNColumnDecodeKernel,
    GDNDenseDecodeFwdKernel,
    GDNDensePrefillFwdKernel,
    GDNFwdInterface,
    GDNSplitPrefillFwdKernel,
)
from tileops._ops.linear_attention._delta_rule import _GatedDeltaRuleFwdOp
from tileops.backend import Target

__all__ = ["GDNFwdOp"]


class GDNFwdOp(_GatedDeltaRuleFwdOp):
    """Gated DeltaNet (GDN) inference forward; updates a state pool in place given slot indices.

    One interface covers prefill and decode and always returns ``(o, final_state)``, as FLA
    does with ``output_final_state=True``: an inference caller needs the state to continue
    the recurrence. ``T == 1`` is decode rather than a separate public Op.

    The in-tree kernels serve a 64- or 128-wide square state in either
    layout, with ``HV`` a multiple of ``H``, an even or single head count, and
    any combination of the three input transforms. Prefill runs on SM89 and
    SM90, equal-length or packed, with a sequence that is not a whole number
    of 64-token chunks. On SM89, shared memory holds the offsets of at most
    703 packed sequences over a 128-wide state. Decode runs on SM80, SM89 and
    SM90: one token per sequence, which takes no ``cu_seqlens``, or, with
    ``num_accepted_tokens``, each sequence's tokens, equal-length or packed,
    one after another on the state it keeps in registers. A state pool
    (``state_indices``) is served by decode and by SM90 prefill, one state a
    sequence; with ``num_accepted_tokens``, decode keeps one a token. A
    packed sequence of more tokens than ``state_indices`` holds slots breaks
    the call's contract, which no check enforces; the in-tree kernel may then
    write states outside that sequence's slots and leaves its outputs
    undefined. Other calls need an external target implementation.
    """

    kernel_types: ClassVar[Mapping[str, type[Kernel]]] = {
        "gdn_dense_decode": GDNDenseDecodeFwdKernel,
        "gdn_column_decode": GDNColumnDecodeKernel,
        "gdn_dense_prefill": GDNDensePrefillFwdKernel,
        "gdn_chunk_prefill": GDNChunkPrefillFwdKernel,
        "gdn_split_prefill": GDNSplitPrefillFwdKernel,
    }
    interfaces: ClassVar[Mapping[str, type[KernelInterface]]] = {"gdn": GDNFwdInterface}

    def __init__(
        self,
        scale: float | None = None,
        use_qk_l2norm_in_kernel: bool = False,
        use_beta_sigmoid_in_kernel: bool = False,
        allow_neg_eigval: bool = False,
        state_v_first: bool = False,
        use_gate_in_kernel: bool = False,
        *,
        validate_inputs: bool = False,
        target: Target = None,
    ) -> None:
        """Fix recurrence semantics; tensor metadata comes from each call.

        Args:
            scale: Query scale, or ``None`` for ``K**-0.5`` (K the key head dim).
            use_qk_l2norm_in_kernel: Normalize Q and K internally.
            use_beta_sigmoid_in_kernel: Treat ``beta`` as raw logits and apply
                sigmoid internally.
            allow_neg_eigval: Compute ``2 * sigmoid(beta)`` instead of
                ``sigmoid(beta)``. Valid only with
                ``use_beta_sigmoid_in_kernel=True``.
            state_v_first: Use value-major recurrent state layout
                ``[N, HV, V, K]`` instead of key-major ``[N, HV, K, V]``.
            use_gate_in_kernel: Treat ``g`` as a raw gate and internally
                compute ``-exp(A_log) * softplus(g + dt_bias)``. Otherwise,
                ``g`` must already contain the log-space decay.
            validate_inputs: Check on the CPU that ``cu_seqlens`` (and
                ``cu_seqlens_cpu``) start at 0, never decrease, end at ``S`` and, with
                ``num_accepted_tokens``, hold no sequence longer than a ``state_indices`` row,
                and that ``state_indices`` and ``num_accepted_tokens`` lie in their manifest
                ranges.
                It synchronizes the device; leave it off under CUDA Graph capture.
            target: Which set of kernels serves this op — a target name, ``BUILTIN``
                for the in-tree kernels, or ``None`` to decide from the input device.
        """
        self.scale = scale
        self.use_qk_l2norm_in_kernel = use_qk_l2norm_in_kernel
        self.use_beta_sigmoid_in_kernel = use_beta_sigmoid_in_kernel
        self.allow_neg_eigval = allow_neg_eigval
        self.state_v_first = state_v_first
        self.use_gate_in_kernel = use_gate_in_kernel
        self.validate_inputs = validate_inputs
        super().__init__(target=target)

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
        *,
        state_indices: torch.Tensor | None = None,
        num_accepted_tokens: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run prefill or decode and return ``(o, final_state)``.

        ``q``, ``k``, ``v``, ``g`` and ``beta`` may be token-strided, as the columns of a fused
        projection are. SM90 prefill reads them in place when each token's row is contiguous
        and the tokens lie a whole number of 16-byte vectors apart, at least a row; every other
        call and layout reads packed copies.

        Args:
            q: Queries, $[B \\times S \\times H \\times K]$, ``float16`` or ``bfloat16``.
            k: Keys, $[B \\times S \\times H \\times K]$, same dtype as ``q``.
            v: Values, $[B \\times S \\times \\mathit{HV} \\times V]$, same dtype as ``q``.
            g: Log-space decay, or the raw gate under ``use_gate_in_kernel``,
                $[B \\times S \\times \\mathit{HV}]$, same dtype as ``q``.
            beta: Post-sigmoid update strength, or raw logits under
                ``use_beta_sigmoid_in_kernel``, $[B \\times S \\times \\mathit{HV}]$, same dtype
                as ``q``.
            initial_state: ``float32`` starting state, or ``None``:
                $[N \\times \\mathit{HV} \\times K \\times V]$, or
                $[N \\times \\mathit{HV} \\times V \\times K]$ under ``state_v_first``.
            cu_seqlens: ``int64`` offsets of the packed sequences, $[N + 1]$, or ``None`` for
                equal-length input. Requires $B = 1$.
            cu_seqlens_cpu: The same offsets on the CPU, or ``None``. Requires ``cu_seqlens``.
            A_log: ``float32`` decay parameter, $[\\mathit{HV}]$. Required under
                ``use_gate_in_kernel``.
            dt_bias: ``float32`` gate bias, $[\\mathit{HV}]$. Required under
                ``use_gate_in_kernel``.
            state_indices: ``int32`` slots of a state pool, or ``None``. With it,
                ``initial_state`` is the pool, $[P \\times \\mathit{HV} \\times \\ldots]$, updated in
                place. Single-step decode can access packed slots separated by padding
                directly when the slot stride is a multiple of 16 bytes.
                $[N]$ gives the slot each sequence starts from and ends in; with
                ``num_accepted_tokens``, $[N \\times L]$, slot ``t`` taking the state after
                token ``t``. A slot of -1 is never written; a sequence starting
                from it has unspecified outputs and leaves unspecified states in its other
                slots.
            num_accepted_tokens: ``int32`` $[N]$, or ``None``: sequence ``n`` starts from its
                slot ``num_accepted_tokens[n] - 1``.

        Returns:
            ``(o, final_state)``. ``o`` is the output,
            $[B \\times S \\times \\mathit{HV} \\times V]$, in the dtype of ``q``.
            ``final_state`` is the ``float32`` state after the last token, in the layout
            ``initial_state`` takes, or the pool itself with ``state_indices``.
            $N = B$ unless ``cu_seqlens`` is given.
        """
        pitch = 0
        if (
            state_indices is not None
            and initial_state is not None
            and q.shape[1] == 1
            and cu_seqlens is None
            and num_accepted_tokens is None
            and not initial_state.is_contiguous()
            and initial_state.shape[0] > 0
            and initial_state[0].is_contiguous()
            and initial_state.stride(0) >= initial_state[0].numel()
            and initial_state.stride(0) * initial_state.element_size() % VECTOR_ACCESS_BYTES == 0
        ):
            pitch = initial_state.stride(0)
        return self._run(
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
            state_indices,
            num_accepted_tokens,
            slot_stride=pitch,
        )

    def _delta_call(self, sequences: int, dt_bias: torch.Tensor | None, **facts: object) -> GDNCall:
        return GDNCall(num_sequences=sequences, **facts)

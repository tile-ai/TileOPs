"""Manifold hyper-connection operators.

Provides:
  - HyperConnectionHeadFwdOp: output = sum_i pre_i * hidden_states[i], pre from the streams'
    normalized projection onto hc_fn, per token
  - HyperConnectionPostFwdOp: output[j] = post_layer_mix[j] * x + sum_i comb_res_mix[i, j] *
    residual[i], per token
  - HyperConnectionPreFwdOp: the pre step of a block over ``n`` residual streams
  - HyperConnectionPostPreFwdOp: one block's post mix, the next one's pre step and its input
    RMSNorm
"""

from collections.abc import Mapping
from typing import ClassVar

import torch

from tileops._kernels.kernel_base import Kernel, KernelInterface
from tileops._kernels.sequence_modeling.hyper_connection import (
    HyperConnectionHeadCall,
    HyperConnectionHeadFwdInterface,
    HyperConnectionHeadKernel,
    HyperConnectionPostCall,
    HyperConnectionPostFwdInterface,
    HyperConnectionPostKernel,
    HyperConnectionPostPreCall,
    HyperConnectionPostPreFwdInterface,
    HyperConnectionPostPreKernel,
    HyperConnectionPreCall,
    HyperConnectionPreFwdInterface,
    HyperConnectionPreKernel,
)
from tileops._ops.op_base import Op
from tileops.backend import Target

__all__ = [
    "HyperConnectionHeadFwdOp",
    "HyperConnectionPostFwdOp",
    "HyperConnectionPostPreFwdOp",
    "HyperConnectionPreFwdOp",
]


class HyperConnectionPreFwdOp(Op):
    """The pre step of a manifold hyper-connection, as DeepSeek-V4-Flash ``Block.hc_pre`` runs it.

    Per token, ``x`` is the ``n`` streams of ``residual`` flattened to ``n * C`` values in
    float32, and

    $$
    m = (x\\, fn^T) \\cdot \\mathrm{rsqrt}(\\mathrm{mean}(x^2) + \\epsilon_{rms})
    $$

    splits into ``n`` pre, ``n`` post and ``n * n`` comb logits, each times its ``hc_scale``
    entry plus ``hc_base``. ``pre = sigmoid + hc_pre_eps`` and ``post_mix = sigmoid *
    hc_post_mult_value``. ``comb_mix`` is a row softmax plus ``hc_sinkhorn_eps``, then a
    column normalization and ``sinkhorn_repeat - 1`` row-then-column normalizations, each
    dividing by the sum plus ``hc_sinkhorn_eps``. ``layer_input = sum_i pre_i * residual_i``,
    rounded once to bfloat16.

    The projection is as accurate as a float32 matrix product: ``fn`` takes part as three
    bfloat16 terms whose sum is its float32 value. A residual whose stream axis has stride 0,
    one stream broadcast to all ``n`` as the first block's is, is read as that one stream.
    """

    kernel_types: ClassVar[Mapping[str, type[Kernel]]] = {
        "hyper_connection_pre": HyperConnectionPreKernel
    }
    interfaces: ClassVar[Mapping[str, type[KernelInterface]]] = {
        "hyper_connection_pre": HyperConnectionPreFwdInterface
    }

    def __init__(
        self,
        rms_eps: float,
        hc_pre_eps: float,
        hc_sinkhorn_eps: float,
        hc_post_mult_value: float,
        sinkhorn_repeat: int,
        *,
        target: Target = None,
    ) -> None:
        """Build the op. Shapes are taken from each call.

        Args:
            rms_eps: Added to the mean square before the root.
            hc_pre_eps: Added to each pre weight.
            hc_sinkhorn_eps: Added to the softmax and to each normalization's divisor.
            hc_post_mult_value: Multiplies each post weight.
            sinkhorn_repeat: Sinkhorn iterations, the first one's row step being the softmax.
            target: Which set of kernels serves this op — a target name, ``BUILTIN``
                for the in-tree kernels, or ``None`` to decide from the input device.
        """
        self.rms_eps = rms_eps
        self.hc_pre_eps = hc_pre_eps
        self.hc_sinkhorn_eps = hc_sinkhorn_eps
        self.hc_post_mult_value = hc_post_mult_value
        self.sinkhorn_repeat = sinkhorn_repeat
        super().__init__(target=target)

    def forward(
        self,
        residual: torch.Tensor,
        fn: torch.Tensor,
        hc_scale: torch.Tensor,
        hc_base: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Mix the streams of each token down to its block input.

        Args:
            residual: ``(*S, n, C)`` bfloat16 streams.
            fn: ``(n * n + 2 * n, n * C)`` float32 projection.
            hc_scale: ``(3,)`` float32 scales of the pre, post and comb logits.
            hc_base: ``(n * n + 2 * n,)`` float32 biases of the logits.

        Returns:
            ``post_mix`` ``(*S, n, 1)`` float32, ``comb_mix`` ``(*S, n, n)`` float32 and
            ``layer_input`` ``(*S, C)`` bfloat16.
        """
        fn = fn.contiguous()
        hc_scale = hc_scale.contiguous()
        hc_base = hc_base.contiguous()
        kernel = self.kernel_for(
            "hyper_connection_pre",
            lambda: HyperConnectionPreCall(
                device=residual.device,
                n=residual.shape[-2],
                c=residual.shape[-1],
                broadcast=residual.shape[-2] > 1 and residual.stride(-2) == 0,
                rms_eps=self.rms_eps,
                hc_pre_eps=self.hc_pre_eps,
                hc_sinkhorn_eps=self.hc_sinkhorn_eps,
                hc_post_mult_value=self.hc_post_mult_value,
                sinkhorn_repeat=self.sinkhorn_repeat,
            ),
        )
        return kernel(residual, fn, hc_scale, hc_base)


class HyperConnectionPostFwdOp(Op):
    """Mix a block's output back into the ``n`` residual streams of a manifold hyper-connection.

    Per token, output stream ``j`` is
    $post\\_layer\\_mix_j \\cdot x + \\sum_i comb\\_res\\_mix_{i, j} \\cdot residual_i$, summed in
    float32 and rounded once to ``bfloat16``. This is DeepSeek-V4-Flash ``inference/model.py``
    ``Block.hc_post`` after each attention and MoE block, with ``post_layer_mix`` and
    ``comb_res_mix`` the ``post`` and ``comb`` the pre step produced; ``comb_res_mix`` is read
    by column, ``comb_res_mix[i, j]`` weighting input stream ``i`` in output stream ``j``.

    The mixes are ``float32`` or ``bfloat16``; GLM-5.3-Flash rounds them to ``bfloat16``
    before mixing, and passing them so gives its mix computed in float32. Elements are
    summed in another order than a reference summing the streams first, so an output can
    differ from it by one ``bfloat16`` rounding.
    """

    kernel_types: ClassVar[Mapping[str, type[Kernel]]] = {
        "hyper_connection_post": HyperConnectionPostKernel
    }
    interfaces: ClassVar[Mapping[str, type[KernelInterface]]] = {
        "hyper_connection_post": HyperConnectionPostFwdInterface
    }

    def forward(
        self,
        x: torch.Tensor,
        residual: torch.Tensor,
        post_layer_mix: torch.Tensor,
        comb_res_mix: torch.Tensor,
    ) -> torch.Tensor:
        """Mix ``x`` into the residual streams.

        Args:
            x: The block output, $[*S \\times C]$ ``bfloat16``.
            residual: The ``n`` streams the block read, $[*S \\times n \\times C]$
                ``bfloat16``.
            post_layer_mix: Each output stream's weight of ``x``, $[*S \\times n \\times 1]$,
                ``float32`` or ``bfloat16``.
            comb_res_mix: Input stream ``i``'s weight in output stream ``j`` at ``[i, j]``,
                $[*S \\times n \\times n]$, in ``post_layer_mix``'s dtype.

        Returns:
            The ``n`` new streams, $[*S \\times n \\times C]$ ``bfloat16``.

        Example:
            ```python linenums="1"
            import torch
            from tileops.sequence_modeling import HyperConnectionPostFwdOp

            x = torch.randn(4096, 4096, dtype=torch.bfloat16, device="cuda")
            residual = torch.randn(4096, 4, 4096, dtype=torch.bfloat16, device="cuda")
            post = torch.rand(4096, 4, 1, device="cuda") * 2
            comb = torch.softmax(torch.randn(4096, 4, 4, device="cuda"), dim=-1)
            output = HyperConnectionPostFwdOp()(x, residual, post, comb)
            ```
        """
        x = x.contiguous()
        residual = residual.contiguous()
        post_layer_mix = post_layer_mix.contiguous()
        comb_res_mix = comb_res_mix.contiguous()
        kernel = self.kernel_for(
            "hyper_connection_post",
            lambda: HyperConnectionPostCall(
                n=residual.shape[-2],
                c=residual.shape[-1],
                mix_dtype=post_layer_mix.dtype,
                device=residual.device,
            ),
        )
        return kernel(x, residual, post_layer_mix, comb_res_mix)


class HyperConnectionPostPreFwdOp(Op):
    """The seam between two blocks of a manifold hyper-connection: block ``i``'s post mix,
    block ``i + 1``'s pre step on the streams it made, then that block's input RMSNorm.

    Per token, ``residual_out`` is ``HyperConnectionPostFwdOp`` of ``x``, ``residual`` and the
    two input mixes; ``post_mix``, ``comb_mix`` and the stream sum are
    ``HyperConnectionPreFwdOp`` of ``residual_out``; and ``layer_input`` is the stream sum
    RMS-normalized and scaled by ``norm_weight``, as ``RMSNormFwdOp`` computes it. The mixes
    are read and written in one dtype, ``float32`` (DeepSeek-V4-Flash) or ``bfloat16``
    (GLM-5.3-Flash, which rounds them before the post mix); ``bfloat16`` output mixes are the
    ``float32`` ones rounded once.

    A call of one or two tokens equals the three ops in turn bitwise. A longer call equals
    them bitwise but for ``layer_input``, whose squares are summed in another order than
    ``RMSNormFwdOp``'s, so an element can differ from it by one ``bfloat16`` rounding.

    ``pdl=True`` launches a call of one or two tokens as a programmatic dependent launch
    (PDL): it may start while earlier kernels on the stream still run, reads ``fn`` at once,
    waits for the kernel before it before reading any other input, and lets the next kernel
    start early. ``fn`` must therefore hold its value before the call is queued, as a weight
    does: no kernel queued before the call may still be writing it. Its results are bitwise
    those without it; longer calls ignore it.

    The next kernel on the stream must wait for this one as well: a TileLang kernel built
    with ``T.pdl_sync()`` does, and so does any kernel launched without PDL, but TileLang
    launches every cluster kernel as PDL, waiting or not, and one that does not wait may
    read this kernel's output before it is written. Followed by such a kernel, the results
    are not guaranteed.
    """

    launch_parameters: ClassVar[tuple[str, ...]] = ("pdl",)
    kernel_types: ClassVar[Mapping[str, type[Kernel]]] = {
        "hyper_connection_post_pre": HyperConnectionPostPreKernel
    }
    interfaces: ClassVar[Mapping[str, type[KernelInterface]]] = {
        "hyper_connection_post_pre": HyperConnectionPostPreFwdInterface
    }

    def __init__(
        self,
        rms_eps: float,
        hc_pre_eps: float,
        hc_sinkhorn_eps: float,
        hc_post_mult_value: float,
        sinkhorn_repeat: int,
        norm_eps: float,
        *,
        target: Target = None,
        pdl: bool = False,
    ) -> None:
        """Build the op. Shapes are taken from each call.

        Args:
            rms_eps: Added to the streams' mean square before the root in the pre step.
            hc_pre_eps: Added to each pre weight.
            hc_sinkhorn_eps: Added to the softmax and to each normalization's divisor.
            hc_post_mult_value: Multiplies each post weight.
            sinkhorn_repeat: Sinkhorn iterations, the first one's row step being the softmax.
            norm_eps: Added to the stream sum's mean square before the root in the RMSNorm.
            target: Which set of kernels serves this op — a target name, ``BUILTIN``
                for the in-tree kernels, or ``None`` to decide from the input device.
            pdl: Launch the calls the class docstring names as programmatic dependent
                launches; ``fn`` must then hold its value before the call is queued.
        """
        self.rms_eps = rms_eps
        self.hc_pre_eps = hc_pre_eps
        self.hc_sinkhorn_eps = hc_sinkhorn_eps
        self.hc_post_mult_value = hc_post_mult_value
        self.sinkhorn_repeat = sinkhorn_repeat
        self.norm_eps = norm_eps
        self.pdl = pdl
        super().__init__(target=target)

    def forward(
        self,
        x: torch.Tensor,
        residual: torch.Tensor,
        post_layer_mix: torch.Tensor,
        comb_res_mix: torch.Tensor,
        fn: torch.Tensor,
        hc_scale: torch.Tensor,
        hc_base: torch.Tensor,
        norm_weight: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Mix block ``i``'s output into the streams and the new streams down to block
        ``i + 1``'s normalized input.

        Args:
            x: Block ``i``'s output, ``(*S, C)`` bfloat16.
            residual: The ``n`` streams block ``i`` read, ``(*S, n, C)`` bfloat16.
            post_layer_mix: Block ``i``'s post mix, ``(*S, n, 1)``, float32 or bfloat16.
            comb_res_mix: Block ``i``'s comb mix, ``(*S, n, n)``, in ``post_layer_mix``'s
                dtype.
            fn: Block ``i + 1``'s ``(n * n + 2 * n, n * C)`` float32 projection.
            hc_scale: Block ``i + 1``'s ``(3,)`` float32 logit scales.
            hc_base: Block ``i + 1``'s ``(n * n + 2 * n,)`` float32 logit biases.
            norm_weight: Block ``i + 1``'s ``(C,)`` bfloat16 input-norm weight.

        Returns:
            ``residual_out`` ``(*S, n, C)`` bfloat16, block ``i + 1``'s ``post_mix``
            ``(*S, n, 1)`` and ``comb_mix`` ``(*S, n, n)`` in the input mixes' dtype, and its
            ``layer_input`` ``(*S, C)`` bfloat16.

        Example:
            ```python linenums="1"
            import torch
            from tileops.sequence_modeling import HyperConnectionPostPreFwdOp

            op = HyperConnectionPostPreFwdOp(1e-6, 1e-6, 1e-6, 2.0, 20, 1e-6)
            x = torch.randn(1, 4096, dtype=torch.bfloat16, device="cuda")
            residual = torch.randn(1, 4, 4096, dtype=torch.bfloat16, device="cuda")
            post = torch.rand(1, 4, 1, device="cuda") * 2
            comb = torch.softmax(torch.randn(1, 4, 4, device="cuda"), dim=-1)
            fn = torch.randn(24, 16384, device="cuda") / 128
            hc_scale, hc_base = torch.ones(3, device="cuda"), torch.zeros(24, device="cuda")
            weight = torch.ones(4096, dtype=torch.bfloat16, device="cuda")
            residual, post, comb, x = op(x, residual, post, comb, fn, hc_scale, hc_base, weight)
            ```
        """
        x = x.contiguous()
        residual = residual.contiguous()
        post_layer_mix = post_layer_mix.contiguous()
        comb_res_mix = comb_res_mix.contiguous()
        fn = fn.contiguous()
        hc_scale = hc_scale.contiguous()
        hc_base = hc_base.contiguous()
        norm_weight = norm_weight.contiguous()
        kernel = self.kernel_for(
            "hyper_connection_post_pre",
            lambda: HyperConnectionPostPreCall(
                device=residual.device,
                n=residual.shape[-2],
                c=residual.shape[-1],
                mix_dtype=post_layer_mix.dtype,
                rms_eps=self.rms_eps,
                hc_pre_eps=self.hc_pre_eps,
                hc_sinkhorn_eps=self.hc_sinkhorn_eps,
                hc_post_mult_value=self.hc_post_mult_value,
                sinkhorn_repeat=self.sinkhorn_repeat,
                norm_eps=self.norm_eps,
                pdl=self.pdl,
            ),
        )
        return kernel(x, residual, post_layer_mix, comb_res_mix, fn, hc_scale, hc_base, norm_weight)


class HyperConnectionHeadFwdOp(Op):
    """Collapse the ``n`` residual streams of a manifold hyper-connection into one, before the
    LM head.

    Per token, with ``x`` the ``n`` streams flattened to ``n * C`` float32 values,
    $pre = \\sigma((x \\cdot hc\\_fn^T) / \\sqrt{mean(x^2) + rms\\_norm\\_eps} \\cdot hc\\_scale +
    hc\\_base) + hc\\_eps$ and the output is $\\sum_i pre_i \\cdot hidden\\_states_i$, summed in
    float32 and rounded once to ``bfloat16``. This is DeepSeek-V4-Flash ``inference/model.py``
    ``ParallelHead.hc_head``; GLM-5.3-Flash differs in its ``rms_norm_eps``. The dots and
    square sum are reduced in another order than the reference's matrix product, so an
    output can differ from it by one ``bfloat16`` rounding.
    """

    kernel_types: ClassVar[Mapping[str, type[Kernel]]] = {
        "hyper_connection_head": HyperConnectionHeadKernel
    }
    interfaces: ClassVar[Mapping[str, type[KernelInterface]]] = {
        "hyper_connection_head": HyperConnectionHeadFwdInterface
    }

    def __init__(self, rms_norm_eps: float, hc_eps: float, *, target: Target = None):
        """Build the op. Shapes are taken from each call.

        Args:
            rms_norm_eps: Added to the mean square of a token's streams before the root.
            hc_eps: Added to each stream's weight after the sigmoid.
            target: Which set of kernels serves this op — a target name, ``BUILTIN``
                for the in-tree kernels, or ``None`` to decide from the input device.
        """
        self.rms_norm_eps = rms_norm_eps
        self.hc_eps = hc_eps
        super().__init__(target=target)

    def forward(
        self,
        hidden_states: torch.Tensor,
        hc_fn: torch.Tensor,
        hc_scale: torch.Tensor,
        hc_base: torch.Tensor,
    ) -> torch.Tensor:
        """Collapse each token's streams.

        Args:
            hidden_states: The ``n`` streams, $[*S \\times n \\times C]$ ``bfloat16``.
            hc_fn: The projection giving each stream's weight logit,
                $[n \\times n C]$ ``float32``.
            hc_scale: The logits' scale, $[1]$ ``float32``.
            hc_base: Each stream's logit bias, $[n]$ ``float32``.

        Returns:
            The collapsed stream, $[*S \\times C]$ ``bfloat16``.

        Example:
            ```python linenums="1"
            import torch
            from tileops.sequence_modeling import HyperConnectionHeadFwdOp

            hidden_states = torch.randn(64, 4, 4096, dtype=torch.bfloat16, device="cuda")
            hc_fn = torch.randn(4, 4 * 4096, device="cuda") / 128
            hc_scale = torch.ones(1, device="cuda")
            hc_base = torch.zeros(4, device="cuda")
            op = HyperConnectionHeadFwdOp(rms_norm_eps=1e-6, hc_eps=1e-6)
            output = op(hidden_states, hc_fn, hc_scale, hc_base)
            ```
        """
        hidden_states = hidden_states.contiguous()
        hc_fn = hc_fn.contiguous()
        hc_scale = hc_scale.contiguous()
        hc_base = hc_base.contiguous()
        kernel = self.kernel_for(
            "hyper_connection_head",
            lambda: HyperConnectionHeadCall(
                n=hidden_states.shape[-2],
                c=hidden_states.shape[-1],
                rms_norm_eps=self.rms_norm_eps,
                hc_eps=self.hc_eps,
                device=hidden_states.device,
            ),
        )
        return kernel(hidden_states, hc_fn, hc_scale, hc_base)

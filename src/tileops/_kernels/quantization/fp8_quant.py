import tilelang
import tilelang.language as T
import torch

from tileops._kernels.build_target import target_cache
from tileops._kernels.constants import FP8_E4M3_MAX
from tileops._kernels.quantization.call_spec import FP8QuantCall, FP8QuantFwdInterface
from tileops._kernels.quantization.group_quant import (
    _GroupQuantKernel,
    exponent_scale,
    float32_constant,
    launch_regime,
    register_refusal,
    store_groups,
    ue8m0_scale_exponent,
)

__all__ = ["FP8QuantKernel", "fp8_group_recip", "fp8_group_scale", "fp8_group_scales"]


def _load_groups(block_m: int, group_size: int, predicated: bool):
    """A macro loading the groups at column ``col`` of rows ``first`` onward of ``rows`` into a
    ``[block_m, group_size]`` fragment.

    With *predicated*, the last block loads no row past ``rows``, for a program built with
    ``TL_ENABLE_LOWER_LDGSTG_PREDICATED``; otherwise it re-reads the last row there.
    """

    @T.macro
    def load_groups(input_tensor, first, rows, col, input_local):
        # Only the last block can reach past the rows; every other block loads without the
        # bound, which a runtime row count would otherwise cost each access.
        if first + block_m <= rows:
            for i, j in T.Parallel(block_m, group_size):
                input_local[i, j] = input_tensor[first + i, col + j]
        elif predicated:
            # The zeros in place of the rows past the last reach no store.
            for i, j in T.Parallel(block_m, group_size):
                input_local[i, j] = T.if_then_else(
                    first + i < rows, input_tensor[first + i, col + j], T.cast(0, input_local.dtype)
                )
        else:
            # The last block re-reads its last row; the stores drop those rows.
            for i, j in T.Parallel(block_m, group_size):
                input_local[i, j] = input_tensor[T.min(first + i, rows - 1), col + j]

    return load_groups


def fp8_group_scale(amax):
    """The float32 scale of a group whose absolute maximum, floored, is the float32 *amax*."""
    # torch on CUDA divides a tensor by 448.0 as a multiply by its float32 reciprocal, and
    # act_quant multiplies by it too.
    return amax * float32_constant(1.0 / FP8_E4M3_MAX)


def fp8_group_recip(amax):
    """The reciprocal of ``fp8_group_scale(amax)`` a group's elements are multiplied by: 448
    over *amax* from one approximate reciprocal, the reciprocal of the scale to within a few
    float32 ulps, with no IEEE divide on the group's chain.

    The approximation flushes a subnormal argument or result to zero; a sixteenth of any
    defined maximum, from 448 / 3.4e38 up to 3.4e38, keeps both normal, and the powers of two
    are exact.
    """
    rcp_shift = 16.0
    return T.float32(FP8_E4M3_MAX / rcp_shift) * T.fast_rcp(amax * T.float32(1 / rcp_shift))


def fp8_group_scales(block_m: int, eps: float, ue8m0: bool, amax_dtype: str):
    """A macro writing each loaded group's scale and the reciprocal its elements are
    multiplied by.

    The group maximum is reduced in *amax_dtype*: an absolute value and a maximum are exact
    in any float format, and a 16-bit one reduces two elements an instruction.
    """

    @T.macro
    def group_scales(input_local, scale_local, recip_local):
        amax_local = T.alloc_fragment((block_m,), amax_dtype)
        T.reduce_absmax(input_local, amax_local, dim=1)
        for i in T.Parallel(block_m):
            amax = T.max(T.cast(amax_local[i], "float32"), eps)
            if ue8m0:
                # A product below 2 ** -126 takes 2 ** -126, as act_quant gives a subnormal
                # one; the floor also covers a zero product, which eps=0 admits.
                biased = ue8m0_scale_exponent(amax)
                scale_local[i] = exponent_scale(biased)
                recip_local[i] = exponent_scale(T.uint32(254) - biased)
            else:
                scale_local[i] = fp8_group_scale(amax)
                recip_local[i] = fp8_group_recip(amax)

    return group_scales


def _ue8m0_codes(block_m: int, group_size: int, in_dtype: str):
    """A macro writing each loaded element times its group's power-of-two reciprocal, as e4m3.

    The product is exact, so no rounding precedes the one to e4m3; in bfloat16, whose
    exponent range is float32's, it takes two elements an instruction. No clamp precedes the
    conversion: the scale is at least the group maximum times the float32 nearest 1 / 448,
    which exceeds 1 / 448, rounded to float32 and then up to a power of two, so a product is
    at most 448 * (1 + 6e-8), which rounds to 448 as a clamped one does. A scale raised to
    the 2 ** -126 floor only makes the products smaller.
    """
    # float16 cannot hold the reciprocal of a scale below 2 ** -15.
    product_dtype = in_dtype if in_dtype == "bfloat16" else "float32"

    @T.macro
    def ue8m0_codes(input_local, recip_local, output_local):
        recip_cast = T.alloc_fragment((block_m,), product_dtype)
        for i in T.Parallel(block_m):
            recip_cast[i] = T.cast(recip_local[i], product_dtype)
        for i, j in T.Parallel(block_m, group_size):
            output_local[i, j] = T.cast(input_local[i, j], product_dtype) * recip_cast[i]

    return ue8m0_codes


@target_cache(maxsize=32)
def _fp8_quant_kernel(
    group_size: int, in_dtype: str, threads: int, eps: float, ue8m0: bool, e8m0_scales: bool
):
    @tilelang.jit
    def _fp8_quant_fwd_func(block_m):
        out_dtype = T.float8_e4m3fn
        # An e8m0 scale is the exponent byte of its power-of-two float32 scale.
        scale_dtype = T.uint8 if e8m0_scales else T.float32
        load_groups = _load_groups(block_m, group_size, False)
        group_scales = fp8_group_scales(block_m, eps, ue8m0, in_dtype)
        ue8m0_codes = _ue8m0_codes(block_m, group_size, in_dtype)
        store = store_groups(block_m, group_size, lambda scale, i: scale[i])
        # The group count is a runtime extent, so a new token count builds no program.
        rows = T.dynamic("rows")

        @T.prim_func
        def _fp8_quant_fwd_main(
            input_tensor: T.Tensor((rows, group_size), in_dtype),
            scale_tensor: T.Tensor((rows,), scale_dtype),
            output_tensor: T.Tensor((rows, group_size), out_dtype),
        ):
            with T.Kernel(T.ceildiv(rows, block_m), threads=threads) as pid_m:
                input_local = T.alloc_fragment((block_m, group_size), in_dtype)
                output_local = T.alloc_fragment((block_m, group_size), out_dtype)
                scale_local = T.alloc_fragment((block_m,), "float32")
                recip_local = T.alloc_fragment((block_m,), "float32")
                scale_out = T.alloc_fragment((block_m,), scale_dtype)

                first = pid_m * block_m
                load_groups(input_tensor, first, rows, 0, input_local)
                group_scales(input_local, scale_local, recip_local)
                for i in T.Parallel(block_m):
                    if e8m0_scales:
                        scale_out[i] = T.cast(
                            T.reinterpret(scale_local[i], "uint32") >> T.uint32(23), scale_dtype
                        )
                    else:
                        scale_out[i] = scale_local[i]

                if ue8m0:
                    ue8m0_codes(input_local, recip_local, output_local)
                else:
                    # Not the reference's divide by the scale; FP8QuantPerTokenGroupFwdOp
                    # bounds the gap. No clamp: |x| is at most the floored maximum, whose
                    # product with the reciprocal is within a few float32 ulps of 448, so a
                    # product rounds to at most 448, as a clamped one does.
                    for i, j in T.Parallel(block_m, group_size):
                        output_local[i, j] = input_local[i, j] * recip_local[i]

                store(scale_tensor, output_tensor, first, rows, scale_out, output_local)

        return _fp8_quant_fwd_main

    return _fp8_quant_fwd_func


@target_cache(maxsize=32)
def _fp8_fake_quant_kernel(
    group_size: int, in_dtype: str, threads: int, eps: float, row_groups: int, row_stride: int
):
    # Lowers a bounded load to one predicated load, so a partial block's threads past the last
    # row issue no load and take no branch. Its inline assembly costs every load of the program
    # the read-only data path, which this program, writing its input, never has.
    predicated_loads = {tilelang.PassConfigKey.TL_ENABLE_LOWER_LDGSTG_PREDICATED: True}

    @tilelang.jit(pass_configs=predicated_loads)
    def _fp8_fake_quant_fwd_func(block_m):
        load_groups = _load_groups(block_m, group_size, True)
        group_scales = fp8_group_scales(block_m, eps, True, in_dtype)
        ue8m0_codes = _ue8m0_codes(block_m, group_size, in_dtype)
        width = row_groups * group_size
        rows = T.dynamic("rows")

        @T.prim_func
        def _fp8_fake_quant_fwd_main(
            input_tensor: T.StridedTensor[(rows, width), (row_stride, 1), in_dtype],
        ):
            # A block owns one group column of block_m rows.
            with T.Kernel(T.ceildiv(rows, block_m), row_groups, threads=threads) as (
                pid_m,
                pid_n,
            ):
                input_local = T.alloc_fragment((block_m, group_size), in_dtype)
                code_local = T.alloc_fragment((block_m, group_size), T.float8_e4m3fn)
                output_local = T.alloc_fragment((block_m, group_size), in_dtype)
                scale_local = T.alloc_fragment((block_m,), "float32")
                recip_local = T.alloc_fragment((block_m,), "float32")

                first = pid_m * block_m
                col = pid_n * group_size
                load_groups(input_tensor, first, rows, col, input_local)
                group_scales(input_local, scale_local, recip_local)
                ue8m0_codes(input_local, recip_local, code_local)
                # A code times its power-of-two scale is exact in float32; the cast to the
                # input dtype rounds as the reference's copy does, which is exact for
                # bfloat16 and float32 and for float16 above its subnormals.
                for i, j in T.Parallel(block_m, group_size):
                    output_local[i, j] = T.cast(
                        T.cast(code_local[i, j], "float32") * scale_local[i], in_dtype
                    )

                if first + block_m <= rows:
                    for i, j in T.Parallel(block_m, group_size):
                        input_tensor[first + i, col + j] = output_local[i, j]
                else:
                    for i, j in T.Parallel(block_m, group_size):
                        if first + i < rows:
                            input_tensor[first + i, col + j] = output_local[i, j]

        return _fp8_fake_quant_fwd_main

    return _fp8_fake_quant_fwd_func


class FP8QuantKernel(_GroupQuantKernel, FP8QuantFwdInterface):
    """Per-group fp8 quantization; one program per regime serves any number of groups.
    Fake quantization in place writes evenly spaced rows where they lie and any other layout
    through a contiguous copy.
    """

    @classmethod
    def refusal(cls, call: FP8QuantCall) -> str | None:
        if call.column_major_scales:
            return "does not serve column-major scales"
        reason = register_refusal("group_size", call.group_size, call.dtype.itemsize)
        if reason is not None:
            return reason
        return super().refusal(call)

    def __init__(self, call: FP8QuantCall, config: dict | None = None):
        super().__init__(call, config)
        self.use_ue8m0 = bool(call.use_ue8m0)
        self.e8m0 = call.scale_dtype == torch.float8_e8m0fnu

    @staticmethod
    def _groups(call: FP8QuantCall) -> tuple[int, int]:
        return call.k, call.group_size

    def forward(
        self, input_tensor: torch.Tensor, out_q: torch.Tensor | None
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        regime = launch_regime(input_tensor)
        if self.call.inplace:
            self._fake_quantize(input_tensor, regime)
            return None, None
        groups = input_tensor.numel() // self.group
        q = torch.empty_like(input_tensor, dtype=torch.float8_e4m3fn) if out_q is None else out_q
        scale = torch.empty(
            (*input_tensor.shape[:-1], self.width // self.group),
            dtype=self.call.scale_dtype,
            device=input_tensor.device,
        )
        self.program(self._compile, regime)(
            input_tensor.view(groups, self.group),
            (scale.view(torch.uint8) if self.e8m0 else scale).view(groups),
            q.view(groups, self.group),
        )
        return q, scale

    def _compile(self, cfg: dict, regime: str):
        """The program of config *cfg* for a launch in *regime*."""
        threads, block_m = self._launch_shape(cfg, regime)
        return _fp8_quant_kernel(
            self.group, self.dtype_str, threads, self.call.eps, self.use_ue8m0, self.e8m0
        )(block_m)

    def _compile_fake(self, cfg: dict, regime: str, row_groups: int, row_stride: int):
        threads, block_m = self._launch_shape(cfg, regime)
        return _fp8_fake_quant_kernel(
            self.group, self.dtype_str, threads, self.call.eps, row_groups, row_stride
        )(block_m)

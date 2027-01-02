"""The H200 kernels behind dsa_paged calls: selection, tuning and internals."""

import pytest
import torch

from tests.ops.dsa_paged_helpers import bf16_call, call, run
from tileops.attention import DSAPagedFwdOp
from tileops.backend import OpNotAvailableError
from tileops.contracts.attention import DSAPagedCall as DSAPagedKernelCall
from tileops.validation.workloads.attention.dsa import DSAPagedCall
from tileops.validation.workloads.device import run_device

# GLM-5.3-Flash's latent rows: a topk off the 64-slot block, its last block's slots past topk
# dead; key splits.
_LATENT = dict(S_q=1, H=64, DK=512, K=2051, NP=80, PS=64, W=40, cache_lens=[2100, 300])


@pytest.mark.parametrize(
    "arch", [pytest.param(89, marks=pytest.mark.sm89), pytest.param(90, marks=pytest.mark.sm90)]
)
@pytest.mark.in_tree_kernels
@pytest.mark.parametrize(
    "row, reason",
    [
        pytest.param(
            dict(S_q=1, H=32, K=128, NP=8, PS=64, W=2, cache_lens="repeat(128, 2)"),
            "64 heads",
            id="heads-below-64",
            marks=pytest.mark.smoke,
        ),
        pytest.param(
            dict(S_q=1, H=64, K=96, NP=8, PS=64, W=2, cache_lens="repeat(128, 2)"),
            "topk",
            id="topk-not-multiple-of-64",
            marks=pytest.mark.full,
        ),
        pytest.param(
            dict(
                S_q=1,
                H=64,
                K=128,
                NP=8,
                PS=64,
                W=2,
                cache_lens="repeat(128, 2)",
                some=["attn_sink"],
            ),
            "attn_sink",
            id="fp8-sink",
            marks=pytest.mark.full,
        ),
    ],
)
def test_dsa_paged_refuses(row, reason, arch) -> None:
    """The default kernels serve 64-head blocks, and on the FP8 row 64-slot key blocks and no
    sink only.
    """
    _check_refused(call(**row), reason)


@pytest.mark.smoke
@pytest.mark.sm90
@pytest.mark.in_tree_kernels
def test_dsa_paged_kernels_refuse_a_cache_of_another_dtype() -> None:
    """The op's signature admits uint8 and bfloat16 caches; each default kernel refuses any other
    dtype on its own.
    """
    call = DSAPagedKernelCall(
        batch=2,
        seq_len=1,
        heads=64,
        topk=128,
        page_size=64,
        cache_dtype=torch.float8_e4m3fn,
        device=torch.device(run_device()),
    )
    with pytest.raises(OpNotAvailableError, match="reads uint8 FP8 rows or bfloat16 rows only"):
        DSAPagedFwdOp().key_for("dsa_paged", call)


@pytest.mark.smoke
@pytest.mark.sm90
@pytest.mark.in_tree_kernels
def test_dsa_paged_kernel_refuses_a_sink_on_another_device() -> None:
    """The op's signature keeps every tensor on one device; a kernel called directly checks
    ``attn_sink`` too."""
    call = bf16_call(**_LATENT, some=["attn_sink"])
    *inputs, attn_sink = DSAPagedCall(call).gen_inputs()
    op = DSAPagedFwdOp(**call.arguments())
    op(*inputs, attn_sink=attn_sink)
    (kernel,) = op._entries_built("dsa_paged").values()
    with pytest.raises(ValueError, match="attn_sink on cpu"):
        kernel(*inputs, attn_sink.cpu())


def _check_refused(call, reason):
    inputs = DSAPagedCall(call).gen_inputs()
    with pytest.raises(Exception, match=reason):
        run(DSAPagedFwdOp(**call.arguments()), inputs[5])(*(i for i in inputs if i is not None))


@pytest.mark.in_tree_kernels
@pytest.mark.parametrize(
    "row, reason",
    [
        # The SM89 kernel reads the FP8 row only.
        pytest.param(
            dict(S_q=1, H=64, DK=512, K=128, NP=8, PS=64, W=2, cache_lens="repeat(128, 2)"),
            "FP8 656-byte",
            id="bfloat16-on-sm89",
            marks=[pytest.mark.sm89, pytest.mark.smoke],
        ),
        # The SM90 kernel's bfloat16 rows hold 512 value columns, and 0 or 64 key columns
        # past them.
        pytest.param(
            dict(
                S_q=1,
                H=64,
                K=128,
                NP=8,
                PS=64,
                W=2,
                cache_lens="repeat(128, 2)",
                DK=512,
                head_dim_v=448,
            ),
            "512 value columns",
            id="bfloat16-value-width",
            marks=[pytest.mark.sm90, pytest.mark.full],
        ),
        pytest.param(
            dict(
                S_q=1,
                H=64,
                K=128,
                NP=8,
                PS=64,
                W=2,
                cache_lens="repeat(128, 2)",
                DK=640,
                head_dim_v=512,
            ),
            "512 value columns",
            id="bfloat16-key-tail",
            marks=[pytest.mark.sm90, pytest.mark.full],
        ),
    ],
)
def test_dsa_paged_refuses_bfloat16_rows(row, reason) -> None:
    """bfloat16 rows the default kernels do not read."""
    _check_refused(bf16_call(**row), reason)

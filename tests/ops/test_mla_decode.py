import pytest
import torch

from tests.workload_test_base import FixtureBase, check
from tileops.attention import MLADenseDecodeFwdOp
from tileops.validation.workloads.attention.mla import MLADecodeWorkload


class MLADecodeFixture(FixtureBase):
    PARAMS = [
        (
            "batch, heads, heads_kv, seq_len_kv, dim, dim_pe, dtype, tune",
            [
                # The KV gather walks dim in 128-column steps; D = 128 takes one.
                pytest.param(
                    2,
                    128,
                    1,
                    256,
                    128,
                    64,
                    torch.float16,
                    False,
                    marks=pytest.mark.smoke,
                    id="dim-128",
                ),
                # 96 heads leave the second 64-row head block half full.
                pytest.param(
                    2,
                    96,
                    1,
                    256,
                    512,
                    64,
                    torch.float16,
                    False,
                    marks=pytest.mark.full,
                    id="tail-heads",
                ),
                # Tuned mode; 64 heads admit only 64-row head blocks, and dim 256 stays off seesaw.
                pytest.param(
                    1,
                    64,
                    1,
                    4096,
                    256,
                    64,
                    torch.float16,
                    True,
                    marks=pytest.mark.full,
                    id="autotune",
                ),
            ],
        ),
    ]


@MLADecodeFixture
@pytest.mark.filterwarnings("error:Autotune:RuntimeWarning")
def test_mla_decode(
    batch: int,
    heads: int,
    heads_kv: int,
    seq_len_kv: int,
    dim: int,
    dim_pe: int,
    dtype: torch.dtype,
    tune: bool,
    uncached_tuning,
):
    workload = MLADecodeWorkload(batch, heads, heads_kv, seq_len_kv, dim, dim_pe, dtype)
    op = MLADenseDecodeFwdOp()
    if tune:
        op.request_tune()
    check(workload, op, *workload.gen_inputs())


@pytest.mark.parametrize(
    "seq_len_kv",
    [
        # One key: the first tile holds it, and every later key position is masked.
        pytest.param(1, marks=pytest.mark.smoke, id="empty-split"),
        # No keys at all: the output is the empty sum.
        pytest.param(0, marks=pytest.mark.smoke, id="no-keys"),
        # The cache ends inside a tile.
        pytest.param(300, marks=pytest.mark.full, id="ragged-tail"),
    ],
)
def test_mla_decode_masks_keys_past_the_cache_end(seq_len_kv: int) -> None:
    """A cache the tiles do not fill must not reach past its last key."""
    workload = MLADecodeWorkload(2, 128, 1, seq_len_kv, 512, 64, torch.float16)
    op = MLADenseDecodeFwdOp()
    check(workload, op, *workload.gen_inputs())

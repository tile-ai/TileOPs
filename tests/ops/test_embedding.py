import pytest
import torch

from tests.cuda_graph_contract import check_replay
from tests.ops.embedding_helpers import EMBEDDING_CASES, embedding_workload
from tests.workload_test_base import check
from tileops.indexing import EmbeddingFwdOp
from tileops.validation.workloads.device import run_device

_SMOKE = pytest.mark.smoke
_FULL = pytest.mark.full


@pytest.mark.parametrize("S, V, D, index_dtype, dtype, params", EMBEDDING_CASES)
def test_embedding(S, V, D, index_dtype, dtype, params) -> None:
    workload = embedding_workload(S, V, D, index_dtype, dtype, **params)
    op = EmbeddingFwdOp(**workload.arguments())
    check(workload, op, *workload.gen_inputs())


@pytest.mark.sm90
@pytest.mark.cuda_graph(op="EmbeddingFwdOp")
@pytest.mark.parametrize(
    "S, V, D, T",
    [
        pytest.param([1], 129280, 6, "int32", marks=_SMOKE, id="deepseek-v4-flash-hash-routing"),
        pytest.param([1, 1], 129280, 4096, "bfloat16", marks=_FULL, id="deepseek-v4-flash"),
        pytest.param([1], 248320, 5120, "bfloat16", marks=_FULL, id="qwen3.8-27b"),
    ],
)
def test_embedding_graph_replay(S, V, D, T) -> None:
    """One decode token's int64 id looked up in a table. Every draw names the table's last row,
    so the replay reads the row before it."""
    workload = embedding_workload(S, V, D, "int64", T)
    ids, table = workload.gen_inputs()
    check_replay(workload, EmbeddingFwdOp(**workload.arguments()), (ids - 1, table))


@pytest.mark.smoke
def test_embedding_strided_inputs() -> None:
    """Every second element of a wider id tensor and of a wider table."""
    workload = embedding_workload([4, 33], 1000, 2048, "int64", "bfloat16")
    input, weight = workload.gen_inputs()
    wide_input = torch.zeros(4, 66, dtype=input.dtype, device=run_device())
    wide_input[:, ::2] = input
    wide_weight = torch.zeros(1000, 4096, dtype=weight.dtype, device=run_device())
    wide_weight[:, ::2] = weight
    check(workload, EmbeddingFwdOp(), wide_input[:, ::2], wide_weight[:, ::2])


@pytest.mark.smoke
@pytest.mark.parametrize("bad", [-1, 1000], ids=["negative", "past-end"])
def test_embedding_validate_inputs_rejects_out_of_range_ids(bad: int) -> None:
    input, weight = embedding_workload([4, 33], 1000, 2048, "int64", "bfloat16").gen_inputs()
    input[1, 3] = bad
    with pytest.raises(ValueError, match="input"):
        EmbeddingFwdOp(validate_inputs=True)(input, weight)


@pytest.mark.smoke
def test_embedding_rejects_float_ids() -> None:
    input, weight = embedding_workload([4, 33], 1000, 2048, "int64", "bfloat16").gen_inputs()
    with pytest.raises(ValueError, match="dtype is outside"):
        EmbeddingFwdOp()(input.float(), weight)

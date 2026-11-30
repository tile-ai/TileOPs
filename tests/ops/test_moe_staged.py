"""Tests for the staged MoE public boundary and its grouped GEMM and expert MLP ops."""

import dataclasses

import pytest
import torch

from tests.cuda_graph_contract import check_replay
from tests.misaligned import misaligned
from tests.ops.gemm_template_helpers import (
    FAIL_ON_SKIPPED_CANDIDATE,
    assert_swept,
    count_tuning_readings,
    record_specs,
    skip_off_a_132_sm_h200,
)
from tests.workload_test_base import check
from tileops._kernels.gemm.persistent.heuristics import GEMMType
from tileops._kernels.kernel_base import Kernel
from tileops._kernels.moe import (
    MGroupedGEMMCall,
    MGroupedGEMMFwdInterface,
    PostPermuteCall,
    PrePermuteCall,
)
from tileops._ops import moe as public_moe
from tileops._ops.elementwise import SiLUAndMulFwdOp
from tileops._ops.moe import (
    ContiguousLayoutSpec,
    MaskedLayoutSpec,
    MoEExpertMLPFwdOp,
    MoEGroupedGEMMFwdOp,
    MoEPostPermuteFwdOp,
    MoEPrePermuteFwdOp,
    MoEPrePermuteWithScalesFwdOp,
    RoutingEpilogueSpec,
)
from tileops.backend import BUILTIN
from tileops.backend import _registry as registry
from tileops.backend._registry import register_kernel_type
from tileops.gemm import GEMMFwdOp
from workloads.device import run_device, run_device_available
from workloads.moe import (
    MoEExpertMLPWorkload,
    MoEGroupedGEMMWorkload,
    MoEPostPermuteWorkload,
    MoEPrePermuteWithScalesWorkload,
    MoEPrePermuteWorkload,
    post_permute_verification,
)
from workloads.numerics import assert_normalized_error, compare_outputs
from workloads.workload_base import manifest_call

_TIGHT = ContiguousLayoutSpec.tight_physical_psum()
_TIGHT_MOE_GROUPED_GEMM = {
    "contiguous": {"packing": "tight", "metadata_kind": "physical_psum", "alignment": 1}
}


@pytest.mark.smoke
def test_layout_presets_expose_only_supported_semantics() -> None:
    physical = ContiguousLayoutSpec.tight_physical_psum()
    per_row = ContiguousLayoutSpec.tight_per_row()
    aligned = ContiguousLayoutSpec.aligned_per_row(128)
    masked = MaskedLayoutSpec(max_m=4)

    assert physical.selection_key == "tight_physical_psum"
    assert per_row.selection_key == "tight_per_row"
    assert aligned.selection_key == "aligned_per_row"
    assert aligned.alignment == 128
    assert masked.selection_key == "masked_predicated"
    assert repr(physical) == "ContiguousLayoutSpec.tight_physical_psum()"
    assert repr(per_row) == "ContiguousLayoutSpec.tight_per_row()"
    assert repr(aligned) == "ContiguousLayoutSpec.aligned_per_row(128)"
    aligned_psum = ContiguousLayoutSpec.aligned_physical_psum(64)
    assert aligned_psum.selection_key == "aligned_physical_psum"
    assert repr(aligned_psum) == "ContiguousLayoutSpec.aligned_physical_psum(64)"
    assert (physical.kind, masked.kind) == ("contiguous", "masked")
    with pytest.raises(ValueError, match="alignment > 1"):
        ContiguousLayoutSpec.aligned_per_row(1)
    with pytest.raises(ValueError, match="non-negative"):
        MaskedLayoutSpec(max_m=-1)


@pytest.mark.smoke
def test_aligned_pre_permute_capacity_is_a_gemm_legal_row_extent() -> None:
    """Worst-case padding capacity still satisfies the aligned GEMM contract."""
    alignment = 128
    op = MoEPrePermuteFwdOp(ContiguousLayoutSpec.aligned_per_row(alignment), num_local_experts=16)
    shapes = op._infer_output_shapes(
        (256, 2048), (256, 2), dtypes={"hidden_states": torch.bfloat16}
    )
    rows = shapes["expert_input"][0]
    assert rows == 2560
    assert rows % alignment == 0
    assert shapes["layout_metadata"] == (rows,)


@pytest.mark.smoke
def test_default_public_surface_hides_kernel_author_and_metadata_types() -> None:
    for name in (
        "MGroupedGEMMCall",
        "PrePermuteCall",
        "PostPermuteCall",
        "MaterializedExpertLayout",
        "NoScaleComputeSpec",
    ):
        assert not hasattr(public_moe, name)


@pytest.mark.smoke
def test_epilogue_spec_is_minimal_and_frozen() -> None:
    epilogue = RoutingEpilogueSpec()
    # The output dtype is the op's ``out_dtype``, not the epilogue's.
    assert not hasattr(epilogue, "output_dtype")
    with pytest.raises(ValueError, match="finite and positive"):
        RoutingEpilogueSpec(routed_scaling_factor=0.0)
    with pytest.raises(dataclasses.FrozenInstanceError):
        epilogue.routed_scaling_factor = 2.0


@pytest.mark.smoke
def test_family_call_specs_are_frozen_and_differ_by_layout() -> None:
    pre = PrePermuteCall(arch=90, sm_count=1, layout=ContiguousLayoutSpec.tight_physical_psum())
    aligned_pre = dataclasses.replace(pre, layout=ContiguousLayoutSpec.aligned_per_row(128))
    post = PostPermuteCall(
        arch=90,
        sm_count=1,
        layout_key="tight_physical_psum",
        epilogue=RoutingEpilogueSpec(),
    )
    for spec in (pre, post):
        with pytest.raises(dataclasses.FrozenInstanceError):
            spec.arch = 100
    assert aligned_pre != pre
    assert len({pre, aligned_pre}) == 2
    assert post.layout_key == "tight_physical_psum"


_CANDIDATE_KEY = "grouped_gemm_candidate"


class _ExecutableGroupedCandidate(Kernel, MGroupedGEMMFwdInterface):
    """A registered implementation that writes zeros of the GEMM's output shape instead of
    compiling, preferred over every in-tree one."""

    builds = 0
    preferred_over = frozenset(MoEGroupedGEMMFwdOp.kernel_types)

    def __init__(self, call: MGroupedGEMMCall) -> None:
        super().__init__()
        type(self).builds += 1
        self.call = call

    def forward(self, a, b, layout_metadata, out=None, *, bias=None):
        zeros = a.new_zeros((*a.shape[:-1], b.shape[1]), dtype=self.call.cd_dtype)
        return zeros if out is None else out.copy_(zeros)


@pytest.fixture
def registered_candidate():
    """``_ExecutableGroupedCandidate`` registered for every grouped GEMM this test builds."""
    state = registry.snapshot()
    register_kernel_type("MoEGroupedGEMMFwdOp", _CANDIDATE_KEY, _ExecutableGroupedCandidate)
    yield
    registry.restore(state)


@pytest.mark.in_tree_kernels
@pytest.mark.smoke
@pytest.mark.skipif(not run_device_available(), reason="candidate test uses CUDA calls")
def test_injected_candidate_uses_common_selection_and_call_spec_cache(registered_candidate) -> None:
    device = torch.device(run_device())
    ends = torch.tensor([1], dtype=torch.int32, device=device)
    # A shape the in-tree kernel serves too: the registered candidate is preferred over it.
    a = torch.ones(1, 8, dtype=torch.bfloat16, device=device)
    b = torch.ones(1, 8, 8, dtype=torch.bfloat16, device=device)
    _ExecutableGroupedCandidate.builds = 0
    op = MoEGroupedGEMMFwdOp(_TIGHT, target=BUILTIN)
    op.request_tune()

    first = op(a, b, ends)
    second = op(a, b, ends)
    # More rows for the same experts is the same specialization.
    taller = op(torch.ones(3, 8, dtype=torch.bfloat16, device=device), b, ends * 3)

    assert first.shape == second.shape == (1, 8)
    assert taller.shape == (3, 8)
    assert op.eval_roofline() == (2 * 3 * 8 * 8, (3 * 8 + 1 * 8 * 8 + 3 * 8) * 2 + 4)

    out = torch.empty(1, 8, dtype=torch.bfloat16, device=device)
    assert op(a, b, ends, out=out) is out
    with pytest.raises(ValueError, match="out does not have the dtype of output"):
        op(a, b, ends, out=torch.empty(1, 8, dtype=torch.float32, device=device))


@pytest.mark.in_tree_kernels
@pytest.mark.smoke
def test_expert_mlp_installs_a_registered_implementation_in_both_gemms(
    registered_candidate,
) -> None:
    mlp = MoEExpertMLPFwdOp(_TIGHT)
    assert mlp._gate_up()._installed_kernel_types[_CANDIDATE_KEY] is _ExecutableGroupedCandidate
    assert mlp._down()._installed_kernel_types[_CANDIDATE_KEY] is _ExecutableGroupedCandidate
    assert MoEExpertMLPFwdOp(_TIGHT, "gelu_and_mul")._gate_up().activation == "gelu_and_mul"


@pytest.mark.smoke
@pytest.mark.skipif(not run_device_available(), reason="staged kernels require CUDA")
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_staged_tight_pre_post_round_trip(dtype: torch.dtype) -> None:
    """The tensor-only staged boundary preserves every routed contribution."""
    tokens, top_k, experts, hidden = 4, 2, 4, 64
    x = torch.randn(tokens, hidden, dtype=dtype, device=run_device())
    local_ids = torch.tensor(
        [[0, 1], [2, 3], [0, 2], [1, 3]], dtype=torch.int32, device=run_device()
    )
    weights = torch.rand(tokens, top_k, dtype=torch.float32, device=run_device())
    layout = ContiguousLayoutSpec.tight_physical_psum()

    pre = MoEPrePermuteFwdOp(layout, num_local_experts=experts)
    expert_input, metadata, inverse = pre(x, local_ids)
    assert expert_input.shape == (tokens * top_k, hidden)
    assert metadata.shape == (experts,)
    assert inverse.shape == (tokens * top_k,)

    token_rows = torch.arange(tokens * top_k, device=run_device()) // top_k
    assert torch.equal(expert_input[inverse.long()], x[token_rows])

    post = MoEPostPermuteFwdOp(layout)
    output = post(expert_input, weights, inverse)
    expected = x.float() * weights.sum(dim=1, keepdim=True)
    compare_outputs(output.float(), expected, post_permute_verification())
    assert pre.eval_roofline() == (0, 1616)
    assert post.eval_roofline() == (1024, 1600)

    # A routing scale other than one multiplies every output element once more.
    scaled = MoEPostPermuteFwdOp(layout, RoutingEpilogueSpec(routed_scaling_factor=2.0))
    output = scaled(expert_input, weights, inverse)
    compare_outputs(
        output.float(),
        2 * expected,
        post_permute_verification(scaled.epilogue.routed_scaling_factor),
    )
    assert scaled.eval_roofline() == (1024 + tokens * hidden, 1600)


@pytest.mark.skipif(not run_device_available(), reason="staged kernels require CUDA")
@pytest.mark.parametrize(
    "tokens,top_k,experts,hidden",
    [
        # Whole scan blocks, one gather block a token.
        pytest.param(512, 8, 128, 128, marks=pytest.mark.smoke),
        # Fewer tokens than SMs: each token's eight routes split over five blocks.
        pytest.param(32, 8, 128, 7168, marks=pytest.mark.full),
        # A partial last scan block, and a row narrower than one eight-element copy.
        pytest.param(513, 8, 64, 7, marks=pytest.mark.full),
        # One scan program, three routes a token over three blocks.
        pytest.param(5, 3, 4, 24, marks=pytest.mark.full),
    ],
)
def test_staged_tight_optimized_shapes_round_trip(
    tokens: int, top_k: int, experts: int, hidden: int
) -> None:
    x = torch.randn(tokens, hidden, dtype=torch.bfloat16, device=run_device())
    local_ids = (
        torch.arange(tokens * top_k, dtype=torch.int32, device=run_device())
        .remainder(experts)
        .reshape(tokens, top_k)
    )
    weights = torch.rand(tokens, top_k, dtype=torch.float32, device=run_device())
    layout = ContiguousLayoutSpec.tight_physical_psum()
    pre = MoEPrePermuteFwdOp(layout, num_local_experts=experts)

    expert_input, physical_ends, inverse = pre(x, local_ids)

    token_rows = torch.arange(tokens * top_k, device=run_device()) // top_k
    assert torch.equal(expert_input[inverse.long()], x[token_rows])
    counts = torch.bincount(local_ids.flatten().long(), minlength=experts)
    assert torch.equal(physical_ends, counts.cumsum(0).int())
    # Every row holds one route, inside its expert's segment.
    assert torch.equal(
        inverse.sort().values, torch.arange(tokens * top_k, device=run_device()).int()
    )
    owner = torch.searchsorted(physical_ends, inverse, right=True)
    assert torch.equal(owner, local_ids.flatten().long())
    output = MoEPostPermuteFwdOp(layout)(expert_input, weights, inverse)
    expected = x.float() * weights.sum(dim=1, keepdim=True)
    compare_outputs(output.float(), expected, post_permute_verification())


@pytest.mark.skipif(not run_device_available(), reason="staged kernels require CUDA")
@pytest.mark.parametrize(
    "tokens,some",
    [
        pytest.param(
            5, ["hidden_scales", "topk_weights"], marks=pytest.mark.smoke, id="one-scan-program"
        ),
        pytest.param(
            700, ["hidden_scales", "topk_weights"], marks=pytest.mark.full, id="three-scan-programs"
        ),
        pytest.param(5, ["hidden_scales"], marks=pytest.mark.full, id="scales-alone"),
        pytest.param(5, ["topk_weights"], marks=pytest.mark.full, id="weights-alone"),
    ],
)
def test_tight_pre_permute_carries_scales_and_weights(tokens: int, some: list[str]) -> None:
    """Each row holds its token's FP8 codes and e8m0 scales and its route's weight."""
    scales = {"G": 2} if "hidden_scales" in some else {}
    call = manifest_call(
        "MoEPrePermuteWithScalesFwdOp",
        {"D": "float8_e4m3fn", **({"S": "float8_e8m0fnu"} if scales else {})},
        T=tokens,
        H=256,
        K=6,
        num_local_experts=64,
        some=some,
        layout=_TIGHT_MOE_GROUPED_GEMM,
        **scales,
    )
    workload = MoEPrePermuteWithScalesWorkload(call)
    check(workload, MoEPrePermuteWithScalesFwdOp(**call.arguments()), *workload.gen_inputs())


@pytest.mark.smoke
@pytest.mark.parametrize("output", [3, 4], ids=["expert-scales", "expert-weights"])
def test_pre_permute_with_scales_check_rejects_one_wrong_route(output: int) -> None:
    """The workload's check fails a result whose one route holds a wrong scale or weight, and
    passes the reference itself."""
    call = manifest_call(
        "MoEPrePermuteWithScalesFwdOp",
        {"D": "float8_e4m3fn", "S": "float8_e8m0fnu"},
        T=5,
        H=256,
        K=6,
        G=2,
        num_local_experts=64,
        some=["hidden_scales", "topk_weights"],
        layout=_TIGHT_MOE_GROUPED_GEMM,
    )
    workload = MoEPrePermuteWithScalesWorkload(call, device="cpu")
    inputs = workload.gen_inputs()
    expected = workload.ref_program(*inputs)
    evidence = workload.verification(*inputs)
    compare_outputs(expected, expected, evidence)
    wrong = list(expected)
    wrong[output] = expected[output].clone()
    row = int(expected[2][0])
    wrong[output][row : row + 1].view(torch.uint8)[..., 0] ^= 1
    with pytest.raises(AssertionError):
        compare_outputs(tuple(wrong), expected, evidence)


@pytest.mark.smoke
@pytest.mark.skipif(not run_device_available(), reason="staged kernels require CUDA")
def test_aligned_pre_permute_carries_scales_and_weights_and_zeroes_padding() -> None:
    """An aligned layout's rows hold their token's scales and route's weight; its padding rows
    hold zero scales and weights."""
    tokens, top_k, experts, hidden, alignment = 4, 2, 4, 64, 4
    device = run_device()
    x = torch.randn(tokens, hidden, device=device).to(torch.float8_e4m3fn)
    scales = torch.rand(tokens, 2, device=device) + 0.5
    local_ids = torch.tensor([[0, 0], [0, 2], [2, 2], [2, 0]], dtype=torch.int32, device=device)
    weights = torch.rand(tokens, top_k, device=device) + 0.5
    pre = MoEPrePermuteWithScalesFwdOp(ContiguousLayoutSpec.aligned_per_row(alignment), experts)

    rows, _, inverse, row_scales, row_weights = pre(x, local_ids, scales, weights)

    token_rows = torch.arange(tokens * top_k, device=device) // top_k
    routed = inverse.long()
    assert torch.equal(rows[routed].view(torch.uint8), x[token_rows].view(torch.uint8))
    assert torch.equal(row_scales[routed], scales[token_rows])
    assert torch.equal(row_weights[routed], weights.flatten())
    padding = torch.ones(rows.shape[0], dtype=torch.bool, device=device)
    padding[routed] = False
    assert torch.count_nonzero(row_scales[padding]) == 0
    assert torch.count_nonzero(row_weights[padding]) == 0


@pytest.mark.sm90
@pytest.mark.cuda_graph(op="MoEPrePermuteWithScalesFwdOp")
@pytest.mark.smoke
def test_moe_pre_permute_with_scales_graph_replay() -> None:
    """DeepSeek-V4-Flash's decode call of FP8 rows with their e8m0 scales and the routing
    weights, replayed on a token whose routes regroup, several to one expert."""
    regrouped = [[200, 7, 200, 31, 7, 200]]
    call = manifest_call(
        "MoEPrePermuteWithScalesFwdOp",
        {"D": "float8_e4m3fn", "S": "float8_e8m0fnu"},
        T=len(regrouped),
        H=4096,
        K=len(regrouped[0]),
        G=32,
        num_local_experts=256,
        some=["hidden_scales", "topk_weights"],
        layout=_TIGHT_MOE_GROUPED_GEMM,
    )
    workload = MoEPrePermuteWithScalesWorkload(call)
    inputs = workload.gen_inputs()
    inputs[1].copy_(torch.tensor(regrouped))
    check_replay(workload, MoEPrePermuteWithScalesFwdOp(**call.arguments()), inputs)


@pytest.mark.sm90
@pytest.mark.cuda_graph(op="MoEPrePermuteFwdOp")
@pytest.mark.smoke
def test_moe_pre_permute_graph_replay() -> None:
    """DeepSeek-V4-Flash's decode call, replayed on a token whose routes regroup, several to one
    expert."""
    regrouped = [[200, 7, 200, 31, 7, 200]]
    call = manifest_call(
        "MoEPrePermuteFwdOp",
        {"D": "bfloat16"},
        T=len(regrouped),
        H=4096,
        K=len(regrouped[0]),
        num_local_experts=256,
        layout=_TIGHT_MOE_GROUPED_GEMM,
    )
    workload = MoEPrePermuteWorkload(call)
    inputs = workload.gen_inputs()
    inputs[1].copy_(torch.tensor(regrouped))
    check_replay(workload, MoEPrePermuteFwdOp(**call.arguments()), inputs)


@pytest.mark.smoke
@pytest.mark.skipif(not run_device_available(), reason="staged kernels require CUDA")
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_staged_aligned_per_row_pre_post_round_trip(dtype: torch.dtype) -> None:
    tokens, top_k, experts, hidden, alignment = 4, 2, 4, 64, 4
    x = torch.randn(tokens, hidden, dtype=dtype, device=run_device())
    local_ids = torch.tensor(
        [[0, 0], [0, 2], [2, 2], [2, 0]], dtype=torch.int32, device=run_device()
    )
    weights = torch.rand(tokens, top_k, dtype=torch.float32, device=run_device())
    layout = ContiguousLayoutSpec.aligned_per_row(alignment)
    capacity = tokens * top_k + experts * (alignment - 1)

    pre = MoEPrePermuteFwdOp(layout, num_local_experts=experts)
    expert_input, row_expert_ids, inverse = pre(x, local_ids)
    assert expert_input.shape == (capacity, hidden)
    assert row_expert_ids.shape == (capacity,)
    assert inverse.shape == (tokens * top_k,)

    token_rows = torch.arange(tokens * top_k, device=run_device()) // top_k
    assert torch.equal(expert_input[inverse.long()], x[token_rows])
    assert row_expert_ids.tolist() == [0] * 4 + [2] * 4 + [experts] * (capacity - 8)
    assert torch.count_nonzero(expert_input[8:]) == 0

    post = MoEPostPermuteFwdOp(layout)
    output = post(expert_input, weights, inverse)
    expected = x.float() * weights.sum(dim=1, keepdim=True)
    compare_outputs(output.float(), expected, post_permute_verification())


def _aligned(metadata_kind: str) -> dict:
    return {"contiguous": {"packing": "aligned", "metadata_kind": metadata_kind, "alignment": 128}}


def _gemm_call(dtype: torch.dtype, layout: dict, **row):
    return manifest_call(
        "MoEGroupedGEMMFwdOp", {"D": str(dtype).removeprefix("torch.")}, layout=layout, **row
    )


def _run(workload) -> torch.Tensor:
    """The op's output on the call's inputs, checked against the reference."""
    inputs = workload.gen_inputs()
    cls = MoEGroupedGEMMFwdOp if isinstance(workload, MoEGroupedGEMMWorkload) else MoEExpertMLPFwdOp
    op = cls(**workload.call.arguments())
    args, keywords = workload.call.signature.forward_arguments(inputs)
    out = op(*args, **keywords)
    compare_outputs(out, workload.ref_program(*inputs), workload.verification(*inputs))
    return out


@pytest.mark.parametrize(
    "layout,rows,dtype",
    [
        pytest.param(
            _aligned("per_row"),
            {"P": 128 * 9},
            torch.float16,
            marks=pytest.mark.smoke,
            id="aligned-per-row",
        ),
    ],
)
def test_grouped_gemm_runs_each_layout_through_the_op(layout, rows, dtype):
    """An aligned per-row call through the op matches the reference on every board."""
    num_experts = 6
    out = _run(
        MoEGroupedGEMMWorkload(_gemm_call(dtype, layout, K=512, E=num_experts, N=256, **rows))
    )
    assert out.dtype is dtype and out.shape[-1] == 256


def _uneven_rows(layout: dict, sizes: list) -> tuple:
    """Row count and metadata placing ``sizes[e]`` rows on expert ``e``, empty experts included.

    Tight rows pack; an aligned expert starts on a multiple of the alignment; per-row ids
    pad each expert to the alignment and close with one tile of unassigned rows; a masked
    slab records each expert's count.
    """
    if "masked" in layout:
        return len(sizes) * layout["masked"]["max_m"], list(sizes)
    spec = layout["contiguous"]
    align = spec["alignment"]
    if spec["metadata_kind"] == "per_row":
        ids = [g for g, size in enumerate(sizes) for _ in range(-(-size // align) * align)]
        ids += [len(sizes)] * align
        return len(ids), ids
    row, ends = 0, []
    for size in sizes:
        row = (row if spec["packing"] == "tight" else -(-row // align) * align) + size
        ends.append(row)
    return (row if spec["packing"] == "tight" else -(-row // align) * align), ends


@pytest.mark.parametrize(
    ("layout", "sizes", "activation", "some"),
    [
        pytest.param(
            _TIGHT_MOE_GROUPED_GEMM,
            [100, 0, 300, 128, 7, 64],
            None,
            (),
            marks=pytest.mark.smoke,
            id="tight-psum",
        ),
        # 142 rows an expert on average: on H200 the unfused ping-pong 64-row tiles.
        pytest.param(
            _TIGHT_MOE_GROUPED_GEMM,
            [200, 0, 300, 129, 70, 150],
            None,
            ("bias",),
            marks=pytest.mark.full,
            id="tight-psum-pingpong-bias",
        ),
        pytest.param(
            _aligned("physical_psum"),
            [300] * 32,
            None,
            (),
            marks=pytest.mark.full,
            id="aligned-psum-32-experts",
        ),
        pytest.param(
            {"masked": {"max_m": 256}},
            [100, 0, 256, 33],
            None,
            (),
            marks=pytest.mark.full,
            id="masked",
        ),
        # A bias under each layout; the gate/up bias stacked and interleaved.
        pytest.param(
            _aligned("per_row"),
            [100, 0, 300, 128, 7, 64],
            None,
            ("bias",),
            marks=pytest.mark.full,
            id="aligned-per-row-bias",
        ),
        pytest.param(
            {"masked": {"max_m": 256}},
            [100, 0, 256, 33],
            "swigluoai",
            ("bias",),
            marks=pytest.mark.full,
            id="masked-swigluoai-bias",
        ),
        pytest.param(
            {"contiguous": {"packing": "tight", "metadata_kind": "per_row", "alignment": 1}},
            [100, 0, 300, 128, 7, 64],
            None,
            ("bias",),
            marks=pytest.mark.full,
            id="tight-per-row-bias",
        ),
        pytest.param(
            _aligned("physical_psum"),
            [100, 0, 300, 128, 7, 64],
            "silu_and_mul",
            ("bias",),
            marks=pytest.mark.full,
            id="aligned-psum-silu-bias",
        ),
    ],
)
def test_grouped_gemm_writes_every_defined_row_of_uneven_experts(layout, sizes, activation, some):
    """Uneven experts, an empty one included, into a poisoned ``out``: every defined row is
    written and matches the reference."""
    _check_every_defined_row_written(layout, sizes, activation, some, n=256)


def _check_every_defined_row_written(
    layout, sizes, activation, some, n, k=512, dtype=torch.bfloat16, tune=False
):
    """Run *sizes* rows an expert into a poisoned ``out`` and check every defined row.

    Returns the op and the template specs its launch compiled.
    """
    rows, metadata = _uneven_rows(layout, sizes)
    extra = {} if activation is None else {"activation": activation}
    extra |= {"some": list(some)} if some else {}
    rows_arg = {} if "masked" in layout else {"P": rows}
    call = _gemm_call(dtype, layout, K=k, E=len(sizes), N=n, **rows_arg, **extra)
    workload = MoEGroupedGEMMWorkload(call)
    a, b, _, bias = workload.gen_inputs()
    metadata = torch.tensor(metadata, dtype=torch.int32, device=a.device)
    out = torch.full((*a.shape[:-1], n), 1e4, dtype=dtype, device=a.device)
    op = MoEGroupedGEMMFwdOp(**call.arguments())
    if tune:
        op.request_tune()
    with pytest.MonkeyPatch.context() as patch:
        specs = record_specs(patch)
        assert op(a, b, metadata, out=out, bias=bias) is out
    compare_outputs(
        out,
        workload.ref_program(a, b, metadata, bias),
        workload.verification(a, b, metadata, bias),
    )
    return op, specs


def _spec_reached(specs: list):
    """The one template spec a launch compiled."""
    (spec,) = specs
    return spec


def _assert_spec(spec, expected: dict) -> None:
    for field, value in expected.items():
        assert getattr(spec, field) == value, (field, spec)


@pytest.mark.smoke
def test_grouped_gemm_adds_the_bias_on_skewed_experts_past_the_pingpong_band():
    """Skewed experts past the ping-pong band with a bias: on H200 the 64x192 ping-pong tile,
    its last column tile 80 columns, every group's ragged last row tile included."""
    sizes = [360, 34, 103, 889, 352, 155, 1993, 31, 363, 749, 160, 899, 142, 558, 0, 55]
    _check_every_defined_row_written(_TIGHT_MOE_GROUPED_GEMM, sizes, None, ("bias",), n=1040, k=768)


@pytest.mark.smoke
def test_grouped_gemm_writes_every_defined_row_of_short_experts_on_pingpong_tiles():
    """16 experts of a few rows, one past a 64-row tile, at the width where H200's selector
    takes 64x256 ping-pong tiles: a CTA's two warp-groups run partly filled tiles of
    different experts."""
    sizes = [100, 0, 30, 64, 7, 0, 20, 5, 1, 2, 3, 4, 8, 6, 3, 3]
    _check_every_defined_row_written(_TIGHT_MOE_GROUPED_GEMM, sizes, None, (), n=4096)


@pytest.mark.smoke
def test_grouped_gemm_writes_every_defined_row_of_short_experts_on_boxed_pingpong_tiles():
    """16 experts of a few rows, one past a 64-row tile, gated at the width and depth where
    H200's selector takes the short-group tile with A in 16-row boxes, ping-pong: a CTA's two
    warp-groups run partly filled tiles of different experts."""
    sizes = [100, 0, 30, 64, 7, 0, 20, 5, 1, 2, 3, 4, 8, 6, 3, 3]
    _check_every_defined_row_written(
        _TIGHT_MOE_GROUPED_GEMM, sizes, "silu_and_mul", (), n=1024, k=2048
    )


_RAGGED = [100, 0, 300, 128, 7, 64]
_RAGGED_WIDE = [700, 0, 1300, 128, 7, 937]
_TWO_WGS = {"block_m": 128, "num_math_warpgroups": 2, "pingpong": False}
_ONE_WG = {"block_m": 64, "num_math_warpgroups": 1, "pingpong": False}


@pytest.mark.sm90
@pytest.mark.in_tree_kernels
@pytest.mark.smoke
def test_grouped_gemm_aligned_per_row_reads_no_padding_row():
    """Aligned per-row ids: rows follow their expert's B, and the padding rows and the tail of
    unassigned rows are never read back. The tile is as tall as the alignment on every board."""
    _, specs = _check_every_defined_row_written(
        _aligned("per_row"), [100, 0, 300, 128, 7], None, (), n=512, k=512
    )
    _assert_spec(
        _spec_reached(specs),
        {"gemm_type": GEMMType.M_GROUPED_ALIGNED_PER_ROW, "block_m": 128},
    )


@pytest.mark.sm90
@pytest.mark.in_tree_kernels
@pytest.mark.parametrize(
    "sizes, n, k, expected",
    [
        # Two math warp-groups split each 128-row tile.
        pytest.param(
            _RAGGED,
            2048,
            1024,
            {**_TWO_WGS, "epilogue_stage_n": 0},
            marks=pytest.mark.smoke,
            id="two-wgs",
        ),
        # 512 rows an expert at one K block: the selector's 64-row tile, past the ping-pong
        # band, keeps one math warp-group.
        pytest.param(
            _RAGGED_WIDE,
            1024,
            64,
            {**_ONE_WG, "a_box_rows": 0},
            marks=pytest.mark.full,
            id="one-wg",
        ),
        # A mean of 512 rows an expert: the 128x256 tile stages its output in 64-column
        # chunks through two buffers in turn.
        pytest.param(
            _RAGGED_WIDE,
            4096,
            1024,
            {**_TWO_WGS, "block_n": 256, "epilogue_stage_n": 64, "epilogue_buffers": 2},
            marks=pytest.mark.full,
            id="two-buffer-epilogue",
        ),
    ],
)
def test_grouped_gemm_masks_each_experts_last_tight_tile(sizes, n, k, expected):
    """Tight rows: an expert's ragged last tile is stored under a row mask, not over the next
    expert's rows, on each tile the H200 selector routes these inputs to."""
    skip_off_a_132_sm_h200()
    _, specs = _check_every_defined_row_written(_TIGHT_MOE_GROUPED_GEMM, sizes, None, (), n=n, k=k)
    _assert_spec(_spec_reached(specs), expected)


@pytest.mark.sm90
@pytest.mark.in_tree_kernels
@pytest.mark.parametrize(
    "tune",
    [
        pytest.param(False, marks=pytest.mark.smoke, id="untuned"),
        pytest.param(True, marks=pytest.mark.full, id="tuned"),
    ],
)
@FAIL_ON_SKIPPED_CANDIDATE
def test_masked_grouped_gemm_tuned(monkeypatch, tune):
    """Untuned, the masked grouped GEMM times no candidate; in tuned mode it times every legal
    tile of the call, publishes one, and still writes every defined row."""
    readings = count_tuning_readings(monkeypatch)
    op, _ = _check_every_defined_row_written(
        {"masked": {"max_m": 256}}, [100, 0, 256, 33], None, (), n=1024, k=512, tune=tune
    )
    (kernel,) = op.iter_kernels()
    assert_swept(kernel, readings, tune)


@pytest.mark.sm90
@pytest.mark.in_tree_kernels
@pytest.mark.smoke
def test_a_tuned_contiguous_grouped_gemm_keeps_the_per_launch_selector(monkeypatch):
    """A contiguous layout's entry serves every row count, so tuned mode times nothing there
    and each launch keeps the selector's tile."""
    readings = count_tuning_readings(monkeypatch)
    op, _ = _check_every_defined_row_written(
        _TIGHT_MOE_GROUPED_GEMM, _RAGGED, None, (), n=2048, k=1024, tune=True
    )
    (kernel,) = op.iter_kernels()
    assert readings == []
    assert all(value is None for value in kernel.config.values())


# 384 rows an expert unfused, past the H200 band where the ping-pong tile's slots hold more
# rows, and 128 rows an expert fused, inside its band.
_PINGPONG_UNFUSED = [500, 0, 700, 384, 7, 713]
_PINGPONG_FUSED = [200, 0, 300, 64, 7, 1, 150, 90, 200, 129, 170, 111, 160, 140, 128, 198]


def _check_pingpong_tiles(sizes, activation, n, k, dtype=torch.bfloat16):
    """Run *sizes* rows an expert on H200's ping-pong tiles; returns the spec reached."""
    skip_off_a_132_sm_h200()
    _, specs = _check_every_defined_row_written(
        _TIGHT_MOE_GROUPED_GEMM, sizes, activation, (), n=n, k=k, dtype=dtype
    )
    spec = _spec_reached(specs)
    _assert_spec(spec, {"block_m": 64, "pingpong": True, "a_box_rows": 0})
    # More tiles than two a CTA: each warp-group runs several.
    tile_n = spec.block_n // 2 if activation else spec.block_n
    row_tiles = sum(-(-size // spec.block_m) for size in sizes)
    assert row_tiles * -(-n // tile_n) > 2 * spec.num_sms
    return spec


@pytest.mark.sm90
@pytest.mark.in_tree_kernels
@pytest.mark.parametrize(
    "sizes, activation, n, dtype",
    [
        pytest.param(
            _PINGPONG_UNFUSED, None, 4096, torch.bfloat16, marks=pytest.mark.smoke, id="none"
        ),
        pytest.param(
            _PINGPONG_FUSED,
            "silu_and_mul",
            2048,
            torch.float16,
            marks=pytest.mark.smoke,
            id="silu-fp16",
        ),
    ],
)
def test_grouped_gemm_runs_tight_pingpong_tiles_in_turn(sizes, activation, n, dtype):
    """Ping-pong: the two math warp-groups take a CTA's 64-row tiles in turn, each skipping the
    other's ring stages and sharing one staging buffer, over more K blocks than the ring holds.
    Each CTA runs several tiles through empty experts and ragged last tiles."""
    spec = _check_pingpong_tiles(sizes, activation, n, 1024, dtype)
    assert -(-1024 // spec.block_k) > spec.num_stages


@pytest.mark.sm90
@pytest.mark.in_tree_kernels
@pytest.mark.parametrize(
    "sizes, activation, n",
    [
        pytest.param(_PINGPONG_UNFUSED, None, 4096, marks=pytest.mark.smoke, id="none"),
        pytest.param(_PINGPONG_FUSED, "silu_and_mul", 2048, marks=pytest.mark.full, id="silu"),
    ],
)
def test_grouped_gemm_runs_tight_pingpong_tiles_of_one_k_block(sizes, activation, n):
    """Ping-pong over one K block: each warp-group's mainloop is one step, so the two groups'
    epilogues follow each other at once."""
    spec = _check_pingpong_tiles(sizes, activation, n, 64)
    assert -(-64 // spec.block_k) == 1


# Experts ending inside the first 16-row box, on a box edge, one row past it and past three
# boxes, so tiles issue one to four boxes; one expert spans two 64-row tiles.
_BOXED = [2, 0, 7, 16, 17, 33, 64, 70, 1] * 4


@pytest.mark.sm90
@pytest.mark.in_tree_kernels
@pytest.mark.parametrize(
    "activation, n",
    [
        pytest.param(None, 4096, marks=pytest.mark.smoke, id="none"),
        pytest.param("silu_and_mul", 2048, marks=pytest.mark.full, id="silu"),
    ],
)
def test_grouped_gemm_loads_a_in_boxes_of_the_live_rows(activation, n):
    """Short tight experts on H200: a tile loads A in 16-row boxes and skips those past its
    live rows, the stale rows of skipped boxes reaching no stored row while each CTA runs
    several tiles of different experts."""
    skip_off_a_132_sm_h200()
    _, specs = _check_every_defined_row_written(
        _TIGHT_MOE_GROUPED_GEMM, _BOXED, activation, (), n=n, k=1024
    )
    _assert_spec(_spec_reached(specs), {"a_box_rows": 16, "block_m": 64})


@pytest.mark.sm90
@pytest.mark.in_tree_kernels
@pytest.mark.smoke
def test_grouped_gemm_aligned_psum_starts_each_expert_on_the_alignment():
    """Aligned psum rows: each expert starts at the previous end rounded up to the alignment,
    which the tile height follows on every board."""
    _, specs = _check_every_defined_row_written(
        _aligned("physical_psum"), _RAGGED, None, (), n=2048, k=1024
    )
    _assert_spec(
        _spec_reached(specs),
        {"gemm_type": GEMMType.M_GROUPED_ALIGNED_PSUM, "block_m": 128},
    )


@pytest.mark.sm90
@pytest.mark.in_tree_kernels
@pytest.mark.parametrize(
    "counts, max_m, expected",
    [
        pytest.param([100, 0, 256, 33], 256, _ONE_WG, marks=pytest.mark.smoke, id="one-wg"),
        pytest.param([100, 200, 300, 400], 512, _TWO_WGS, marks=pytest.mark.full, id="two-wgs"),
    ],
)
def test_grouped_gemm_masked_slabs_on_each_tile_height(counts, max_m, expected):
    """Masked slabs: only the first ``counts[e]`` rows of each slab are written and checked,
    on one math warp-group's 64-row tiles and on two groups' 128-row tiles."""
    skip_off_a_132_sm_h200()
    _, specs = _check_every_defined_row_written(
        {"masked": {"max_m": max_m}}, counts, None, (), n=1024, k=512
    )
    _assert_spec(_spec_reached(specs), expected)


@pytest.mark.sm90
@pytest.mark.in_tree_kernels
@pytest.mark.parametrize(
    "sizes, activation, n, expected",
    [
        pytest.param(
            [400, 0, 600, 128, 7, 401],
            "silu_and_mul",
            512,
            _TWO_WGS,
            marks=pytest.mark.smoke,
            id="silu-two-wgs",
        ),
        pytest.param(
            _RAGGED, "gelu_and_mul", 1024, _TWO_WGS, marks=pytest.mark.full, id="gelu-two-wgs"
        ),
        # gelu_and_mul has no H200 ping-pong band, so a 64-row tile keeps one math warp-group.
        pytest.param(
            [40, 0, 60, 64, 7, 21],
            "gelu_and_mul",
            256,
            _ONE_WG,
            marks=pytest.mark.full,
            id="gelu-one-wg",
        ),
    ],
)
def test_grouped_gemm_fuses_the_gated_activation_on_each_tile_height(
    sizes, activation, n, expected
):
    """The fused epilogue half-loads gate and up into one B tile and stores N / 2 columns;
    ragged tight experts take the row-masked store at the halved tile width."""
    skip_off_a_132_sm_h200()
    _, specs = _check_every_defined_row_written(
        _TIGHT_MOE_GROUPED_GEMM, sizes, activation, (), n=n, k=512
    )
    _assert_spec(_spec_reached(specs), expected)


_BIAS_SKEWED = [100, 0, 300, 7]
_BIAS_SHORT = [30, 0, 60, 7]


@pytest.mark.sm90
@pytest.mark.in_tree_kernels
@pytest.mark.parametrize(
    "layout, sizes, activation, n, k, expected",
    [
        # The interleaved B and its bias on the ping-pong 64x256 tile, an output tail of 8
        # columns and a K tail.
        pytest.param(
            _TIGHT_MOE_GROUPED_GEMM,
            _BIAS_SKEWED,
            "swigluoai",
            136,
            72,
            {"block_m": 64, "block_n": 256, "pingpong": True},
            marks=pytest.mark.smoke,
            id="swigluoai-pingpong",
        ),
        # Short experts: A in 16-row boxes over tiles that load one to four boxes.
        pytest.param(
            _TIGHT_MOE_GROUPED_GEMM,
            _BIAS_SHORT,
            "swigluoai",
            136,
            1024,
            {"a_box_rows": 16, "block_k": 128},
            marks=pytest.mark.full,
            id="swigluoai-a-boxes",
        ),
        # The tallest tile, two math warp-groups, under a 256-row alignment.
        pytest.param(
            {"contiguous": {"packing": "aligned", "metadata_kind": "per_row", "alignment": 256}},
            _BIAS_SKEWED,
            "swigluoai",
            136,
            64,
            {"block_m": 256, "num_math_warpgroups": 2},
            marks=pytest.mark.full,
            id="swigluoai-block-m-256",
        ),
        # A stacked gate/up B over 128-wide K steps with an output tail.
        pytest.param(
            _TIGHT_MOE_GROUPED_GEMM,
            _BIAS_SHORT,
            "silu_and_mul",
            72,
            1024,
            {"block_k": 128},
            marks=pytest.mark.full,
            id="silu-tail",
        ),
        # The two-buffer staged epilogue over full and ragged tiles, with an output tail.
        pytest.param(
            _TIGHT_MOE_GROUPED_GEMM,
            _RAGGED_WIDE,
            None,
            1040,
            64,
            {"block_m": 128, "epilogue_stage_n": 64, "epilogue_buffers": 2},
            marks=pytest.mark.full,
            id="none-two-buffer-epilogue",
        ),
    ],
)
def test_grouped_gemm_adds_the_bias_at_the_tile_bounds(layout, sizes, activation, n, k, expected):
    """At the tile shapes the H200 selector routes these inputs to, with an output tail, every
    defined row of uneven experts, one of them empty, meets the grouped GEMM's contract with a
    bias."""
    skip_off_a_132_sm_h200()
    _, specs = _check_every_defined_row_written(layout, sizes, activation, ("bias",), n=n, k=k)
    _assert_spec(_spec_reached(specs), expected)


# WGMMA exists on SM90 and not on SM80, SM86 or SM89, so the grouped GEMM takes a different
# path on each side. Each test parametrized over these runs on the device whose mark it carries.
_GROUPED_GEMM_ARCHITECTURES = [
    pytest.param(80, marks=pytest.mark.sm80),
    pytest.param(86, marks=pytest.mark.sm86),
    pytest.param(89, marks=pytest.mark.sm89),
    pytest.param(90, marks=pytest.mark.sm90),
]


@pytest.mark.parametrize("_architecture", _GROUPED_GEMM_ARCHITECTURES)
@pytest.mark.smoke
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_grouped_gemm_tight_per_row_matches_the_psum_layout(_architecture, dtype):
    """Per-row ids on tight rows, an empty group included: the psum layout's exact output.

    SM90 runs the WGMMA template; SM80, SM86 and SM89 have no WGMMA and run MMA tiles.
    """
    sizes = [100, 0, 300, 128, 7, 64]
    tight_per_row = {"contiguous": {"packing": "tight", "metadata_kind": "per_row", "alignment": 1}}
    call = _gemm_call(dtype, tight_per_row, K=1024, E=len(sizes), N=2048, P=sum(sizes))
    workload = MoEGroupedGEMMWorkload(call)
    a, b, _, _ = workload.gen_inputs()
    # Unit-scale operands distinguish wrong expert selection under the shared policy.
    a, b = torch.randn_like(a), torch.randn_like(b)
    counts = torch.tensor(sizes, device=a.device)
    ids = torch.repeat_interleave(torch.arange(len(sizes), device=a.device), counts).int()
    op = MoEGroupedGEMMFwdOp(ContiguousLayoutSpec.tight_per_row())
    out = op(a, b, ids)
    compare_outputs(out, workload.ref_program(a, b, ids), workload.verification(a, b, ids))
    psum = MoEGroupedGEMMFwdOp(ContiguousLayoutSpec.tight_physical_psum())
    assert torch.equal(out, psum(a, b, counts.cumsum(0).int()))


@pytest.mark.parametrize(
    "activation",
    [
        pytest.param("silu_and_mul", marks=pytest.mark.smoke),
        pytest.param("gelu_and_mul", marks=pytest.mark.full),
    ],
)
def test_grouped_gemm_fuses_the_gated_activation(activation):
    """With ``activation`` the op hands the kernel a gate||up ``b`` and gets ffn columns back."""
    num_experts = 6
    call = _gemm_call(
        torch.bfloat16,
        _TIGHT_MOE_GROUPED_GEMM,
        P=600,
        K=512,
        E=num_experts,
        N=192,
        activation=activation,
    )
    out = _run(MoEGroupedGEMMWorkload(call))
    assert out.shape == (600, 192)


@pytest.mark.smoke
def test_grouped_gemm_adds_the_bias_on_tight_rows_off_the_tile_grid():
    """A gate/up ``bias`` in ``b``'s interleaved row order, on tight rows whose output width is
    off the tile grid, is added before swigluoai."""
    call = _gemm_call(
        torch.bfloat16,
        _TIGHT_MOE_GROUPED_GEMM,
        P=600,
        K=512,
        E=6,
        N=192,
        activation="swigluoai",
        some=["bias"],
    )
    out = _run(MoEGroupedGEMMWorkload(call))
    assert out.shape == (600, 192)


@pytest.mark.smoke
def test_grouped_gemm_clamps_swigluoai_at_its_limit():
    """Gate and up products at 7, at its bfloat16 neighbours and past it on both sides meet the
    clamped swigluoai."""
    limit_pairs = [
        (gate, up)
        for gate in (6.96875, 7.0, 7.03125, 9.0)
        for up in (-9.0, -7.03125, -7.0, -6.96875, 6.96875, 7.0, 7.03125, 9.0)
    ]
    rows, k = len(limit_pairs), 64
    call = _gemm_call(
        torch.bfloat16, _TIGHT_MOE_GROUPED_GEMM, P=rows, K=k, E=1, N=8, activation="swigluoai"
    )
    workload = MoEGroupedGEMMWorkload(call)
    # Row i of a is the i-th unit vector, so row i of the product is column i of b.
    a = torch.eye(rows, k, dtype=torch.bfloat16, device=run_device())
    b = torch.zeros(1, 16, k, dtype=torch.bfloat16, device=run_device())
    for i, (gate, up) in enumerate(limit_pairs):
        b[0, 0::2, i], b[0, 1::2, i] = gate, up
    metadata = torch.tensor([rows], dtype=torch.int32, device=run_device())
    out = MoEGroupedGEMMFwdOp(**call.arguments())(a, b, metadata)
    inputs = (a, b, metadata, None)
    compare_outputs(out, workload.ref_program(*inputs), workload.verification(*inputs))


@pytest.mark.smoke
def test_grouped_gemm_dims_off_the_tile_grid():
    """Cover non-tile-aligned K and N."""
    num_experts = 6
    _run(
        MoEGroupedGEMMWorkload(
            _gemm_call(torch.bfloat16, _TIGHT_MOE_GROUPED_GEMM, P=200, K=96, E=num_experts, N=192)
        )
    )


@pytest.mark.smoke
def test_grouped_gemm_fp32_output_and_preallocated_out():
    num_experts = 6
    call = _gemm_call(
        torch.bfloat16,
        _TIGHT_MOE_GROUPED_GEMM,
        P=600,
        K=512,
        E=num_experts,
        N=256,
        out_dtype="float32",
    )
    workload = MoEGroupedGEMMWorkload(call)
    a, b, metadata, _ = workload.gen_inputs()
    op = MoEGroupedGEMMFwdOp(**call.arguments())
    out = torch.empty(600, 256, dtype=torch.float32, device=run_device())
    assert op(a, b, metadata, out=out) is out
    compare_outputs(
        out, workload.ref_program(a, b, metadata), workload.verification(a, b, metadata)
    )


@pytest.mark.sm90
@pytest.mark.in_tree_kernels
@pytest.mark.smoke
def test_a_published_config_pins_the_spec_of_the_next_launch(monkeypatch):
    """Assigning ``config`` on the grouped GEMM kernel compiles the next launch at the spec it
    pins; a later change to the assigned dict publishes nothing."""
    import tileops._kernels.gemm.persistent.template as template

    compiled = []
    build = template._grouped_gemm_kernel

    def recording(spec):
        compiled.append((spec.block_m, spec.block_n))
        return build(spec)

    monkeypatch.setattr(template, "_grouped_gemm_kernel", recording)
    call = _gemm_call(torch.bfloat16, _aligned("per_row"), P=128 * 9, K=512, E=6, N=256)
    workload = MoEGroupedGEMMWorkload(call)
    inputs = workload.gen_inputs()
    args, keywords = call.signature.forward_arguments(inputs)
    op = MoEGroupedGEMMFwdOp(**call.arguments())
    op(*args, **keywords)
    (selected,) = compiled
    pinned = (128, 64) if selected != (128, 64) else (128, 128)
    # The tile at a two-stage ring and a whole-tile epilogue, which every such tile fits.
    config = {
        "block_m": pinned[0],
        "block_n": pinned[1],
        "num_stages": 2,
        "epilogue_stage_n": 0,
        "epilogue_buffers": 1,
    }
    (kernel,) = op.iter_kernels()
    kernel.config = config
    config["block_n"] = 256
    out = op(*args, **keywords)
    assert compiled == [selected, pinned]
    compare_outputs(out, workload.ref_program(*inputs), workload.verification(*inputs))


@pytest.mark.parametrize(
    "op_name",
    [
        pytest.param("MoEGroupedGEMMFwdOp", marks=pytest.mark.smoke),
        pytest.param("MoEExpertMLPFwdOp", marks=pytest.mark.full),
    ],
)
def test_out_is_keyword_only_and_is_the_output(op_name):
    """``out`` is written and returned when passed by keyword, and refused by position."""
    if op_name == "MoEGroupedGEMMFwdOp":
        call = _gemm_call(torch.bfloat16, _TIGHT_MOE_GROUPED_GEMM, P=64, K=64, E=2, N=64)
        workload, op = MoEGroupedGEMMWorkload(call), MoEGroupedGEMMFwdOp(**call.arguments())
    else:
        call = manifest_call(
            op_name, {"D": "bfloat16"}, layout=_TIGHT_MOE_GROUPED_GEMM, P=64, H=128, E=2, F=64
        )
        workload, op = MoEExpertMLPWorkload(call), MoEExpertMLPFwdOp(**call.arguments())
    inputs = workload.gen_inputs()
    required = [t for t in inputs if t is not None]
    out = torch.full_like(op(*required), float("nan"))
    with pytest.raises(TypeError):
        op(*required, out)
    assert op(*required, out=out) is out
    compare_outputs(out, workload.ref_program(*inputs), workload.verification(*inputs))


@pytest.mark.smoke
def test_expert_mlp_out_may_be_its_input_but_not_the_down_weights():
    """The gate/up GEMM reads ``expert_input`` before the down GEMM writes ``out``, which reads
    ``w_down`` while it writes."""
    call = manifest_call(
        "MoEExpertMLPFwdOp",
        {"D": "bfloat16"},
        layout=_TIGHT_MOE_GROUPED_GEMM,
        P=64,
        H=128,
        E=2,
        F=64,
    )
    workload, op = MoEExpertMLPWorkload(call), MoEExpertMLPFwdOp(**call.arguments())
    inputs = workload.gen_inputs()
    expected = workload.ref_program(*inputs)
    expert_input, w_gate_up, w_down, metadata = inputs[:4]
    assert op(expert_input, w_gate_up, w_down, metadata, out=expert_input) is expert_input
    compare_outputs(expert_input, expected, workload.verification(*inputs))
    buffer = w_down.clone().view(-1)
    out = buffer[: expected.numel()].view_as(expected)
    before = buffer.clone()
    with pytest.raises(ValueError, match="out must not overlap w_down"):
        op(expected.clone(), w_gate_up, buffer.view_as(w_down), metadata, out=out)
    assert torch.equal(buffer, before)


@pytest.mark.smoke
def test_grouped_gemm_refuses_a_strided_out():
    """The output buffer is declared contiguous; a strided one is refused before the kernel."""
    workload = MoEGroupedGEMMWorkload(
        _gemm_call(torch.bfloat16, _TIGHT_MOE_GROUPED_GEMM, P=64, K=64, E=2, N=64)
    )
    op = MoEGroupedGEMMFwdOp(ContiguousLayoutSpec.tight_physical_psum())
    out = torch.empty(64, 128, dtype=torch.bfloat16, device=run_device())[:, ::2]
    with pytest.raises(ValueError, match="out must be contiguous"):
        op(*workload.gen_inputs()[:3], out=out)


@pytest.mark.sm90
@pytest.mark.smoke
@pytest.mark.parametrize(
    "dtype,activation",
    [
        pytest.param(torch.bfloat16, "silu_and_mul", id="bf16-silu"),
        pytest.param(torch.float16, "gelu_and_mul", id="fp16-gelu"),
    ],
)
def test_expert_mlp_composes_two_template_gemms(dtype, activation):
    """The MLP is two template GEMMs; the first carries the activation and halves its width."""
    num_experts = 6
    call = manifest_call(
        "MoEExpertMLPFwdOp",
        {"D": str(dtype).removeprefix("torch.")},
        layout=_TIGHT_MOE_GROUPED_GEMM,
        activation=activation,
        P=600,
        H=256,
        E=num_experts,
        F=192,
    )
    out = _run(MoEExpertMLPWorkload(call))
    assert out.dtype is dtype and out.shape == (600, 256)


@pytest.mark.sm90
@pytest.mark.smoke
def test_expert_mlp_adds_both_biases_in_float16():
    """In float16, ``b_gate_up`` goes to the first GEMM before swigluoai and ``b_down`` to the
    second."""
    dtype = torch.float16
    call = manifest_call(
        "MoEExpertMLPFwdOp",
        {"D": "float16"},
        layout=_TIGHT_MOE_GROUPED_GEMM,
        activation="swigluoai",
        some=["b_gate_up", "b_down"],
        P=600,
        H=256,
        E=6,
        F=192,
    )
    out = _run(MoEExpertMLPWorkload(call))
    assert out.dtype is dtype and out.shape == (600, 256)


@pytest.mark.sm89
@pytest.mark.smoke
def test_expert_mlp_in_tuned_mode_serves_repeated_calls():
    """In tuned mode the expert MLP, on swigluoai with both biases, matches the reference on
    the call that tunes its two GEMMs and on the next one, which reuses them."""
    call = manifest_call(
        "MoEExpertMLPFwdOp",
        {"D": "bfloat16"},
        layout=_TIGHT_MOE_GROUPED_GEMM,
        activation="swigluoai",
        some=["b_gate_up", "b_down"],
        P=600,
        H=256,
        E=6,
        F=192,
    )
    workload = MoEExpertMLPWorkload(call)
    inputs = workload.gen_inputs()
    op = MoEExpertMLPFwdOp(**call.arguments())
    op.request_tune()
    expected = workload.ref_program(*inputs)
    args, keywords = call.signature.forward_arguments(inputs)
    for _ in range(2):
        compare_outputs(op(*args, **keywords), expected, workload.verification(*inputs))


def _grouped_call(**facts) -> MGroupedGEMMCall:
    return MGroupedGEMMCall(
        **{
            "arch": 90,
            "sm_count": 132,
            "kind": "contiguous",
            "packing": "tight",
            "metadata_kind": "physical_psum",
            "ab_dtype": torch.bfloat16,
            "cd_dtype": torch.bfloat16,
            "num_groups": 2,
            "m": 8,
            "n": 16,
            "k": 64,
            **facts,
        }
    )


@pytest.mark.sm90
@pytest.mark.in_tree_kernels
@pytest.mark.smoke
@pytest.mark.parametrize(
    ("layout", "activation", "facts", "reason"),
    [
        pytest.param("tight", None, {"k": 60}, "steps K by 8", id="k-off-8"),
        pytest.param("tight", None, {"n": 12}, "N a multiple of 8", id="n-off-8"),
        pytest.param(
            "tight",
            "silu_and_mul",
            {"n": 24, "activation": "silu_and_mul"},
            "N a multiple of 16",
            id="fused-n-off-16",
        ),
        pytest.param(
            "aligned8",
            None,
            {"packing": "aligned", "metadata_kind": "per_row", "alignment": 8},
            "tile height",
            id="alignment-off-a-tile",
        ),
    ],
)
def test_grouped_gemm_refuses_what_the_template_cannot_run(layout, activation, facts, reason):
    spec = (
        ContiguousLayoutSpec.aligned_per_row(8)
        if layout == "aligned8"
        else ContiguousLayoutSpec.tight_physical_psum()
    )
    op = MoEGroupedGEMMFwdOp(spec, **({"activation": activation} if activation else {}))
    with pytest.raises(ValueError, match=reason):
        op.key_for("grouped_gemm", _grouped_call(**facts))


# The tensors a grouped GEMM reads while it writes ``out``, in the order the op takes them.
_GROUPED_GEMM_READS = ("a", "b", "layout_metadata", "bias")


def _grouped_gemm_in_workspace(beside: str, into: int) -> tuple:
    """A tight grouped GEMM whose inputs and ``out`` are views of one ``uint8`` workspace, as a
    serving framework slices them: each input after a gap as large as ``out``, and ``out`` in
    the gap before the input *beside* names, its last *into* elements on that input's first
    bytes and overlapping no other input.

    Returns:
        The op, its inputs by name, ``out``, the workload and the workspace.
    """
    rows, cols = 128, 64
    call = _gemm_call(
        torch.bfloat16, _TIGHT_MOE_GROUPED_GEMM, P=rows, K=64, E=2, N=cols, some=["bias"]
    )
    workload = MoEGroupedGEMMWorkload(call)
    inputs = dict(zip(_GROUPED_GEMM_READS, workload.gen_inputs(), strict=True))
    out_like = torch.empty(rows, cols, dtype=torch.bfloat16)
    starts, end = {}, 0
    for name, t in inputs.items():
        starts[name] = end + out_like.nbytes
        end = starts[name] + -(-t.nbytes // 256) * 256
    workspace = torch.zeros(end, dtype=torch.uint8, device=run_device())

    def view(start: int, like: torch.Tensor) -> torch.Tensor:
        return workspace[start : start + like.nbytes].view(like.dtype).view(like.shape)

    placed = {name: view(starts[name], t).copy_(t) for name, t in inputs.items()}
    out = view(starts[beside] + (into - out_like.numel()) * out_like.element_size(), out_like)
    return MoEGroupedGEMMFwdOp(**call.arguments()), placed, out, workload, workspace


@pytest.mark.sm90
@pytest.mark.smoke
def test_grouped_gemm_refuses_out_overlapping_a_tensor_it_reads():
    """The manifest lets ``out`` overlap no input: an ``out`` whose last element lies on the
    first bytes of any input is refused before anything is written, since tiles store while
    other tiles still load."""
    for name in _GROUPED_GEMM_READS:
        op, inputs, out, _, workspace = _grouped_gemm_in_workspace(name, 1)
        before = workspace.clone()
        with pytest.raises(ValueError, match=f"out must not overlap {name}"):
            op(**inputs, out=out)
        assert torch.equal(workspace, before)


@pytest.mark.parametrize("_architecture", _GROUPED_GEMM_ARCHITECTURES)
@pytest.mark.smoke
def test_grouped_gemm_accepts_out_ending_where_an_input_starts(_architecture):
    """Inputs and ``out`` sliced from one buffer, ``out`` ending on the byte before one input
    starts: each architecture's kernel writes ``out`` and returns it."""
    op, inputs, out, workload, _ = _grouped_gemm_in_workspace("a", 0)
    assert op(**inputs, out=out) is out
    args = tuple(inputs.values())
    compare_outputs(out, workload.ref_program(*args), workload.verification(*args))


@pytest.mark.smoke
@pytest.mark.skipif(not run_device_available(), reason="staged kernels require CUDA")
def test_post_permute_more_tokens_than_sms_at_gpt_oss_hidden_size() -> None:
    """With more tokens than SMs at gpt-oss's H = 2880, the unpermute kernel compiles with a
    launch width that divides the row."""
    tokens, top_k, hidden = 512, 4, 2880
    routes = tokens * top_k
    call = manifest_call(
        "MoEPostPermuteFwdOp",
        {"D": "bfloat16"},
        T=tokens,
        K=top_k,
        H=hidden,
        P=routes,
        layout=_TIGHT_MOE_GROUPED_GEMM,
    )
    workload = MoEPostPermuteWorkload(call)
    expert_output = torch.randn(routes, hidden, dtype=torch.bfloat16, device=run_device())
    inverse = torch.randperm(routes, device=run_device()).int()
    weights = torch.rand(tokens, top_k, dtype=torch.float32, device=run_device())
    inputs = (expert_output, weights, inverse)
    output = MoEPostPermuteFwdOp(_TIGHT)(*inputs)
    compare_outputs(output, workload.ref_program(*inputs), workload.verification(*inputs))


@pytest.mark.smoke
@pytest.mark.skipif(not run_device_available(), reason="staged kernels require CUDA")
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_post_permute_adds_the_residual_to_the_scaled_reduction(dtype: torch.dtype) -> None:
    """The routing scale multiplies the reduction, the residual is added once, and the result
    is written into ``out``."""
    tokens, top_k, hidden, scale = 37, 6, 4096, 1.5
    routes = tokens * top_k
    expert_output = torch.randn(routes, hidden, dtype=dtype, device=run_device())
    weights = torch.rand(tokens, top_k, device=run_device())
    inverse = torch.randperm(routes, device=run_device()).int()
    residual = torch.randn(tokens, hidden, dtype=dtype, device=run_device())
    op = MoEPostPermuteFwdOp(_TIGHT, RoutingEpilogueSpec(routed_scaling_factor=scale))
    out = torch.empty(tokens, hidden, dtype=dtype, device=run_device())
    assert op(expert_output, weights, inverse, out=out, residual=residual) is out
    routed = expert_output[inverse.long()].float().view(tokens, top_k, hidden)
    expected = (routed * weights[..., None]).sum(dim=1) * scale + residual.float()
    compare_outputs(out.float(), expected, post_permute_verification(scale))


@pytest.mark.smoke
@pytest.mark.skipif(not run_device_available(), reason="staged kernels require CUDA")
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_post_permute_adds_the_residual_before_the_cast(dtype: torch.dtype) -> None:
    """Routes of 1 and eps / 2 against a residual of -1 leave eps / 2: rounding the reduction
    first would round 1 + eps / 2 to 1 and leave 0."""
    tokens, top_k, hidden = 4, 2, 64
    half_eps = torch.finfo(dtype).eps / 2
    expert_output = torch.full((tokens * top_k, hidden), half_eps, dtype=dtype, device=run_device())
    expert_output[0::2] = 1.0
    inverse = torch.arange(tokens * top_k, dtype=torch.int32, device=run_device())
    weights = torch.ones(tokens, top_k, device=run_device())
    residual = torch.full((tokens, hidden), -1.0, dtype=dtype, device=run_device())
    out = MoEPostPermuteFwdOp(_TIGHT)(expert_output, weights, inverse, residual=residual)
    assert torch.equal(out, torch.full_like(out, half_eps))


@pytest.mark.sm90
@pytest.mark.cuda_graph(op="MoEPostPermuteFwdOp")
@pytest.mark.smoke
def test_moe_post_permute_graph_replay() -> None:
    """DeepSeek-V4-Flash's decode call, adding the shared expert's output, replayed with every
    route moved to another row."""
    top_k = 6
    call = manifest_call(
        "MoEPostPermuteFwdOp",
        {"D": "bfloat16"},
        T=1,
        K=top_k,
        P=top_k,
        H=4096,
        some=["residual"],
        layout=_TIGHT_MOE_GROUPED_GEMM,
    )
    workload = MoEPostPermuteWorkload(call)
    inputs = workload.gen_inputs()
    inputs[2].copy_(inputs[2].roll(1))
    check_replay(workload, MoEPostPermuteFwdOp(**call.arguments()), inputs)


@pytest.mark.parametrize(
    "arch", [pytest.param(89, marks=pytest.mark.sm89), pytest.param(90, marks=pytest.mark.sm90)]
)
@pytest.mark.parametrize(
    "dtype, shift, masked",
    [
        pytest.param(torch.bfloat16, "a", False, marks=pytest.mark.smoke),
        pytest.param(torch.float16, "a", False, marks=pytest.mark.smoke),
        *(
            pytest.param(torch.bfloat16, shift, masked, marks=pytest.mark.full)
            for shift in ("a", "b", "bias", "out")
            for masked in (False, True)
            if (shift, masked) != ("a", False)
        ),
    ],
)
def test_grouped_gemm_accepts_offset_storage(dtype, shift, masked, arch):
    """SM89 vector accesses and SM90 TMA descriptors accept contiguous offset views, and an
    idle expert's output rows are preserved."""
    layout = {"masked": {"max_m": 64}} if masked else _TIGHT_MOE_GROUPED_GEMM
    rows = {} if masked else {"P": 65}
    call = _gemm_call(
        dtype,
        layout,
        K=128,
        E=3,
        N=128,
        some=["bias"],
        activation="swigluoai" if masked else None,
        **rows,
    )
    workload = MoEGroupedGEMMWorkload(call)
    inputs = dict(zip(_GROUPED_GEMM_READS, workload.gen_inputs(), strict=True))
    if masked:
        inputs["layout_metadata"].copy_(torch.tensor([33, 0, 64], device=run_device()))
    if shift != "out":
        inputs[shift] = misaligned(inputs[shift])
        assert inputs[shift].is_contiguous() and inputs[shift].data_ptr() % 16
    before = {name: value.clone() for name, value in inputs.items()}
    expected = workload.ref_program(*inputs.values())
    if shift == "out":
        storage = torch.full((expected.numel() + 2,), 123, dtype=dtype, device=expected.device)
        out = storage[1:-1].view_as(expected)
        assert out.is_contiguous() and out.data_ptr() % 16
    else:
        out = torch.full_like(expected, 123)
    op = MoEGroupedGEMMFwdOp(**call.arguments())
    assert op(**inputs, out=out) is out
    compare_outputs(out, expected, workload.verification(*inputs.values()))
    if masked:
        # SM90 tiles store the rows past an expert's count; only an idle expert is skipped.
        assert torch.all(out[1] == 123)
    if shift == "out":
        assert storage[0].item() == 123 and storage[-1].item() == 123
    for name, value in inputs.items():
        assert torch.equal(value, before[name])


def _post_permute_in_workspace(name, overlap):
    tokens, hidden, top_k = 4, 64, 2
    call = manifest_call(
        "MoEPostPermuteFwdOp",
        {"D": "bfloat16"},
        T=tokens,
        K=top_k,
        H=hidden,
        P=tokens * top_k,
        layout=_TIGHT_MOE_GROUPED_GEMM,
    )
    workload = MoEPostPermuteWorkload(call)
    inputs = {
        "expert_output": torch.randn(
            tokens * top_k, hidden, dtype=torch.bfloat16, device=run_device()
        ),
        "inverse_indices": torch.arange(tokens * top_k, dtype=torch.int32, device=run_device()),
        "topk_weights": torch.ones(tokens, top_k, device=run_device()),
    }
    if name == "residual":
        inputs[name] = torch.randn(tokens, hidden, dtype=torch.bfloat16, device=run_device())
    source = inputs[name]
    out_like = torch.empty(tokens, hidden, dtype=inputs["expert_output"].dtype)
    workspace = torch.zeros(out_like.nbytes + source.nbytes, dtype=torch.uint8, device=run_device())
    start = out_like.nbytes - (source.element_size() if overlap else 0)
    inputs[name] = torch.from_dlpack(
        workspace[start : start + source.nbytes].view(source.dtype).view(source.shape).copy_(source)
    )
    out = torch.from_dlpack(workspace[: out_like.nbytes].view(out_like.dtype).view(out_like.shape))
    return MoEPostPermuteFwdOp(_TIGHT), inputs, out, workload, workspace


@pytest.mark.smoke
@pytest.mark.usefixtures("dlpack_device")
def test_post_permute_refuses_overlapping_dlpack_output():
    """The manifest lets ``out`` overlap no input: an output sharing an element with any input
    is refused without writing."""
    for name in ("expert_output", "topk_weights", "inverse_indices", "residual"):
        op, inputs, out, _, workspace = _post_permute_in_workspace(name, True)
        before = workspace.clone()
        with pytest.raises(ValueError, match=f"out must not overlap {name}"):
            op(**inputs, out=out)
        assert torch.equal(workspace, before)


@pytest.mark.smoke
@pytest.mark.usefixtures("dlpack_device")
def test_post_permute_accepts_adjacent_dlpack_output():
    """An output ending where an input starts is written without modifying that input."""
    op, inputs, out, workload, workspace = _post_permute_in_workspace("topk_weights", False)
    before = workspace.clone()
    assert op(**inputs, out=out) is out
    args = (inputs["expert_output"], inputs["topk_weights"], inputs["inverse_indices"])
    compare_outputs(out, workload.ref_program(*args), workload.verification(*args))
    assert torch.equal(workspace[out.nbytes :], before[out.nbytes :])


def _deepseek_v4_moe(x, ids, weights, w_gate_up, w_down, shared_gate_up, shared_down, limit):
    """DeepSeek-V4-Flash inference/model.py ``MoE.forward`` over ``Expert.forward``, its
    linears in the dtype of *x*: bfloat16 runs the official code, float32 the reference."""

    def expert(x, w_gate_up, w_down, weight=None):
        gate, up = torch.nn.functional.linear(x, w_gate_up).float().chunk(2, dim=-1)
        h = torch.nn.functional.silu(gate.clamp(max=limit)) * up.clamp(-limit, limit)
        if weight is not None:
            h = weight * h
        return torch.nn.functional.linear(h.to(x.dtype), w_down)

    y = torch.zeros(x.shape, dtype=torch.float32, device=x.device)
    for e in range(w_gate_up.shape[0]):
        token, k = torch.where(ids == e)
        y[token] += expert(x[token], w_gate_up[e], w_down[e], weights[token, k, None])
    y += expert(x, shared_gate_up, shared_down)
    return y.to(x.dtype)


@pytest.mark.sm90
@pytest.mark.smoke
def test_deepseek_v4_moe_block_matches_the_float32_reference() -> None:
    """DeepSeek-V4-Flash's MoE block from TileOPs ops, its weights spread so the clamp engages:
    the routing weight scales each clamped SwiGLU row before the down projection, and the
    shared expert joins the float32 sum before the one cast. Its error against the float32
    reference stays within twice the official bfloat16 code's."""
    tokens, hidden, inter, experts, top_k, limit = 64, 512, 256, 16, 6, 10.0
    device, dtype = run_device(), torch.bfloat16
    spread = 7 * hidden**-0.5
    x = torch.randn(tokens, hidden, device=device).to(dtype)
    w_gate_up = (torch.randn(experts, 2 * inter, hidden, device=device) * spread).to(dtype)
    w_down = (torch.randn(experts, hidden, inter, device=device) * inter**-0.5).to(dtype)
    shared_gate_up = (torch.randn(2 * inter, hidden, device=device) * spread).to(dtype)
    shared_down = (torch.randn(hidden, inter, device=device) * inter**-0.5).to(dtype)
    ids = torch.rand(tokens, experts, device=device).argsort(dim=-1)[:, :top_k].int()
    weights = torch.rand(tokens, top_k, device=device)
    weights = weights / weights.sum(dim=-1, keepdim=True) * 1.5

    rows, ends, inverse = MoEPrePermuteFwdOp(_TIGHT, num_local_experts=experts)(x, ids)
    row_weights = torch.empty(rows.shape[0], device=device)
    row_weights[inverse.long()] = weights.flatten()
    activation = SiLUAndMulFwdOp(swiglu_limit=limit)
    gate_up = MoEGroupedGEMMFwdOp(_TIGHT)(rows, w_gate_up, ends)
    routed = MoEGroupedGEMMFwdOp(_TIGHT)(activation(gate_up, scale=row_weights), w_down, ends)
    shared = GEMMFwdOp()(activation(GEMMFwdOp()(x, shared_gate_up)), shared_down)
    got = MoEPostPermuteFwdOp(_TIGHT)(routed, torch.ones_like(weights), inverse, residual=shared)

    tensors = (x, ids, weights, w_gate_up, w_down, shared_gate_up, shared_down)
    official = _deepseek_v4_moe(*tensors, limit)
    reference = _deepseek_v4_moe(
        *(t.float() if t.is_floating_point() else t for t in tensors), limit
    )
    official, exact = official.double(), reference.double()
    bound = 2 * ((official - exact).pow(2).sum() / (official.pow(2) + exact.pow(2)).sum()).item()
    assert_normalized_error(got.float(), reference, bound)

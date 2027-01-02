"""Tests for the staged MoE public boundary and its grouped GEMM and expert MLP ops."""

import dataclasses

import pytest
import torch

from tests.cuda_graph_contract import check_replay
from tests.ops.moe_staged_helpers import (
    TIGHT_MOE_GROUPED_GEMM,
    aligned_layout,
    check_every_defined_row_written,
    gemm_call,
)
from tests.run_device import requires_run_device
from tests.workload_test_base import add_kernel, check, misaligned
from tileops._kernels.kernel_base import Kernel
from tileops._ops import moe as public_moe
from tileops._ops.elementwise import SiLUAndMulFwdOp
from tileops._ops.moe import (
    ContiguousLayoutSpec,
    FusedMoEExpertsFwdOp,
    MaskedLayoutSpec,
    MoEGroupedGEMMFwdOp,
    MoEPostPermuteFwdOp,
    MoEPrePermuteWithScalesFwdOp,
    RoutingEpilogueSpec,
)
from tileops.backend import BUILTIN
from tileops.contracts.moe import (
    MGroupedGEMMCall,
    MGroupedGEMMFwdInterface,
    PostPermuteCall,
    PrePermuteCall,
)
from tileops.gemm import GEMMFwdOp
from tileops.validation.workloads.device import run_device
from tileops.validation.workloads.moe import (
    MoEExpertsWorkload,
    MoEGroupedGEMMWorkload,
    MoEPostPermuteWorkload,
    MoEPrePermuteWithScalesWorkload,
    post_permute_verification,
)
from tileops.validation.workloads.numerics import assert_normalized_error, compare_outputs
from tileops.validation.workloads.workload_base import manifest_call

_TIGHT = ContiguousLayoutSpec.tight_physical_psum()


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
    op = MoEPrePermuteWithScalesFwdOp(
        ContiguousLayoutSpec.aligned_per_row(alignment), num_local_experts=16
    )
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

    preferred_over = frozenset(MoEGroupedGEMMFwdOp.kernel_types)

    def __init__(self, call: MGroupedGEMMCall) -> None:
        super().__init__()
        self.call = call

    def forward(self, a, b, layout_metadata, out=None, *, bias=None):
        zeros = a.new_zeros((*a.shape[:-1], b.shape[1]), dtype=self.call.cd_dtype)
        return zeros if out is None else out.copy_(zeros)


@pytest.fixture
def added_candidate(monkeypatch):
    """``_ExecutableGroupedCandidate`` added for every grouped GEMM this test builds."""
    add_kernel(monkeypatch, MoEGroupedGEMMFwdOp, _CANDIDATE_KEY, _ExecutableGroupedCandidate)


@pytest.mark.in_tree_kernels
@pytest.mark.smoke
@requires_run_device
def test_injected_candidate_uses_common_selection_and_call_spec_cache(added_candidate) -> None:
    device = torch.device(run_device())
    ends = torch.tensor([1], dtype=torch.int32, device=device)
    # A shape the in-tree kernel serves too: the added candidate is preferred over it.
    a = torch.ones(1, 8, dtype=torch.bfloat16, device=device)
    b = torch.ones(1, 8, 8, dtype=torch.bfloat16, device=device)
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
def test_experts_install_a_registered_implementation_in_both_gemms(
    added_candidate,
) -> None:
    experts = FusedMoEExpertsFwdOp()
    gate_up, down = experts._gate_up(), experts._down()
    assert gate_up._layers[0].kernel_types[_CANDIDATE_KEY] is _ExecutableGroupedCandidate
    assert down._layers[0].kernel_types[_CANDIDATE_KEY] is _ExecutableGroupedCandidate
    gelu = FusedMoEExpertsFwdOp(activation="gelu_and_mul")
    assert gelu._gate_up().activation == "gelu_and_mul"


@pytest.mark.smoke
@requires_run_device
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

    pre = MoEPrePermuteWithScalesFwdOp(layout, num_local_experts=experts)
    expert_input, metadata, inverse = pre(x, local_ids)[:3]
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


@requires_run_device
@pytest.mark.parametrize(
    "tokens,top_k,experts,hidden",
    [
        # Whole scan blocks, one gather block a token.
        pytest.param(512, 8, 128, 128, marks=pytest.mark.smoke),
        # Fewer tokens than SMs: each token's eight routes split over five blocks.
        pytest.param(32, 8, 128, 7168, marks=pytest.mark.full),
        # A partial last scan block, and a row narrower than one eight-element copy.
        pytest.param(513, 8, 64, 7, marks=pytest.mark.full),
        # No scan: the gather ranks the routes, three a token over three blocks.
        pytest.param(5, 3, 4, 24, marks=pytest.mark.full),
        # No scan, at the most routes the gather ranks, eight of them an expert.
        pytest.param(8, 8, 8, 4096, marks=pytest.mark.full),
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
    pre = MoEPrePermuteWithScalesFwdOp(layout, num_local_experts=experts)

    expert_input, physical_ends, inverse = pre(x, local_ids)[:3]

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


@requires_run_device
@pytest.mark.parametrize(
    "tokens,some",
    [
        pytest.param(
            5, ["hidden_scales", "topk_weights"], marks=pytest.mark.smoke, id="ranked-in-gather"
        ),
        pytest.param(
            700, ["hidden_scales", "topk_weights"], marks=pytest.mark.full, id="three-scan-programs"
        ),
        pytest.param(5, ["hidden_scales"], marks=pytest.mark.full, id="ranked-scales-alone"),
        pytest.param(5, ["topk_weights"], marks=pytest.mark.full, id="ranked-weights-alone"),
        pytest.param(700, ["hidden_scales"], marks=pytest.mark.full, id="scanned-scales-alone"),
        pytest.param(700, ["topk_weights"], marks=pytest.mark.full, id="scanned-weights-alone"),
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
        layout=TIGHT_MOE_GROUPED_GEMM,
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
        layout=TIGHT_MOE_GROUPED_GEMM,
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
@requires_run_device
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
        layout=TIGHT_MOE_GROUPED_GEMM,
    )
    workload = MoEPrePermuteWithScalesWorkload(call)
    inputs = workload.gen_inputs()
    inputs[1].copy_(torch.tensor(regrouped))
    check_replay(workload, MoEPrePermuteWithScalesFwdOp(**call.arguments()), inputs)


@pytest.mark.sm90
@pytest.mark.cuda_graph(op="MoEPrePermuteWithScalesFwdOp")
@pytest.mark.smoke
def test_moe_pre_permute_graph_replay() -> None:
    """DeepSeek-V4-Flash's decode call without scales or weights, replayed on a token whose
    routes regroup, several to one expert."""
    regrouped = [[200, 7, 200, 31, 7, 200]]
    call = manifest_call(
        "MoEPrePermuteWithScalesFwdOp",
        {"D": "bfloat16"},
        T=len(regrouped),
        H=4096,
        K=len(regrouped[0]),
        num_local_experts=256,
        layout=TIGHT_MOE_GROUPED_GEMM,
    )
    workload = MoEPrePermuteWithScalesWorkload(call)
    inputs = workload.gen_inputs()
    inputs[1].copy_(torch.tensor(regrouped))
    check_replay(workload, MoEPrePermuteWithScalesFwdOp(**call.arguments()), inputs)


@pytest.mark.smoke
@requires_run_device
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

    pre = MoEPrePermuteWithScalesFwdOp(layout, num_local_experts=experts)
    expert_input, row_expert_ids, inverse = pre(x, local_ids)[:3]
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


def _run(workload) -> torch.Tensor:
    """The op's output on the call's inputs, checked against the reference."""
    inputs = workload.gen_inputs()
    cls = (
        MoEGroupedGEMMFwdOp
        if isinstance(workload, MoEGroupedGEMMWorkload)
        else FusedMoEExpertsFwdOp
    )
    op = cls(**workload.call.arguments())
    args, keywords = workload.call.signature.forward_arguments(inputs)
    out = op(*args, **keywords)
    compare_outputs(out, workload.ref_program(*inputs), workload.verification(*inputs))
    return out


@pytest.mark.parametrize(
    "layout,rows,dtype",
    [
        pytest.param(
            aligned_layout("per_row"),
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
        MoEGroupedGEMMWorkload(gemm_call(dtype, layout, K=512, E=num_experts, N=256, **rows))
    )
    assert out.dtype is dtype and out.shape[-1] == 256


@pytest.mark.parametrize(
    ("layout", "sizes", "activation", "some"),
    [
        pytest.param(
            TIGHT_MOE_GROUPED_GEMM,
            [100, 0, 300, 128, 7, 64],
            None,
            (),
            marks=pytest.mark.smoke,
            id="tight-psum",
        ),
        # 142 rows an expert on average: on H200 the unfused ping-pong 64-row tiles.
        pytest.param(
            TIGHT_MOE_GROUPED_GEMM,
            [200, 0, 300, 129, 70, 150],
            None,
            ("bias",),
            marks=pytest.mark.full,
            id="tight-psum-pingpong-bias",
        ),
        pytest.param(
            aligned_layout("physical_psum"),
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
            aligned_layout("per_row"),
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
            aligned_layout("physical_psum"),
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
    check_every_defined_row_written(layout, sizes, activation, some, n=256)


@pytest.mark.smoke
def test_grouped_gemm_adds_the_bias_on_skewed_experts_past_the_pingpong_band():
    """Skewed experts past the ping-pong band with a bias: on H200 the 64x192 ping-pong tile,
    its last column tile 80 columns, every group's ragged last row tile included."""
    sizes = [360, 34, 103, 889, 352, 155, 1993, 31, 363, 749, 160, 899, 142, 558, 0, 55]
    check_every_defined_row_written(TIGHT_MOE_GROUPED_GEMM, sizes, None, ("bias",), n=1040, k=768)


@pytest.mark.smoke
def test_grouped_gemm_writes_every_defined_row_of_short_experts_on_pingpong_tiles():
    """16 experts of a few rows, one past a 64-row tile, at the width where H200's selector
    takes 64x256 ping-pong tiles: a CTA's two warp-groups run partly filled tiles of
    different experts."""
    sizes = [100, 0, 30, 64, 7, 0, 20, 5, 1, 2, 3, 4, 8, 6, 3, 3]
    check_every_defined_row_written(TIGHT_MOE_GROUPED_GEMM, sizes, None, (), n=4096)


@pytest.mark.smoke
def test_grouped_gemm_writes_every_defined_row_of_short_experts_on_boxed_pingpong_tiles():
    """16 experts of a few rows, one past a 64-row tile, gated at the width and depth where
    H200's selector takes the short-group tile with A in 16-row boxes, ping-pong: a CTA's two
    warp-groups run partly filled tiles of different experts."""
    sizes = [100, 0, 30, 64, 7, 0, 20, 5, 1, 2, 3, 4, 8, 6, 3, 3]
    check_every_defined_row_written(
        TIGHT_MOE_GROUPED_GEMM, sizes, "silu_and_mul", (), n=1024, k=2048
    )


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
    call = gemm_call(dtype, tight_per_row, K=1024, E=len(sizes), N=2048, P=sum(sizes))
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
    call = gemm_call(
        torch.bfloat16,
        TIGHT_MOE_GROUPED_GEMM,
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
    call = gemm_call(
        torch.bfloat16,
        TIGHT_MOE_GROUPED_GEMM,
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
    call = gemm_call(
        torch.bfloat16, TIGHT_MOE_GROUPED_GEMM, P=rows, K=k, E=1, N=8, activation="swigluoai"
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
            gemm_call(torch.bfloat16, TIGHT_MOE_GROUPED_GEMM, P=200, K=96, E=num_experts, N=192)
        )
    )


@pytest.mark.smoke
def test_grouped_gemm_fp32_output_and_preallocated_out():
    num_experts = 6
    call = gemm_call(
        torch.bfloat16,
        TIGHT_MOE_GROUPED_GEMM,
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


@pytest.mark.smoke
def test_out_is_keyword_only_and_is_the_output():
    """``out`` is written and returned when passed by keyword, and refused by position."""
    call = gemm_call(torch.bfloat16, TIGHT_MOE_GROUPED_GEMM, P=64, K=64, E=2, N=64)
    workload, op = MoEGroupedGEMMWorkload(call), MoEGroupedGEMMFwdOp(**call.arguments())
    inputs = workload.gen_inputs()
    required = [t for t in inputs if t is not None]
    out = torch.full_like(op(*required), float("nan"))
    with pytest.raises(TypeError):
        op(*required, out)
    assert op(*required, out=out) is out
    compare_outputs(out, workload.ref_program(*inputs), workload.verification(*inputs))


@pytest.mark.smoke
def test_grouped_gemm_refuses_a_strided_out():
    """The output buffer is declared contiguous; a strided one is refused before the kernel."""
    workload = MoEGroupedGEMMWorkload(
        gemm_call(torch.bfloat16, TIGHT_MOE_GROUPED_GEMM, P=64, K=64, E=2, N=64)
    )
    op = MoEGroupedGEMMFwdOp(ContiguousLayoutSpec.tight_physical_psum())
    out = torch.empty(64, 128, dtype=torch.bfloat16, device=run_device())[:, ::2]
    with pytest.raises(ValueError, match="out must be contiguous"):
        op(*workload.gen_inputs()[:3], out=out)


@pytest.mark.sm90
@pytest.mark.smoke
def test_experts_add_both_biases_in_float16():
    """In float16, ``b_gate_up`` goes to the first GEMM before swigluoai and ``b_down`` to the
    second."""
    dtype = torch.float16
    call = manifest_call(
        "FusedMoEExpertsFwdOp",
        {"D": "float16"},
        activation="swigluoai",
        some=["b_gate_up", "b_down"],
        T=300,
        K=2,
        H=256,
        E=6,
        F=192,
    )
    out = _run(MoEExpertsWorkload(call))
    assert out.dtype is dtype and out.shape == (300, 256)


@pytest.mark.sm89
@pytest.mark.smoke
def test_experts_in_tuned_mode_serve_repeated_calls():
    """In tuned mode the experts, on swigluoai with both biases, match the reference on the
    call that tunes their two GEMMs and on the next one, which reuses them."""
    call = manifest_call(
        "FusedMoEExpertsFwdOp",
        {"D": "bfloat16"},
        activation="swigluoai",
        some=["b_gate_up", "b_down"],
        T=300,
        K=2,
        H=256,
        E=6,
        F=192,
    )
    workload = MoEExpertsWorkload(call)
    inputs = workload.gen_inputs()
    op = FusedMoEExpertsFwdOp(**call.arguments())
    op.request_tune()
    expected = workload.ref_program(*inputs)
    args, keywords = call.signature.forward_arguments(inputs)
    for _ in range(2):
        compare_outputs(op(*args, **keywords), expected, workload.verification(*inputs))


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
    call = gemm_call(
        torch.bfloat16, TIGHT_MOE_GROUPED_GEMM, P=rows, K=64, E=2, N=cols, some=["bias"]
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
@requires_run_device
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
        layout=TIGHT_MOE_GROUPED_GEMM,
    )
    workload = MoEPostPermuteWorkload(call)
    expert_output = torch.randn(routes, hidden, dtype=torch.bfloat16, device=run_device())
    inverse = torch.randperm(routes, device=run_device()).int()
    weights = torch.rand(tokens, top_k, dtype=torch.float32, device=run_device())
    check(workload, MoEPostPermuteFwdOp(_TIGHT), expert_output, weights, inverse)


@pytest.mark.smoke
@requires_run_device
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
@requires_run_device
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


@pytest.mark.smoke
@requires_run_device
@pytest.mark.parametrize(
    "dtype, out_dtype, some",
    [("float16", "bfloat16", []), ("bfloat16", "float16", ["residual"])],
    ids=["float16-bfloat16", "bfloat16-float16-residual"],
)
def test_post_permute_writes_an_out_dtype_other_than_the_expert_outputs(
    dtype: str, out_dtype: str, some: list[str]
) -> None:
    """The float32 reduction is cast once to ``out_dtype``, whichever dtype the rows are in,
    with and without a residual."""
    call = manifest_call(
        "MoEPostPermuteFwdOp",
        {"D": dtype},
        T=32,
        K=2,
        H=128,
        P=64,
        out_dtype=out_dtype,
        some=some,
        layout=TIGHT_MOE_GROUPED_GEMM,
    )
    workload = MoEPostPermuteWorkload(call)
    check(workload, MoEPostPermuteFwdOp(**call.arguments()), *workload.gen_inputs())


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
        layout=TIGHT_MOE_GROUPED_GEMM,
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
    layout = {"masked": {"max_m": 64}} if masked else TIGHT_MOE_GROUPED_GEMM
    rows = {} if masked else {"P": 65}
    call = gemm_call(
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
        layout=TIGHT_MOE_GROUPED_GEMM,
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

    pre_permute = MoEPrePermuteWithScalesFwdOp(_TIGHT, num_local_experts=experts)
    rows, ends, inverse = pre_permute(x, ids)[:3]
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

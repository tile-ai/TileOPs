"""Role branches of warp-specialized kernels on a warp-uniform warpgroup index."""

import re

import tilelang.language as T

from tileops._kernels.build_target import chain_cuda_postproc

__all__ = ["mark_role_branches"]

# mark_role_branches issues this call as a bare statement; _uniform_role_branches finds the
# kernel by that statement and turns it into the role index, so the two must agree.
ROLE_INDEX_CALL = "tileops::canonical_warp_group_idx"


# FIXME(staged-rollout): the generated CUDA is rewritten by text matching.
#
# Broken invariant: a kernel's CUDA is what TileLang generates from its program.
# Why: TileLang cannot express a role test on a warp-uniform warpgroup index.
# Cleanup: drop the rewrite and mark_role_branches once TileLang can branch on that index.
def _uniform_role_branches(code: str) -> str:
    """Make a warp-specialized kernel's role branches test the warpgroup index from lane 0.

    ptxas cannot prove a threadIdx.x test uniform across a warp, so the WGMMA descriptors
    inside it stay in ordinary registers; TileLang reads each role's thread range from that
    form, so the generated CUDA is rewritten instead. Code without the marker is returned
    unchanged.

    Raises:
        RuntimeError: A marked kernel whose marker statement, or role branches past it, the
            rewrite does not recognize.
    """
    if ROLE_INDEX_CALL not in code:
        return code
    marker = re.compile(rf"^([ \t]*){re.escape(ROLE_INDEX_CALL)}\(\);$", re.MULTILINE)
    role_tests = (
        ("if (256 <= ((int)threadIdx.x)) {", 2),
        ("if (((int)threadIdx.x) < 128) {", 0),
        ("if ((128 <= ((int)threadIdx.x)) && (((int)threadIdx.x) < 256)) {", 1),
    )
    marks = list(marker.finditer(code))
    # Only the code past the marker holds the role branches; a thread guard before it, such
    # as a scan over 128 slots, can print as a role test.
    branches = code[marks[0].end() :] if len(marks) == 1 else ""
    if any(branches.count(test) != 1 for test, _ in role_tests):
        raise RuntimeError(
            f"a kernel marked by {ROLE_INDEX_CALL} lacks one bare marker statement or, past "
            "it, one of each 128-thread role test"
        )
    for test, role in role_tests:
        branches = branches.replace(test, f"if (warpgroup_role == {role}) {{")
    head = code[: marks[0].start()]
    return f"{head}{marks[0][1]}const int warpgroup_role = {ROLE_INDEX_CALL}();{branches}"


chain_cuda_postproc(_uniform_role_branches)


@T.macro
def mark_role_branches():
    """Mark a warp-specialized kernel for _uniform_role_branches, which defines the role index
    here; issue it once, as a bare statement, before the role branches."""
    T.evaluate(T.call_extern("int32", ROLE_INDEX_CALL))

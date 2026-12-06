"""Role branches of warp-specialized kernels on a warp-uniform warpgroup index."""

import re

import tilelang.language as T

from tileops._kernels.build_target import chain_cuda_postproc
from tileops._kernels.constants import WARPGROUP_THREADS
from tileops._utils import WARP_LANES

__all__ = ["mark_role_branches"]

# Exact CUDA spelling of ``mark_role_branches``; replaced by the role-index declaration.
_ROLE_INDEX = (
    f"__shfl_sync((uint)4294967295, (((int)threadIdx.x) / {WARPGROUP_THREADS}), 0, {WARP_LANES})"
)
# A bare statement shuffling a threadIdx.x value, the marker in any spelling; one the exact
# spelling misses is a marker the rewrite would skip.
_MARKER_SHAPE = re.compile(r"^[ \t]*__shfl_sync\([^;\n]*threadIdx\.x[^;\n]*\);$", re.MULTILINE)


# FIXME(staged-rollout): the generated CUDA is rewritten by text matching.
#
# Broken invariant: a kernel's CUDA is what TileLang generates from its program.
# Why: TileLang cannot express a role test on a warp-uniform warpgroup index.
# Cleanup: drop the rewrite and mark_role_branches once TileLang can branch on that index.
def _uniform_role_branches(code: str) -> str:
    """Make a warp-specialized kernel's role branches test the warpgroup index from lane 0.

    ptxas cannot prove a threadIdx.x test uniform across a warp, so the WGMMA descriptors
    inside it stay in ordinary registers; TileLang reads each role's thread range from that
    form, so the generated CUDA is rewritten instead. Code with no bare threadIdx.x shuffle
    statement is returned unchanged.

    Raises:
        RuntimeError: A marked kernel whose marker statement, or role branches past it, the
            rewrite does not recognize.
    """
    shapes = _MARKER_SHAPE.findall(code)
    if not shapes:
        return code
    marker = re.compile(rf"^([ \t]*){re.escape(_ROLE_INDEX)};$", re.MULTILINE)
    marks = list(marker.finditer(code))
    if len(marks) != len(shapes):
        raise RuntimeError(
            f"a bare threadIdx.x shuffle statement is not spelled {_ROLE_INDEX}; the role "
            "branches past it would not be rewritten"
        )
    one, two = WARPGROUP_THREADS, 2 * WARPGROUP_THREADS
    role_tests = (
        (f"if ({two} <= ((int)threadIdx.x)) {{", 2),
        (f"if (((int)threadIdx.x) < {one}) {{", 0),
        (f"if (({one} <= ((int)threadIdx.x)) && (((int)threadIdx.x) < {two})) {{", 1),
    )
    # Only the code past the marker holds the role branches; a thread guard before it, such
    # as a scan over 128 slots, can print as a role test.
    branches = code[marks[0].end() :] if len(marks) == 1 else ""
    if any(branches.count(test) != 1 for test, _ in role_tests):
        raise RuntimeError(
            f"a kernel marked by {_ROLE_INDEX} lacks one bare marker statement or, past "
            f"it, one of each {WARPGROUP_THREADS}-thread role test"
        )
    for test, role in role_tests:
        branches = branches.replace(test, f"if (warpgroup_role == {role}) {{")
    head = code[: marks[0].start()]
    return f"{head}{marks[0][1]}const int warpgroup_role = {_ROLE_INDEX};{branches}"


chain_cuda_postproc(_uniform_role_branches)


@T.macro
def mark_role_branches():
    """Mark a warp-specialized kernel for _uniform_role_branches, which defines the role index
    here; issue it once, as a bare statement, before the role branches."""
    # truncdiv, not //: the signed division the role branches' schedule is built from.
    T.evaluate(T.shfl_sync(T.truncdiv(T.get_thread_binding(), WARPGROUP_THREADS), 0))

"""The role-branch rewrite of warp-specialized kernels finds its marker or refuses the kernel."""

import pytest

from tileops_nvidia_h200.attention.warpgroup_roles import _ROLE_INDEX, _uniform_role_branches
from tileops_nvidia_h200.constants import WARPGROUP_THREADS

pytestmark = pytest.mark.smoke

_ONE, _TWO = WARPGROUP_THREADS, 2 * WARPGROUP_THREADS
_BRANCHES = (
    f"  if (((int)threadIdx.x) < {_ONE}) {{\n  }}\n"
    f"  if (({_ONE} <= ((int)threadIdx.x)) && (((int)threadIdx.x) < {_TWO})) {{\n  }}\n"
    f"  if ({_TWO} <= ((int)threadIdx.x)) {{\n  }}\n"
)


def _kernel(marker: str) -> str:
    return f"void k() {{\n  {marker};\n{_BRANCHES}}}\n"


def test_marked_kernel_branches_on_the_role_index():
    code = _uniform_role_branches(_kernel(_ROLE_INDEX))
    assert f"const int warpgroup_role = {_ROLE_INDEX};" in code
    for role in range(3):
        assert f"if (warpgroup_role == {role}) {{" in code
    assert f"threadIdx.x) < {_ONE}) {{" not in code


def test_unmarked_kernel_is_unchanged():
    code = f"void k() {{\n{_BRANCHES}}}\n"
    assert _uniform_role_branches(code) == code


def test_misspelled_marker_raises():
    marker = _ROLE_INDEX.replace(f"/ {WARPGROUP_THREADS}", ">> 7")
    with pytest.raises(RuntimeError, match="not spelled"):
        _uniform_role_branches(_kernel(marker))

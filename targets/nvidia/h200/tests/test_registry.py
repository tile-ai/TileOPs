"""The kernels the H200 package registers, the modes they load in and the builds they cache."""

import importlib
import subprocess
import sys

import pytest

import tileops_nvidia_h200
from tests.build_target_facts import unkeyed_caches
from tileops.manifest import load_manifest

pytestmark = [
    pytest.mark.smoke,
    pytest.mark.structural,
    pytest.mark.usefixtures("isolated_registry"),
]


@pytest.mark.parametrize(
    "mode", ["torch.device('meta')", "FakeTensorMode()", "torch.inference_mode()"]
)
def test_every_family_loads_in_the_mode_a_model_is_built_in(mode) -> None:
    """An op's constructor imports its kernels, so their modules compute nothing that a default
    device or a mode changes."""
    code = (
        "import importlib, torch\n"
        "from torch._subclasses.fake_tensor import FakeTensorMode\n"
        "from tileops.manifest import load_manifest\n"
        "families = sorted({entry['family'] for entry in load_manifest().values()})\n"
        f"with {mode}:\n"
        "    for family in families:\n"
        "        importlib.import_module(f'tileops_nvidia_h200.{family}.registry')"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


def test_the_default_package_lists_kernels_for_every_op_with_an_interface() -> None:
    """And for no other name, which would never be asked for."""
    manifest = load_manifest()
    for family in sorted({entry["family"] for entry in manifest.values()}):
        kernels = importlib.import_module(f"tileops_nvidia_h200.{family}.registry").KERNELS
        module = importlib.import_module(f"tileops.{family}")
        ours = {op: getattr(module, op) for op, e in manifest.items() if e["family"] == family}
        assert set(kernels) == {op for op, op_cls in ours.items() if op_cls.interfaces}, family
        for op, kernel_types in kernels.items():
            assert kernel_types and ours[op].kernel_types == kernel_types, op


def test_no_kernel_cache_leaves_the_target_out() -> None:
    """No module or class kernels are built from holds a cache of builds without the target."""
    assert unkeyed_caches(tileops_nvidia_h200) == []

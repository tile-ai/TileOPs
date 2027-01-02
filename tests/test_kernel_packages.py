"""Kernel packages: how one registers, when its kernels load, and which package serves a call."""

import contextlib
import importlib
import os
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import pytest
import torch

import tileops.backend._registry as registry
from tests.workload_test_base import add_kernel
from tileops._kernels.kernel_base import Kernel
from tileops._ops.moe import FusedMoEExpertsFwdOp
from tileops._ops.norm.rms_norm import RMSNormFwdOp
from tileops._ops.op_base import Op
from tileops._utils.device import device_context
from tileops.backend import (
    BUILTIN,
    BackendError,
    OpNotAvailableError,
    UnknownTargetError,
    register_detector,
    register_kernel_builder,
    register_kernels,
    set_default_target,
)
from tileops.contracts.moe import MGroupedGEMMCall, MGroupedGEMMFwdInterface
from tileops.contracts.norm import RMSNormCall, RMSNormFwdInterface
from tileops.manifest import load_manifest

pytestmark = [
    pytest.mark.smoke,
    pytest.mark.structural,
    pytest.mark.usefixtures("isolated_registry"),
]

ROWS, N, DTYPE = 4, 64, torch.float16

# A kernel written in PyTorch: nothing of it goes through TileLang.
_DISTRIBUTION = """
import torch
from tileops.backend import register_kernels

def load():
    from tileops.authoring import Kernel
    from tileops.contracts.norm import RMSNormFwdInterface

    class Fill(Kernel, RMSNormFwdInterface):
        devices = frozenset({"cpu"})

        @classmethod
        def entry_for(cls, call):
            return cls, cls

        def forward(self, x, weight):
            return torch.full_like(x, 2)

    return {"fill": Fill}

register_kernels(op="RMSNormFwdOp", package="acme", load=load)
"""
_CALLER = """
import torch
from tileops.norm import RMSNormFwdOp
x, weight = torch.ones(4, 64).half(), torch.ones(64).half()
assert (RMSNormFwdOp((64,), target="acme")(x, weight) == 2).all()
"""


def _kernel(value: float, **members) -> type[Kernel]:
    """A CPU kernel of RMSNorm that fills the output with *value*."""

    class Fill(Kernel, RMSNormFwdInterface):
        devices = frozenset({"cpu"})

        @classmethod
        def entry_for(cls, call):
            return cls, cls

        def forward(self, x, weight):
            return torch.full_like(x, value)

    for name, member in members.items():
        setattr(Fill, name, member)
    return Fill


def _serves(limit: int) -> classmethod:
    return classmethod(lambda cls, call: None if call.n <= limit else f"serves n <= {limit}")


def _package(kernels: dict, package: str = "acme") -> list:
    """Register *kernels* as *package*'s for RMSNorm; returns a list that grows per load."""
    loads = []

    def load():
        loads.append(1)
        return kernels

    register_kernels(op="RMSNormFwdOp", package=package, load=load)
    return loads


def _result(op, n: int = N) -> float:
    (value,) = op(torch.ones(ROWS, n, dtype=DTYPE), torch.ones(n, dtype=DTYPE)).unique().tolist()
    return value


@pytest.fixture
def default_kernel(monkeypatch):
    """A default kernel that runs on the CPU, fills with 1 and is the general one."""
    add_kernel(monkeypatch, RMSNormFwdOp, "fill", _kernel(1, general=True))


@pytest.mark.usefixtures("default_kernel")
def test_an_installed_package_serves_only_the_ops_that_name_it() -> None:
    loads = _package({"fill": _kernel(2)})
    op = RMSNormFwdOp((N,))
    assert (_result(op), op.serving_target, loads) == (1, BUILTIN, [])
    named = RMSNormFwdOp((N,), target="acme")
    assert (_result(named), named.serving_target, loads) == (2, "acme", [1])
    assert _result(RMSNormFwdOp((N,), target="nvidia-h200")) == 1


@pytest.mark.usefixtures("default_kernel")
@pytest.mark.parametrize(
    "limit",
    [
        pytest.param({"refusal": _serves(N)}, id="refused-call"),
        pytest.param({"devices": frozenset({"meta"})}, id="other-device"),
        pytest.param({"supported_archs": [90]}, id="other-architecture"),
    ],
)
def test_the_default_package_serves_what_the_named_one_does_not(limit) -> None:
    _package({"fill": _kernel(2, **limit)})
    assert _result(RMSNormFwdOp((2 * N,), target="acme"), 2 * N) == 1


@pytest.mark.usefixtures("default_kernel")
def test_each_package_orders_its_own_kernels() -> None:
    """Two packages may each hold a general kernel and share a key."""
    _package({"fill": _kernel(2, general=True), "short": _kernel(3, refusal=_serves(N))})
    assert _result(RMSNormFwdOp((N,), target="acme")) == 3
    assert _result(RMSNormFwdOp((2 * N,), target="acme"), 2 * N) == 2


@pytest.mark.usefixtures("default_kernel")
def test_an_ambiguity_within_a_package_does_not_fall_through() -> None:
    _package({"a": _kernel(2), "b": _kernel(3)})
    with pytest.raises(RuntimeError, match="dispatch is ambiguous: a, b"):
        _result(RMSNormFwdOp((N,), target="acme"))


def test_an_unserved_call_names_every_package_s_reason() -> None:
    _package({"fill": _kernel(2, refusal=_serves(N))})
    with pytest.raises(OpNotAvailableError, match="(?s)serves n <= 64.*runs on"):
        _result(RMSNormFwdOp((2 * N,), target="acme"), 2 * N)


def test_a_device_no_package_runs_on_names_the_package() -> None:
    _package({"fill": _kernel(2, devices=frozenset({"meta"}))})
    with pytest.raises(OpNotAvailableError, match="do not run on cpu, nor .* package 'acme'"):
        _result(RMSNormFwdOp((N,), target="acme"))


@pytest.mark.usefixtures("default_kernel")
def test_the_process_default_names_a_package_for_ops_not_yet_bound() -> None:
    _package({"fill": _kernel(2)})
    bound, unbound = RMSNormFwdOp((N,)), RMSNormFwdOp((N,))
    assert _result(bound) == 1
    set_default_target("acme")
    assert (_result(bound), _result(unbound), _result(RMSNormFwdOp((N,)))) == (1, 2, 2)
    assert _result(RMSNormFwdOp((N,), target=BUILTIN)) == 1


def test_an_op_defined_elsewhere_runs_its_own_kernels_under_a_named_package() -> None:
    """A package knows the ops of tileops only, so it is not reported as serving another."""
    _package({"fill": _kernel(2)})

    class ElsewhereOp(Op):
        spec = {
            "family": "norm",
            "signature": {
                "forall": {"M": "Dim", "N": "Dim", "T": "DType[float16]"},
                "inputs": {
                    "x": {"dtype": "T", "shape": "[M, N]"},
                    "weight": {"dtype": "T", "shape": "[N]"},
                },
                "outputs": {"y": {"dtype": "T", "shape": "[M, N]"}},
            },
        }
        kernel_types = {"fill": _kernel(3)}
        interfaces = {"rms_norm": RMSNormFwdInterface}

        def forward(self, x, weight):
            call = RMSNormCall(device=x.device, n=x.shape[1], dtype=x.dtype)
            return self.kernel_for("rms_norm", lambda: call)(x, weight)

    op = ElsewhereOp(target="acme")
    assert (_result(op), op.serving_target) == (3, BUILTIN)


def test_a_composite_hands_the_package_to_its_sub_ops() -> None:
    register_kernels(op="MoEGroupedGEMMFwdOp", package="acme", load=dict)
    op = FusedMoEExpertsFwdOp(target="acme")
    assert op._layers == ()
    assert op._gate_up()._kernel_package == "acme"


def test_kernels_registered_for_a_composite_are_refused() -> None:
    register_kernels(op="FusedMoEExpertsFwdOp", package="acme", load=lambda: {"fill": _kernel(2)})
    with pytest.raises(ValueError, match="implement none of its kernel interfaces"):
        FusedMoEExpertsFwdOp(target="acme")


@pytest.mark.usefixtures("default_kernel")
def test_an_op_names_every_package_whose_kernels_it_built() -> None:
    """A call the named package does not take runs the default one, which is then listed too."""
    _package({"fill": _kernel(2, refusal=_serves(32))})
    op = RMSNormFwdOp((32,), target="acme")
    assert op.serving_packages() == set()
    _result(op, 32)
    _result(op, 32)
    assert op.serving_packages() == {"acme"}
    wide = RMSNormFwdOp((N,), target="acme")
    _result(wide)
    assert (wide.serving_target, wide.serving_packages()) == ("acme", {"nvidia-h200"})


def test_a_class_both_packages_register_counts_for_the_one_asked_first(monkeypatch) -> None:
    shared = _kernel(2)
    add_kernel(monkeypatch, RMSNormFwdOp, "fill", shared)
    _package({"fill": shared})
    op = RMSNormFwdOp((N,), target="acme")
    _result(op)
    assert op.serving_packages() == {"acme"}


def test_a_whole_op_target_is_added_to_the_packages_that_prepared_its_inputs(monkeypatch) -> None:
    """A method such as ``repack`` runs a default kernel before the target serves the call."""
    register_kernel_builder(
        op="RMSNormFwdOp",
        target="whole",
        build_kernel=lambda *inputs, **params: lambda x, weight: torch.full_like(x, 3),
    )
    add_kernel(monkeypatch, RMSNormFwdOp, "fill", _kernel(1))
    op = RMSNormFwdOp((N,), target="whole")
    call = RMSNormCall(device=torch.device("cpu"), n=N, dtype=DTYPE)
    op.kernel_for("rms_norm", lambda: call)
    assert _result(op) == 3
    assert op.serving_packages() == {"nvidia-h200", "whole"}


def test_a_composite_lists_the_packages_of_the_sub_ops_that_built_kernels() -> None:
    class Dense(Kernel, MGroupedGEMMFwdInterface):
        devices = frozenset({"cpu"})

        @classmethod
        def entry_for(cls, call):
            return cls, cls

        def forward(self, a, b, layout_metadata, out=None, *, bias=None):
            raise NotImplementedError

    register_kernels(op="MoEGroupedGEMMFwdOp", package="acme", load=lambda: {"dense": Dense})
    op = FusedMoEExpertsFwdOp(target="acme")
    gate_up = op._gate_up()
    assert op.serving_packages() == set()
    call = MGroupedGEMMCall(device=torch.device("cpu"))
    gate_up.kernel_for("grouped_gemm", lambda: call)
    assert op.serving_packages() == {"acme"}


@pytest.mark.parametrize("first", ["tileops", "acme_tileops"])
def test_an_installed_distribution_is_found_by_its_entry_point(tmp_path, first) -> None:
    """A package outside this repository, whichever of the two is imported first."""
    (tmp_path / "acme_tileops.py").write_text(_DISTRIBUTION)
    info = tmp_path / "acme_tileops-1.0.dist-info"
    info.mkdir()
    (info / "METADATA").write_text("Metadata-Version: 2.1\nName: acme-tileops\nVersion: 1.0\n")
    (info / "entry_points.txt").write_text("[tileops.backends]\nacme = acme_tileops\n")
    path = os.pathsep.join([str(tmp_path), *filter(None, sys.path)])
    subprocess.run(
        [sys.executable, "-c", f"import {first}\n{_CALLER}"],
        env={**os.environ, "PYTHONPATH": path},
        check=True,
    )


def test_kernels_load_once_and_a_failed_load_is_tried_again() -> None:
    attempts = []

    def load():
        attempts.append(1)
        if len(attempts) == 1:
            raise ImportError("no compiler")
        return {"fill": _kernel(2)}

    register_kernels(op="RMSNormFwdOp", package="acme", load=load)
    assert attempts == []
    with pytest.raises(ImportError, match="no compiler"):
        RMSNormFwdOp((N,), target="acme")
    for _ in range(2):
        assert _result(RMSNormFwdOp((N,), target="acme")) == 2
    assert len(attempts) == 2


@pytest.mark.usefixtures("default_kernel")
@pytest.mark.parametrize(
    ("broken", "error"),
    [
        pytest.param(lambda: 1 / 0, ZeroDivisionError, id="raises"),
        pytest.param(lambda: {"bad": object}, ValueError, id="no-kernel"),
        pytest.param(
            lambda: {"a": _kernel(2, general=True), "b": _kernel(3, general=True)},
            ValueError,
            id="two-general",
        ),
    ],
)
def test_an_instance_keeps_asking_for_a_package_that_failed(broken, error) -> None:
    """Neither the instance nor the registry remembers kernels that were not installed."""
    loads = [broken, lambda: {"fill": _kernel(2)}]
    register_kernels(op="RMSNormFwdOp", package="acme", load=lambda: loads.pop(0)())
    op = RMSNormFwdOp((N,))
    set_default_target("acme")
    with pytest.raises(error):
        _result(op)
    assert _result(op) == 2


def test_threads_constructing_together_load_once() -> None:
    started = threading.Barrier(4)
    loads = []

    def load():
        loads.append(1)
        time.sleep(0.05)
        return {"fill": _kernel(2)}

    def construct(_):
        started.wait(10)
        return _result(RMSNormFwdOp((N,), target="acme"))

    register_kernels(op="RMSNormFwdOp", package="acme", load=load)
    with ThreadPoolExecutor(4) as pool:
        assert list(pool.map(construct, range(4))) == [2] * 4
    assert loads == [1]


def test_a_load_does_not_block_a_thread_that_registers() -> None:
    """A load waits for a module another thread is importing, whose top level registers."""
    loading, registered = threading.Event(), threading.Event()

    def load():
        loading.set()
        assert registered.wait(10), "registration waited for the load"
        return {"fill": _kernel(2)}

    def register():
        loading.wait(10)
        register_kernels(op="LayerNormFwdOp", package="acme", load=dict)
        registered.set()

    register_kernels(op="RMSNormFwdOp", package="acme", load=load)
    other = threading.Thread(target=register)
    other.start()
    assert _result(RMSNormFwdOp((N,), target="acme")) == 2
    other.join()


def test_importing_every_op_imports_no_kernel() -> None:
    """The kernels are imported by their package's load alone."""
    code = (
        "import tileops\n"
        "from tileops._kernels.kernel_base import Kernel\n"
        "for family in tileops._FAMILIES: getattr(tileops, family)\n"
        "assert not Kernel.__subclasses__(), Kernel.__subclasses__()"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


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


def test_a_load_that_asks_for_its_own_kernels_is_refused() -> None:
    def load():
        RMSNormFwdOp((N,), target="acme")
        return {}

    register_kernels(op="RMSNormFwdOp", package="acme", load=load)
    with pytest.raises(BackendError, match="while it loads them"):
        RMSNormFwdOp((N,), target="acme")


def test_registration_refuses_what_could_not_be_selected() -> None:
    _package({})
    with pytest.raises(BackendError, match="already registers"):
        _package({})
    with pytest.raises(BackendError, match="which this TileOPs does not have"):
        register_kernels(op="NoSuchOp", package="acme", load=dict)
    for register in (
        lambda: register_detector("acme", lambda device: False),
        lambda: register_kernel_builder("RMSNormFwdOp", "nvidia-h200", lambda *a, **k: None),
    ):
        with pytest.raises(BackendError, match="name of a kernel package"):
            register()
    with pytest.raises(BackendError, match="default kernel package"):
        _package({}, package="nvidia-h200")
    register_detector("whole", lambda device: False)
    with pytest.raises(BackendError, match="name of a target"):
        _package({}, package="whole")
    with pytest.raises(UnknownTargetError, match=r"kernel packages: \['acme', 'nvidia-h200'\]"):
        _result(RMSNormFwdOp((N,), target="absent"))


def test_a_default_package_that_cannot_be_imported_is_named(monkeypatch) -> None:
    registry.KERNEL_LOADERS.clear()
    registry.LOADED_KERNELS.clear()
    with monkeypatch.context() as patch:
        patch.setattr(registry, "_DEFAULT_PACKAGE_MODULE", "tileops_absent_package")
        with pytest.raises(BackendError, match="default kernel package 'nvidia-h200' cannot be"):
            RMSNormFwdOp((N,))
    RMSNormFwdOp((N,))


@pytest.mark.usefixtures("default_kernel")
def test_a_kernel_is_built_and_tuned_in_the_context_its_class_names(monkeypatch) -> None:
    """A class that overrides ``building`` never enters TileLang's compile target."""
    import tileops._kernels.kernel_base as kernel_base

    entered, tuned = [], []

    @contextlib.contextmanager
    def building(cls, device):
        entered.append(device)
        with device_context(device):
            yield

    def refuse(device):
        raise AssertionError("entered TileLang's build context")

    monkeypatch.setattr(kernel_base, "building_on", refuse)
    _package(
        {"fill": _kernel(2, building=classmethod(building), autotune=lambda self: tuned.append(1))}
    )
    op = RMSNormFwdOp((N,), target="acme")
    assert _result(op) == 2
    op.request_tune()
    late = RMSNormFwdOp((N,), target="acme")
    late.request_tune()
    assert _result(late) == 2
    assert tuned == [1, 1] and entered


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

"""A persisted tuning result is reused only while the inputs it was timed on are unchanged.

TileLang stores no tuning result for a tuner with an input supplier. ``tileops._kernels.autotune``
keys one on TileLang's key without the supplier plus the supplier's fingerprint.
"""

import csv
import importlib
import linecache
import os
import shutil
import subprocess
import sys
import tempfile
import textwrap
from functools import wraps
from pathlib import Path

import pytest
import tilelang
import tilelang.language as T
import torch

from tileops._kernels.autotune import (
    _first_party,
    _outside_installed_packages,
    supply_fingerprint,
)
from tileops._kernels.kernel_base import Kernel
from tileops.validation.workloads.device import run_device

_REPO = Path(__file__).resolve().parents[2]

# The modules a supplier is built from: a constant, a helper it calls, and the supplier.
_MODULES = {
    "consts": "ROWS = 4\n",
    "helper": """
import torch

FILL = 8

def lengths(rows):
    return torch.full((rows,), FILL, dtype=torch.int32)
""",
    "supplier": """
import torch

import helper
from consts import ROWS

FILL = [8]
OFFSETS = torch.zeros(2, dtype=torch.int32)
# Iterated, and NAMES filled, in the per-process string-hash order.
TAGS = {("lengths", "int32"), ("offsets", "int32"), ("scales", "float32")}
NAMES = dict.fromkeys(name for name, _ in TAGS)

class Shape:
    def __init__(self, rows):
        self.rows = rows

    def supply(self, params):
        return [helper.lengths(self.rows)]

class Slotted:
    __slots__ = ("rows",)

    def __init__(self, rows):
        self.rows = rows

    def supply(self, params):
        return [helper.lengths(self.rows)]

class State:
    def __init__(self):
        self.rows = 4

class Held:
    state = State()

    def __call__(self, params):
        return [helper.lengths(self.state.rows)]

def make(rows):
    def supply_prog(params):
        return [helper.lengths(rows), sorted(TAGS), sorted(NAMES)]
    return supply_prog

def supply_prog(params):
    return [helper.lengths(ROWS) * FILL[0] + OFFSETS[0]]
""",
}


def _set_fill(module) -> None:
    module.FILL[0] = 9


def _set_offset(module) -> None:
    module.OFFSETS[0] = 2


def _set_held_rows(module) -> None:
    module.Held.state.rows = 5


# change -> (supplier before, supplier after, module edits, runtime change in between). Each
# changes one fact the supplied inputs depend on. A supplier is "function", "held",
# "closure:<rows>", "method:<rows>" or "slotted:<rows>".
_CHANGES = {
    "supplier source": (
        "function",
        "function",
        {"supplier": _MODULES["supplier"].replace("lengths(ROWS)", "lengths(ROWS + 1)")},
        None,
    ),
    "imported constant": ("function", "function", {"consts": "ROWS = 5\n"}, None),
    "mutated global": ("function", "function", {}, _set_fill),
    "integer tensor values": ("function", "function", {}, _set_offset),
    "closed-over value": ("closure:4", "closure:5", {}, None),
    "bound object attribute": ("method:4", "method:5", {}, None),
    "slotted object attribute": ("slotted:4", "slotted:5", {}, None),
    "class-held object attribute": ("held", "held", {}, _set_held_rows),
}


def _write_modules(root: Path, edits: dict[str, str]) -> None:
    for name, source in {**_MODULES, **edits}.items():
        (root / f"{name}.py").write_text(textwrap.dedent(source))


def _reload():
    """The ``supplier`` module, with every module it is built from reloaded from disk."""
    linecache.clearcache()
    importlib.invalidate_caches()
    for name in _MODULES:
        module = importlib.reload(importlib.import_module(name))
    return module


def _supplier(module, spec: str):
    kind, _, rows = spec.partition(":")
    if kind == "closure":
        return module.make(int(rows))
    if kind == "method":
        return module.Shape(int(rows)).supply
    if kind == "slotted":
        return module.Slotted(int(rows)).supply
    if kind == "held":
        return module.Held()
    return module.supply_prog


@pytest.fixture
def supplier_modules(tmp_path, monkeypatch):
    """The ``_MODULES`` in *tmp_path*, importable and reloadable."""
    _write_modules(tmp_path, {})
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.setattr(sys, "dont_write_bytecode", True)
    yield tmp_path
    for name in _MODULES:
        sys.modules.pop(name, None)


@pytest.mark.smoke
@pytest.mark.parametrize("change", list(_CHANGES))
def test_fingerprint_changes_with_what_the_supplier_feeds(supplier_modules, change):
    """Each fact the supplied inputs depend on enters the fingerprint."""
    before_spec, after_spec, edits, mutate = _CHANGES[change]
    before = supply_fingerprint(_supplier(_reload(), before_spec))
    assert supply_fingerprint(_supplier(_reload(), before_spec)) == before

    _write_modules(supplier_modules, edits)
    module = _reload()
    if mutate is not None:
        mutate(module)
    assert supply_fingerprint(_supplier(module, after_spec)) != before


@pytest.mark.smoke
@pytest.mark.parametrize(
    "decorate",
    [wraps(object.__new__), wraps(torch.nn.functional.relu), torch.no_grad()],
    ids=["no-module", "third-party-name", "third-party-decorator"],
)
def test_fingerprint_tracks_a_wrapper_by_either_module(decorate):
    """A supplier whose module name and defining module differ still captures its inputs."""

    def make(fill):
        lengths = torch.full((2,), fill, dtype=torch.int32)

        @decorate
        def supply(params):
            return [lengths]

        return supply

    supplier = make(4)
    assert supplier.__module__ != supplier.__globals__["__name__"]
    assert supply_fingerprint(supplier) == supply_fingerprint(make(4))
    assert supply_fingerprint(supplier) != supply_fingerprint(make(5))


@pytest.mark.smoke
def test_fingerprint_is_the_same_in_another_process(supplier_modules):
    """An unchanged supplier keeps its fingerprint across processes, string hash seed included."""
    script = (
        "import sys; sys.path.insert(0, sys.argv[1]); import supplier;"
        "from tileops._kernels.autotune import supply_fingerprint;"
        "print(supply_fingerprint(supplier.make(4)), supply_fingerprint(supplier.Shape(4).supply))"
    )
    module = _reload()
    expected = [
        supply_fingerprint(_supplier(module, "closure:4")),
        supply_fingerprint(_supplier(module, "method:4")),
    ]
    # Two seeds that iterate ``TAGS`` and fill ``NAMES`` in different orders.
    for seed in ("1", "2"):
        run = subprocess.run(
            [sys.executable, "-c", script, str(supplier_modules)],
            capture_output=True,
            text=True,
            check=True,
            env={**os.environ, "PYTHONPATH": str(_REPO / "src"), "PYTHONHASHSEED": seed},
        )
        assert run.stdout.split() == expected, f"hash seed {seed}"


@pytest.mark.smoke
def test_fingerprinting_a_supplier_does_not_read_the_build_target(supplier_modules, monkeypatch):
    """Supplier source classification works even when no build device can be queried."""
    module = _reload()
    expected = supply_fingerprint(module.supply_prog)

    def unavailable():
        raise AssertionError("fingerprinting must not query the build device")

    monkeypatch.setattr("tileops._kernels.build_target.current_target", unavailable)
    _outside_installed_packages.cache_clear()
    assert supply_fingerprint(module.supply_prog) == expected


@pytest.mark.smoke
def test_fingerprint_distinguishes_installed_and_local_files(supplier_modules):
    """An installed helper stays opaque even alongside local supplier source."""
    metadata = supplier_modules / "helper-1.0.dist-info"
    metadata.mkdir()
    with (metadata / "RECORD").open("w", encoding="utf-8", newline="") as manifest:
        csv.writer(manifest).writerows(
            [("helper.py", "", ""), (str(supplier_modules / "consts.py"), "", "")]
        )
    _outside_installed_packages.cache_clear()
    try:
        module = _reload()
        assert not _first_party(module.helper.__name__)
        assert not _first_party("consts")
        assert _first_party(module.__name__)
        before = supply_fingerprint(module.supply_prog)
        module.helper.FILL = 16
        assert supply_fingerprint(module.supply_prog) == before
        _set_fill(module)
        assert supply_fingerprint(module.supply_prog) != before
    finally:
        _outside_installed_packages.cache_clear()


@pytest.mark.smoke
def test_fingerprint_tracks_imported_helper_runtime_state(supplier_modules):
    module = _reload()
    before = supply_fingerprint(module.supply_prog)
    module.helper.FILL = 16
    assert supply_fingerprint(module.supply_prog) != before


@pytest.mark.smoke
def test_fingerprint_tracks_replaced_function_code(supplier_modules):
    module = _reload()
    before = supply_fingerprint(module.supply_prog)
    module.supply_prog.__code__ = (lambda params: []).__code__
    assert supply_fingerprint(module.supply_prog) != before


@pytest.mark.smoke
def test_fingerprint_tracks_non_kernel_config(supplier_modules):
    module = _reload()
    supplier = module.Shape(4)
    supplier.config = {"rows": 4}
    before = supply_fingerprint(supplier.supply)
    supplier.config["rows"] = 8
    assert supply_fingerprint(supplier.supply) != before


_EXTENT = 4096


def _doubling_builder():
    extent = _EXTENT

    @tilelang.jit(out_idx=[1])
    def program(block: int = 256):
        @T.prim_func
        def main(x: T.Tensor((extent,), "float32"), y: T.Tensor((extent,), "float32")):
            with T.Kernel(T.ceildiv(extent, block), threads=128) as bx:
                for i in T.Parallel(block):
                    y[bx * block + i] = x[bx * block + i] * 2.0

        return main

    return program


def _filled_supplier(fill: float):
    def supply_prog(params):
        # Read by the test that runs this process.
        print("supplied", flush=True)
        return [torch.full((_EXTENT,), fill, dtype=torch.float32, device=run_device())]

    return supply_prog


class _DoublingKernel(Kernel):
    autotune_configs = [{"block": 256}, {"block": 512}]

    def __init__(self, supply_prog) -> None:
        super().__init__()
        self.kernel = _doubling_builder()
        self._supply_prog = supply_prog
        self.init_config()

    @property
    def default_config(self) -> dict:
        return {"block": 256}

    @property
    def autotune_supply_prog(self):
        return self._supply_prog

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.kernel(**self.config)(x)


def _tune_once(cache_dir: str, fill: float, blocks: str) -> None:
    """Tune a fresh kernel over the comma-separated *blocks* on inputs filled with *fill*, its
    results stored in *cache_dir*.

    Run in a process of its own, as each nightly run is.
    """
    tilelang.env.TILELANG_CACHE_DIR = cache_dir
    tilelang.env.is_cache_enabled = lambda: True
    tilelang.env.is_autotune_cache_disabled = lambda: False
    kernel = _DoublingKernel(_filled_supplier(fill))
    kernel.autotune_configs = [{"block": int(block)} for block in blocks.split(",")]
    kernel.autotune(warmup=1, rep=1)


def _supplied_in_new_process(
    cache_dir: Path, fill: float, seed: str, blocks: str = "256,512"
) -> int:
    """How often the supplier fed a tuning run in a new process with hash seed *seed*."""
    script = (
        "import importlib.util, sys;"
        "spec = importlib.util.spec_from_file_location('supply_key_case', sys.argv[1]);"
        "case = importlib.util.module_from_spec(spec); sys.modules['supply_key_case'] = case;"
        "spec.loader.exec_module(case);"
        "case._tune_once(sys.argv[2], float(sys.argv[3]), sys.argv[4])"
    )
    run = subprocess.run(
        [sys.executable, "-c", script, __file__, str(cache_dir), str(fill), blocks],
        capture_output=True,
        text=True,
        env={
            **os.environ,
            "PYTHONPATH": os.pathsep.join([str(_REPO / "src"), str(_REPO)]),
            "PYTHONHASHSEED": seed,
        },
    )
    run.check_returncode()
    return run.stdout.split().count("supplied")


@pytest.mark.smoke
@pytest.mark.cuda_only("cuda-kernel")
def test_persisted_result_is_tuned_again_after_the_supplier_changes():
    """Across processes, the stored result is read for an unchanged supplier and tuned
    again for a changed one or for other candidates."""
    # TileLang moves a result into the cache by rename, so the cache stands on the file system
    # of TileLang's cache directory, where its staging lives.
    os.makedirs(tilelang.env.TILELANG_CACHE_DIR, exist_ok=True)
    cache_dir = Path(tempfile.mkdtemp(dir=tilelang.env.TILELANG_CACHE_DIR))
    try:
        assert _supplied_in_new_process(cache_dir, 1.0, "1"), "the first run found a result"
        assert _supplied_in_new_process(cache_dir, 1.0, "2") == 0, (
            "an unchanged supplier tuned again instead of reading its result"
        )
        assert _supplied_in_new_process(cache_dir, 2.0, "3"), (
            "a changed supplier reused the result tuned on the old inputs"
        )
        assert _supplied_in_new_process(cache_dir, 2.0, "4", blocks="128,256"), (
            "other candidates on an unchanged supplier reused the result tuned for the first"
        )
    finally:
        shutil.rmtree(cache_dir, ignore_errors=True)


@pytest.mark.smoke
def test_an_installed_kernel_package_is_fingerprinted(supplier_modules, monkeypatch):
    """An upgrade that changes an installed kernel package's builder retunes it: the package is
    first-party from the load of its kernels on, and the default one always."""
    from tileops.backend import _registry

    assert _first_party("tileops_nvidia_h200.gemm.general")
    monkeypatch.setattr("tileops._kernels.autotune._outside_installed_packages", lambda name: False)
    assert not _first_party("acme_kernels.gemm")
    kernel = type("AcmeKernel", (), {"__module__": "acme_kernels.gemm"})
    monkeypatch.setitem(_registry.LOADED_KERNELS, ("GEMMFwdOp", "acme"), {"gemm_fwd": kernel})
    assert _first_party("acme_kernels.gemm")

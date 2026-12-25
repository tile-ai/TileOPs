"""Third-party baselines the bench files time next to their torch reference.

A selected library resolves through :func:`baseline_module` or a ``*_op`` resolver, a
preferred one through :func:`optional_baseline`; one rule decides whether a library can
run on the run device. Where a selected library cannot, a CUDA row fails, since
``.github/runner/Dockerfile`` installs every one and a degraded image has to fail the row
it degraded, and a row on another device is skipped with the reason. A preferred one that
cannot drops its tag. A kernel that cannot express the case is the bench file's call: that
row carries no tag for the library and says why.

Importing this module also arms :class:`_FlagGemsImportOrder`.
"""

import contextlib
import importlib
import importlib.abc
import importlib.util
import sys
from collections.abc import Callable, Sequence
from itertools import accumulate
from typing import Any

import pytest
import torch

from benchmarks.api import TORCH_COMPILE_TAG, Implementation
from benchmarks.timing import bench_device

__all__ = [
    "DEEPGEMM_TAG",
    "DEEPSPEED_TAG",
    "FLAGGEMS_TAG",
    "FLASHINFER_TAG",
    "FLA_TAG",
    "INDUCTOR_INT8_REASON",
    "QUACK_TAG",
    "TILEKERNELS_TAG",
    "TORCH_COMPILE_TAG",
    "VLLM_TAG",
    "backward_of",
    "baseline_module",
    "compiled_reference",
    "deepgemm_module",
    "deepgemm_op",
    "deepspeed_op",
    "fla_op",
    "flaggems_dims",
    "flaggems_group_norm",
    "flaggems_op",
    "flashinfer_op",
    "flashinfer_paged_kv",
    "flashinfer_workspace",
    "optional_baseline",
    "per_axis_values",
    "private_float32_logits",
    "private_inputs",
    "private_written",
    "quack_op",
    "vllm_config",
    "vllm_op",
    "vllm_state_lines",
]

QUACK_TAG = "quack"
DEEPGEMM_TAG = "deepgemm"
DEEPSPEED_TAG = "deepspeed"
FLAGGEMS_TAG = "flaggems"
FLASHINFER_TAG = "flashinfer"
FLA_TAG = "fla"
TILEKERNELS_TAG = "tilekernels"
VLLM_TAG = "vllm"
# Why a torch-compile row of an INT8 quantizer has no ratio.
INDUCTOR_INT8_REASON = "Inductor lowering does not preserve the reference's exact INT8 codes"


def compiled_reference(fn: Callable, *, preserve_precision: bool = False) -> Callable:
    """Compile one full graph without an extra eager execution of stateful or random code.

    Reset Dynamo for shared reference code; ``preserve_precision`` retains rounding casts."""
    torch._dynamo.reset()
    compiled: list[Callable] = []

    def compiled_fn(*args: Any, **kwargs: Any) -> Any:
        if not compiled:
            options = {"emulate_precision_casts": True} if preserve_precision else None
            compiled.append(torch.compile(fn, dynamic=False, fullgraph=True, options=options))
        try:
            return compiled[0](*args, **kwargs)
        except (torch._dynamo.exc.Unsupported, torch._dynamo.exc.UserError) as exc:
            raise AssertionError(
                f"{TORCH_COMPILE_TAG}: {getattr(fn, '__name__', fn)} must compile as one full graph"
            ) from exc

    return compiled_fn


def _unavailable(module: str, library: str, package: "str | None" = None) -> "str | None":
    """Why *library* cannot run on the run device, or ``None`` when it can.

    It cannot where it is CUDA-only and the device is not CUDA, or where its own *package*
    is absent: its top-level package unless it lives under a namespace others share, as
    ``nvidia.cudnn`` does.
    """
    # Libraries whose kernels are CUDA's own: no other device runs them, installed or not.
    # The rest, Triton-based or with platform plugins, run wherever they are installed.
    cuda_only = {"cudnn", "deepgemm", "deepspeed", "fa3", "flashinfer", "nvmath", "quack"}
    device = bench_device()
    if library in cuda_only and device.type != "cuda":
        return f"{library} runs on cuda, not {device}"
    if not _installed(package or module.split(".")[0]):
        return f"{library} is not installed for {device}"
    return None


def baseline_module(module: str, library: str, package: "str | None" = None) -> Any:
    """Import *module* of the selected baseline *library*.

    Where the library cannot run, a CUDA row fails, since the runner image installs every
    selected baseline, and a row on another device is skipped with the reason. A module of
    an installed library that fails to import is a broken installation on any device.

    Raises:
        RuntimeError: The library cannot run on a CUDA run device, or *module* fails to
            import.
    """
    reason = _unavailable(module, library, package)
    if reason is not None:
        if bench_device().type == "cuda":
            raise RuntimeError(
                f"{reason}; it is a selected baseline for this case: install it "
                f"(see .github/runner/Dockerfile) or drop the tag from the bench file"
            )
        pytest.skip(reason)
    try:
        return importlib.import_module(module)
    except ImportError as exc:
        raise RuntimeError(f"{library} is installed, but {module} fails to import: {exc}") from exc


def optional_baseline(module: str, library: str, *names: str) -> Any:
    """*names* of *module* for a preferred baseline, or ``None`` when it cannot run here.

    ``None`` where the library cannot run on the run device, and where the import or a
    name fails, as ``from module import names`` under ``except ImportError`` gives: the
    caller drops the tag. With no *names*, the module itself.
    """
    if _unavailable(module, library) is not None:
        return None
    try:
        mod = importlib.import_module(module)
    except ImportError:
        return None
    if not names:
        return mod
    found = tuple(getattr(mod, name, None) for name in names)
    if any(value is None for value in found):
        return None
    return found[0] if len(found) == 1 else found


def _installed(package: str) -> bool:
    """Whether *package* can be found, its parent packages included."""
    try:
        return importlib.util.find_spec(package) is not None
    except ModuleNotFoundError:
        return False


def _resolve(module: str, attr: str, library: str) -> Any:
    """Return ``module.attr``, naming the library in every failure message.

    Raises:
        RuntimeError: What :func:`baseline_module` raises, or ``module`` lacks ``attr``.
    """
    mod = baseline_module(module, library)
    target = mod
    for part in attr.split("."):
        target = getattr(target, part, None)
        if target is None:
            raise RuntimeError(
                f"{library} {getattr(mod, '__version__', '?')} does not expose "
                f"{module}.{attr}; the adapter needs updating for this version"
            )
    return target


def _claim_registry_before_flaggems() -> None:
    """Import vllm's custom ops, if installed, before flag_gems registers any.

    In the other order the process aborts: flag_gems claims schemas that vllm's
    ``_moe_C`` then re-defines, and the failed ``aoti_torch_library_def`` throws
    through a C++ static initializer, past any ``except``. Costs the vllm import
    in every process that reaches flag_gems.
    """
    with contextlib.suppress(ImportError):
        importlib.import_module("vllm._custom_ops")


class _FlagGemsImportOrder(importlib.abc.MetaPathFinder):
    """Hold that order for every importer, not just :func:`flaggems_op`.

    Returns ``None`` always: it claims no module, it only runs first.
    """

    _importing = False

    def find_spec(self, fullname, path=None, target=None):
        if fullname != "flag_gems" and not fullname.startswith("flag_gems."):
            return None
        if _FlagGemsImportOrder._importing:
            return None
        _FlagGemsImportOrder._importing = True
        try:
            _claim_registry_before_flaggems()
        finally:
            _FlagGemsImportOrder._importing = False
        return None


# Arm the guard once. ``benchmarks/conftest.py`` imports this module for it.
if not any(isinstance(finder, _FlagGemsImportOrder) for finder in sys.meta_path):
    sys.meta_path.insert(0, _FlagGemsImportOrder())


def _builds_pointwise_kernel(fn: Callable) -> bool:
    """Is *fn* built by flag_gems' ``pointwise_dynamic``?

    Structural rather than a list of names: the module defining such an op holds a
    ``pointwise_dynamic`` kernel object, and no other flag_gems module does.
    """
    module = sys.modules.get(getattr(fn, "__module__", ""))
    if module is None:
        return False
    return any(
        type(value).__module__.startswith("flag_gems.utils.pointwise_dynamic")
        for value in vars(module).values()
    )


def flaggems_op(name: str) -> Callable:
    """Return the ``flag_gems.ops`` entry point *name*.

    Its parameters follow the aten schema, not the ``torch.nn.functional``
    signature: ``softmax(self, dim, half_to_float=False)``,
    ``group_norm(input, weight, bias, N, C, HxW, group, eps)``.

    Raises:
        RuntimeError: When *name* is built by ``pointwise_dynamic``, whose second
            launch aborts the process.
    """
    fn = _resolve("flag_gems.ops", name, "flag_gems")
    if _builds_pointwise_kernel(fn):
        raise RuntimeError(
            f"flag_gems.ops.{name} goes through LibEntry, whose argument cache "
            "misaligns under triton 3.7: it returns once, then aborts the process on "
            "the second launch, which a timing loop reaches immediately. Reaching such "
            "a kernel means launching it through triton's own Autotuner, the way "
            "benchmarks/ops/bench_pool.py does for two named pooling kernels"
        )
    return fn


def flaggems_dims(dim) -> list:
    """Wrap a manifest row's ``dim`` into the list flag_gems' reductions take."""
    return list(dim) if isinstance(dim, (list, tuple)) else [dim]


def per_axis_values(value: int | Sequence[int], ndim: int) -> tuple[int, ...]:
    """A convolution or pooling parameter as one value per spatial axis, as the manifest
    reads it, for a library that takes the axes spelled out."""
    return (value,) * ndim if isinstance(value, int) else tuple(value)


def flaggems_group_norm(n: int, c: int, hxw: int, groups: int, eps: float) -> Callable:
    """Return flag_gems' group_norm bound to this geometry, output only.

    It takes the geometry rather than reading it off the input, and ``None`` for
    an unaffine row.
    """
    fn = flaggems_op("group_norm")

    def baseline_fn(x, weight=None, bias=None):
        return fn(x, weight, bias, n, c, hxw, groups, eps)[0]

    return baseline_fn


def quack_op(name: str, module: str = "quack") -> Callable:
    """Resolve a QuACK CuTeDSL kernel from the runner image."""
    return _resolve(module, name, "quack")


# The runner image's only DeepGEMM is the copy vllm's wheel vendors.
DEEPGEMM_MODULE = "vllm.third_party.deep_gemm"


def deepgemm_module() -> Any:
    """Import DeepGEMM as the runner image carries it."""
    return baseline_module(DEEPGEMM_MODULE, "deepgemm")


def deepgemm_op(name: str) -> Callable:
    """Return the DeepGEMM entry point *name*.

    Its GEMMs write into a caller-allocated output and return ``None``, so an adapter
    allocates before it calls.
    """
    return _resolve(DEEPGEMM_MODULE, name, "deepgemm")


def deepspeed_op(name: str) -> Any:
    """Resolve an entry of DeepSpeed's prebuilt quantizer extension."""
    return _resolve("deepspeed.ops.quantizer.quantizer_op", name, DEEPSPEED_TAG)


def flashinfer_op(name: str, module: str = "") -> Callable:
    """Return the ``flashinfer`` entry point *name*, dots allowed for submodules."""
    return _resolve(f"flashinfer.{module}" if module else "flashinfer", name, "flashinfer")


def flashinfer_workspace(device: torch.device, mib: int = 128) -> torch.Tensor:
    """The scratch buffer a FlashInfer wrapper is constructed with."""
    return torch.empty(mib * 1024 * 1024, dtype=torch.uint8, device=device)


def flashinfer_paged_kv(
    page_table: torch.Tensor, seqlens: torch.Tensor, page_size: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """FlashInfer's paged-KV CSR over the pages each request reaches.

    Returns ``(indptr, indices, last_page_len)``: int32 page offsets per request, the
    concatenated page ids from ``page_table[b, :pages_b]``, and the fill of each last page.
    """
    seqlens = seqlens.int()
    pages = ((seqlens + page_size - 1) // page_size).tolist()
    indptr = torch.tensor([0, *accumulate(pages)], dtype=torch.int32, device=page_table.device)
    indices = torch.cat([page_table[b, :n] for b, n in enumerate(pages)])
    return indptr, indices, (seqlens - 1) % page_size + 1


def fla_op(name: str) -> Callable:
    """Return the ``fla`` entry point *name*, dots allowed for submodules."""
    return _resolve("fla", name, FLA_TAG)


def vllm_op(name: str, module: str = "_custom_ops") -> Callable:
    """Return the entry point *name* of ``vllm.<module>``, ``vllm._custom_ops`` by default.

    Most of them write into a caller-allocated out tensor and return ``None``,
    so an adapter has to allocate before the timed region, not inside it.

    Raises:
        RuntimeError: When flag_gems got to the registry first, which
            :func:`_claim_registry_before_flaggems` explains. Importing vllm here
            would abort the process, so this reports it instead.
    """
    if "flag_gems" in sys.modules and "vllm._custom_ops" not in sys.modules:
        raise RuntimeError(
            "flag_gems was imported before vllm, and importing vllm now would abort "
            "the process inside a C++ static initializer. Import benchmarks.baselines "
            "before anything that imports flag_gems (benchmarks/conftest.py does), or "
            "resolve flag_gems through flaggems_op"
        )
    return _resolve(f"vllm.{module}", name, VLLM_TAG)


def vllm_config() -> Any:
    """vLLM's default config, current while a vLLM layer is built."""
    config = baseline_module("vllm.config", VLLM_TAG)
    return config.set_current_vllm_config(config.VllmConfig())


def backward_of(output: torch.Tensor) -> Any:
    """Return a callable running *output*'s backward on the thread that calls it.

    How a baseline reaches its gradients: ``Tensor.backward`` hands the graph to
    autograd's engine thread, whose kernels carry no iteration id for the timer to
    attribute them to, and charges the baseline for engine overhead a tileops backward
    op never pays. Takes one gradient per output of the op that produced *output*, so
    one returning ``(out, lse)`` is driven with ``(grad, None)``.
    """
    node = output.grad_fn
    if node is None:
        raise ValueError(
            f"{type(output).__name__} has no grad_fn; build the graph under "
            "enable_grad on inputs that require grad before timing its backward."
        )
    # A Python autograd.Function's node exposes apply() and is not callable; a node
    # built in C++ is callable and has no apply(). Neither offers the other's form.
    return getattr(node, "apply", None) or node


def private_inputs(run: Callable, inputs: tuple, *positions: int, **kwargs: Any) -> Implementation:
    """*run* on *inputs*, with the ones at *positions* replaced by copies it may overwrite.

    The copies are restored from *inputs* before every round, outside the timed call.
    *kwargs* go to the :class:`Implementation`.
    """
    args = list(inputs)
    owned = [i for i in positions if inputs[i] is not None]
    for i in owned:
        # clone() would pack a padded state pool before the timed call.
        src = inputs[i]
        args[i] = src.new_empty_strided(src.shape, src.stride()).copy_(src)

    def reset() -> None:
        for i in owned:
            args[i].copy_(inputs[i])

    return Implementation(run=run, args=tuple(args), reset=reset, **kwargs)


def private_written(run: Callable, case: Any) -> Implementation:
    """*run* on the case's inputs, with private copies of the ones its call writes."""
    names = list(case._call.signature.inputs)
    written = sorted(names.index(name) for name in case._call.written)
    return private_inputs(run, case.inputs, *written)


def vllm_state_lines(pool: torch.Tensor, slots: torch.Tensor):
    """vLLM's cache lines for *pool*, the line of each of *slots*, and the reset that loads
    the pool into them. vLLM skips cache line 0, its null block, so pool slot i is line i + 1.
    """
    lines = pool.new_empty_strided((pool.shape[0] + 1, *pool.shape[1:]), pool.stride())

    def reset() -> None:
        lines[1:].copy_(pool)

    return lines, slots + 1, reset


def private_float32_logits(
    run: Callable, logits: torch.Tensor, *args: Any, **kwargs: Any
) -> Implementation:
    """*run* on a float32 copy of *logits* it masks in place, restored before every round.

    Takes ``(logits_fp32, *args)``; *kwargs* go to the :class:`Implementation`.
    """
    private = torch.empty_like(logits, dtype=torch.float32)

    def reset() -> None:
        private.copy_(logits)

    return Implementation(run=run, args=(private, *args), reset=reset, **kwargs)

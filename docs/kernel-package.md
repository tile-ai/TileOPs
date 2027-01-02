# Writing a Kernel Package

A kernel package supplies kernels for TileOPs ops. It is a separate Python package that TileOPs discovers when it is installed. [`tests/example_kernel_package/`](../tests/example_kernel_package/) is a complete example, and CI installs and validates it from outside this repository.

## Files

```
pyproject.toml               declares the entry point
acme_tileops/__init__.py     registers the kernels
acme_tileops/relu.py         holds a kernel
```

1. **Entry point**: `pyproject.toml` names the registering module in the group `tileops.backends`.
1. **Registration**: the module calls `register_kernels(op=..., package=..., load=...)` once per op. `load` imports the kernels when an op first asks the package for them.
1. **Kernel**: a class that inherits `tileops.authoring.Kernel` and the interface it implements.

Kernels import from `tileops.backend`, `tileops.authoring` and `tileops.contracts`. [stability.md](stability.md) lists how each may change between releases.

## From an op to a kernel

1. **Find the interface.** `tileops.contracts.<family>` holds one interface for each place an op calls a kernel. `RMSNormFwdOp` calls `tileops.contracts.norm.RMSNormFwdInterface`, and the op class lists its interfaces in `interfaces`.
1. **Read the call spec.** The interface's `request` records one call: its sizes, dtype and device. The interface's `forward` states the tensors a kernel takes and returns.
1. **State the limits.** `devices` and `supported_archs` say where the kernel runs. `refusal(call)` returns the reason the kernel declines a call, or `None` when it serves it. A call the package declines goes to the default package, and raises an error when that package declines it too.
1. **Write `forward`.** `program(build)` compiles the program on the first launch and keeps it. A kernel written without TileLang compiles and launches its own way.
1. **Order the kernels.** When two kernels of the package serve one call, `preferred_over` or `general` picks the one that runs; otherwise the call raises an error.

`autotune_configs` lists a kernel's tuning candidates, and `Op.request_tune()` measures them and keeps the fastest.

## Use it

```python
from tileops.elementwise import ReLUFwdOp

op = ReLUFwdOp(target="acme-cuda")
op(x)
op.serving_packages()  # {"acme-cuda"}
```

`set_default_target("acme-cuda")` applies to every op that names no target and has yet to be called. `serving_packages()` returns the packages whose kernels the op has built.

## Validate it

```bash
pip install 'tileops[validation]'
pip install --no-deps cupti-python==13.2.0
python -m tileops.validation --target acme-cuda
```

Timing reads CUPTI through `cupti-python`. Install it with `--no-deps`: its dependencies can replace the CUDA bindings that torch resolved.

The command runs the workloads of every op the package registers. It checks each result against the op's reference within the op's tolerance, then times it, so a new kernel needs no test file of its own. `--op <name>` selects one op, `--verify-only` skips timing, and `--help` lists the other options; pytest receives the options the command leaves unlisted.

Each case reports its result, its checked outputs, the packages whose kernels it built and its device time. A case passes when:

- its outputs match the reference within the tolerance, with at least one output checked;
- every kernel the op built, including one that prepares an input such as `GEMMW4A8FwdOp.repack`, belongs to the package.

The command exits with an error when a case fails or when it selects no case.

The workloads are model scenarios, so a dtype that no manifest row of the op names, strided inputs, CUDA Graph capture and replay, and the configuration tuning reaches lie outside them. A package that supports them tests them in its own suite.

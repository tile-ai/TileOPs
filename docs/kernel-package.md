# Writing a Kernel Package

A kernel package serves TileOPs' ops with kernels of its own. It lives in its own repository, and TileOPs needs no change to use it. [`tests/example_kernel_package/`](../tests/example_kernel_package/) is a complete one; CI installs it from outside this repository and validates it.

## Files

```
pyproject.toml               the entry point
acme_tileops/__init__.py     what the package registers
acme_tileops/relu.py         a kernel
```

1. **Entry point**: `pyproject.toml` names the registering module in the group `tileops.backends`.
1. **Registration**: the module calls `register_kernels(op=..., package=..., load=...)` once per op. `load` imports the kernels, so that importing TileOPs does not.
1. **Kernel**: a class that inherits `tileops.authoring.Kernel` and the interface it implements.

The kernels need only `tileops.backend`, `tileops.authoring` and `tileops.contracts`. [stability.md](stability.md) lists the public modules and how they may change; `tileops.contracts` may change in a minor release.

## From an op to a kernel

1. **Find the interface.** `tileops.contracts.<family>` holds the kernel interfaces of a family, one for each place an op calls a kernel: `RMSNormFwdOp` calls `tileops.contracts.norm.RMSNormFwdInterface`. The `interfaces` attribute of the op class lists them by name.
1. **Read the call spec.** The interface's `request` is the record of one call: its sizes, its dtype, the device. `forward` of the interface states the tensors a kernel takes and returns.
1. **State the limits.** `devices` and `supported_archs` say where the kernel runs. `refusal(call)` returns why the kernel does not serve a call, or `None`. A call no kernel of the package serves runs the default package.
1. **Write `forward`.** `program(build)` compiles on the first launch and keeps the program. A kernel that does not use TileLang compiles and launches as it likes.
1. **Order the kernels.** Where two kernels of the package serve one call, `preferred_over` or `general` says which one runs. Two that do not say so are an error.

To tune a kernel, set `autotune_configs`; `Op.request_tune()` then measures them and keeps the fastest.

## Use it

```python
from tileops.elementwise import ReLUFwdOp

op = ReLUFwdOp(target="acme-cuda")
op(x)
op.serving_packages()  # {"acme-cuda"}
```

`set_default_target("acme-cuda")` names the package for every op. `serving_packages()` returns the packages whose kernels the op built; `nvidia-h200` among them means that the default package served a call.

## Validate it

```bash
pip install 'tileops[validation]'
python -m tileops.validation --target acme-cuda
```

The command runs the workloads of every op the package registers, checks each result against the op's reference within the op's tolerance, and then times it. A new kernel needs no test file.

| Option            | Effect                                                                                   |
| ----------------- | ---------------------------------------------------------------------------------------- |
| `--op <name>`     | Validates this op instead; may repeat. Names an op that calls other ops, too.            |
| `--verify-only`   | Checks the results and times nothing. Works on a device that cannot be timed.            |
| `--device <type>` | Where the tensors go, `cuda` by default.                                                 |
| `-k`, `-x`, ...   | Any other option goes to pytest. `--junit-xml=<file>` writes the measurements to a file. |

Each case is listed with the result, whether its outputs were checked, the packages that ran it and its device time. A case passes only if:

- the outputs match the reference within the tolerance, and at least one output was checked;
- every kernel that ran belongs to the package, including one that prepares an input, such as `GEMMW4A8FwdOp.repack`.

The command exits with an error when a case does not pass, and when no case was selected.

A passing run does not cover strided inputs, CUDA Graph capture and replay, or whether tuning reaches the intended configuration. A package tests those itself where it supports them.

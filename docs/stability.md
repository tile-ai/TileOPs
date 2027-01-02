# API Stability

## Public modules

| Module                       | What it holds                                                                                                    |
| ---------------------------- | ---------------------------------------------------------------------------------------------------------------- |
| `tileops`                    | The family modules, `Op`, and the backend names it re-exports.                                                   |
| `tileops.<family>`           | The ops of one family, and the value types their constructors take (for example `tileops.moe.MaskedLayoutSpec`). |
| `tileops.backend`            | Selection and registration of whole-op targets and kernel packages.                                              |
| `tileops.contracts.<family>` | What a kernel package implements: the kernel interfaces of one family and the call specs they take.              |
| `tileops.authoring`          | The bases and call types of ops and kernels written outside TileOPs.                                             |
| `tileops.manifest`           | The names in its `__all__`, the `tileops.manifest.primitives` module, and the spec format.                       |
| `tileops.validation.api`     | The cases of an op, and the runner that checks and times an op on one.                                           |
| `tileops.trace`              | The in-kernel timeline tracer.                                                                                   |
| `tileops.models.<model>`     | One model and its config.                                                                                        |

A name is public when it is listed in the `__all__` of a public module, and so are the members TileOPs defines on it.
Every module, function, class, attribute or method whose name starts with an underscore is internal.
Internal names change in any release without notice.

The options and the exit status of `python -m tileops.validation` are public too.

A concrete op such as `tileops.elementwise.HardtanhFwdOp` is public to construct and call, not to subclass.

## Compatibility

- Every release keeps the public names, signatures, parameter defaults, return structures and documented behavior, except for a break.
- A break waits for a minor release before 1.0, and for a major release from 1.0. The release notes name every break.
- `tileops` and `tileops-nvidia-h200` are released together and require each other at the same version, because the kernels read internal names of the core.

CI compares every pull request with the latest release, and fails on a break missing from [`scripts/ci/api_compat_allow.txt`](../scripts/ci/api_compat_allow.txt). The pull request names a break CI cannot see, such as a change to the spec format.

## Support scope

A call is supported under these conditions:

- An op instance is used by one thread and one CUDA stream at a time.
- A CUDA graph replay of an instance does not overlap that instance's eager calls.
- A compiled callable (`torch.compile` output) does not outlive the op instance it calls.
- An input the call does not write is contiguous, unless the op documents otherwise.
- A `Bwd` op is called directly; it does not plug into `torch.autograd`.
- CUDA Graph capture is supported for the ops [`check_cuda_graph_coverage.py`](../scripts/ci/check_cuda_graph_coverage.py) lists, on the calls their `cuda_graph` tests make ([CUDA Graph validation](development.md#cuda-graph-validation)).

## Caching and logging

- Compiled kernels and tuning results are cached on disk under `TILELANG_CACHE_DIR`, by default `~/.tilelang/cache`, and reused across processes.
- Tuning progress goes through the `logging` module, under the `tilelang` logger, for the application to route; nothing is printed to stdout or written to the working directory.
- A tuning candidate that fails to compile or run is skipped; running out of device memory or an error in the calling code stops the tuning.

## Writing an op outside TileOPs

A new op subclasses `tileops.authoring.Op`. It provides its spec as the class attribute `spec`, in the schema of a manifest entry ([manifest.md](design/manifest.md)), its kernels in `kernel_types`, and the places it calls one in `interfaces`. Its `__init__` assigns the spec's parameters, then calls `super().__init__(target=target)`. Its `forward` gets each kernel from `kernel_for(interface, call)`. The op is then called like a built-in one.

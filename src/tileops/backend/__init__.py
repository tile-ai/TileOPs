"""The backend protocol: everything a backend distribution needs, and nothing else.

A *target* is the name a backend gives its own set of kernels. A backend joins TileOPs with
four names and one entry point::

    from tileops.backend import TensorSpec, register_detector, register_kernel_builder
    from acme_tileops._kernels import AcmeRMSNorm

    register_detector(target="acme", detect=lambda device: device.type == "acme")

    def build_rms_norm(x: TensorSpec, weight: TensorSpec | None, *, normalized_shape, eps):
        return AcmeRMSNorm(normalized_shape, eps, x.dtype)

    register_kernel_builder(op="RMSNormFwdOp", target="acme", build_kernel=build_rms_norm)

and, in its pyproject::

    [project.entry-points."tileops.backends"]
    acme = "tileops_acme"

A target serves the whole op. ``build_kernel`` takes one positional description per
``signature.inputs`` entry in that order, a ``kw_only`` one included: a ``TensorSpec`` for a
tensor, a tuple of them for a tensor sequence, the Python type of a call-time scalar, and
``None`` for an input holding None. The construction params follow under
``signature.params`` names. The kernel it returns is called with the call's arguments in
the same order, plus a caller-supplied output buffer such as ``out`` by keyword. Every
tensor is on one device, every input the call does not write is contiguous, and the call
meets the input dtypes and shape rules the manifest states.

Choosing among its own kernels, constructing, caching and compiling all happen inside it, so
nothing here names a kernel class, a specialization axis, a priority or a fallback: this layer
picks a target, the target picks a kernel.

The op layer reads three facts of the call's device for selection, the fields of
``DeviceFacts``: ``arch``, ``sm_count`` and ``smem_budget``. TileOPs reads CUDA's, with
``arch`` as ``major * 10 + minor``; a backend for another device type registers its own with
``register_device_facts`` and states how its ``arch`` is encoded. Without it a device
reports none, and an implementation declaring ``supported_archs`` is never available there.
The build and tuning run with the call's device current, through ``torch.accelerator``, for
a device of the process's accelerator type.

The kernel ``build_kernel`` returns may define two members an in-tree ``Kernel`` has:

- ``request_tune()``: called while the op is in tuned mode, with the kernel's device
  current. Every ``Op.request_tune()`` calls it on the kernels built so far, once per device
  a kernel was built for; a kernel built later receives it before its first call. It is
  idempotent per device. A tuning it defers to a launch completes before any CUDA graph
  capture. What it raises is the error of the call that built the kernel, or of
  ``Op.request_tune()``. A kernel without it makes a tuning request warn.
- ``config``: a non-empty dict. ``Op.kernel_config()`` reports it where the op holds no
  non-empty config of its own.

A *kernel package* provides kernels for the kernel interfaces of an op instead of serving
the op whole::

    def layer_norm_kernels():
        from acme_tileops.layer_norm import AcmeLayerNorm

        return {"acme_layer_norm": AcmeLayerNorm}

    register_kernels(op="LayerNormFwdOp", package="acme-cuda", load=layer_norm_kernels)

Each class inherits ``tileops.authoring.Kernel`` and the kernel interface it implements. Its
module declares the same entry point. ``target="acme-cuda"`` or
``set_default_target("acme-cuda")`` asks this package first and the default one,
``nvidia-h200``, for every call it does not serve. With neither, an op runs the default one
alone, whatever is installed.

Depends on torch only — importing this does not import tilelang.

``DeviceFacts`` and ``TensorSpec`` are constructed by keyword only, and a field added to
either in a later release comes with a default.

Every name a backend uses is exported here; the submodules are internal.
"""

from tileops.backend._dispatch import (
    default_target,
    load_failures,
    registered_targets,
    set_default_target,
)
from tileops.backend._errors import (
    AmbiguousTargetError,
    BackendError,
    OpNotAvailableError,
    OpNotServedError,
    UnknownTargetError,
)
from tileops.backend._protocol import (
    BUILTIN,
    BuildKernel,
    DeviceFacts,
    KernelResult,
    LoadKernels,
    ReadDeviceFacts,
    Target,
    TensorSpec,
)
from tileops.backend._registry import (
    register_detector,
    register_device_facts,
    register_kernel_builder,
    register_kernels,
)

__all__ = [
    "BUILTIN",
    "AmbiguousTargetError",
    "BackendError",
    "BuildKernel",
    "DeviceFacts",
    "KernelResult",
    "LoadKernels",
    "OpNotAvailableError",
    "OpNotServedError",
    "ReadDeviceFacts",
    "Target",
    "TensorSpec",
    "UnknownTargetError",
    "default_target",
    "load_failures",
    "register_detector",
    "register_device_facts",
    "register_kernel_builder",
    "register_kernels",
    "registered_targets",
    "set_default_target",
]

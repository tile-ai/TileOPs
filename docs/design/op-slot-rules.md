# Op Slot Rules

How to write an op: the rule for each part of an op file that inherits `Op` directly, when ops share
a base, and how ops and kernels are named. The reasons are in [ops-design.md](ops-design.md), and the
entry each op follows is described in [manifest.md](manifest.md).

## Module and class

- **Module docstring.** A one-line summary, then an optional `Provides:` block with one
  `<ClassName>: <one-line semantics>` per concrete op. It names no tile size or kernel internal.
- **`__all__`.** Lists the module's public op classes and no kernel class.
- **Export.** The op is exported from its public module `tileops.<family>`.
- **Class docstring.** A one-sentence summary, then what a caller acts on: the semantics and any
  deviation from the reference. An `Example:` block is optional. Constructor parameters are
  documented in the `__init__` docstring and tensor inputs in the `forward` docstring, so the class
  docstring has no `Args:` block.
- An op that writes an input other than `out` says "in place" in the first line.
- An op with a `validate_inputs` parameter states what a violated content obligation causes when the
  check is off.

## Construction

- **Signature.** `__init__` takes the manifest's `signature.params`, then the execution-policy
  parameters of [manifest.md table 6](manifest.md#t-policy) as keyword-only, `target` first.
- **Body.** It assigns each manifest parameter to `self.<name>`, then calls
  `super().__init__(target=target)`, which checks them. Derived attributes and sub-ops follow. It
  builds no kernel.
- **`interfaces`.** Maps each place the op calls a kernel to its kernel interface. An op of TileOPs
  names no kernel class: its kernels come from the default package's registry, keyed by op and
  dispatch key. An op defined outside TileOPs assigns `kernel_types` itself.

## `forward`

- **Signature.** `forward` takes the call-time inputs of the manifest entry, and `out` where the
  entry declares it. Execution parameters defined in code may follow. A single output is returned
  as the tensor itself, or `None` where it is nullable and absent; other return structures follow
  [manifest.md § Effects](manifest.md#effects).
- **Body.** The generated checks have already run. The body, in order:
  1. normalizes parameter-dependent axes with the manifest's axis rule;
  1. makes contiguous each input the kernel needs contiguous; a write to a caller's tensor still
     reaches that tensor;
  1. calls `self.kernel_for(<interface>, <spec function>)`, on every call;
  1. calls what it returned with exactly the parameters the interface's `forward` declares, in that
     order, `None` standing for an absent optional buffer.
- The spec function builds the call spec and reads no tensor contents.
- The op states no device requirement. Rank reduction, padding and their inverses belong to the
  kernel's call wrapper.
- The op file defines no signature check, `_infer_output_shapes` or `eval_roofline`: they are
  generated from the manifest entry.

## Family Bases

- A new op inherits `Op` directly. A family base is extracted when several ops share one `forward()`
  control flow and their differences fit class variables or hooks.
- Ops that share math but differ in flow keep separate `forward()` methods. A base that would need a
  branch per op is not extracted.
- A base declares and documents the variables and hooks its ops share. Adding one updates every op
  of the family. Moving ops onto a base leaves their tests unchanged.

## Naming Conventions

| Name             | Form                                     | Example                      |
| ---------------- | ---------------------------------------- | ---------------------------- |
| Op class         | `{PascalCaseName}{Direction}Op`          | `RMSNormFwdOp`               |
| Kernel interface | `{PascalCaseName}{Direction}Interface`   | `BatchNormTrainFwdInterface` |
| Kernel class     | `{PascalCaseName}Kernel`                 | `BatchNormBwdSplitKernel`    |
| Dispatch key     | `snake_case`, independent of class names | `layer_norm_held`            |
| Builder function | `snake_case`                             |                              |
| File             | lowercase with underscores               | `rms_norm.py`                |

- `Direction` is `Fwd` or `Bwd` and is mandatory. Variant words precede it.
- A kernel class names its algorithm and variant. Its interface carries the direction, so the class
  needs no direction suffix.
- A kernel interface lives beside its call spec in `tileops.contracts.<family>`, which imports no
  kernel module and no TileLang.
- An abbreviation is fully uppercase in a class name and fully lowercase in a file name
  ([code-style.md](../code-style.md)). Norm names never contract: `rms_norm`, not `rmsnorm`.

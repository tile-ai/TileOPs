# Op Slot Rules

The rule for each slot of an op file that inherits `Op` directly. The decisions behind the rules are
in [ops-design.md](./ops-design.md) and [ops-design-reference.md](./ops-design-reference.md).

### Slot S1: <a id="slot-s1"></a> Module docstring

- **Rule.** The file opens with a docstring: a one-line module summary, then an optional
  `Provides:` block listing `<ClassName>: <one-line semantics>` per concrete op. The semantics
  follow the manifest `ref_api` and `signature`.
- The docstring names no tile size or kernel internal.

### Slot S5: <a id="slot-s5"></a> `__all__`

- **Rule.** `__all__` lists the module's public op classes and no kernel class.

### Slot S6: <a id="slot-s6"></a> Class name

- **Rule.** The class name follows
  [Naming Conventions](./ops-design-reference.md#naming-conventions), and the manifest entry key
  is the class name ([manifest.md § Top-Level Fields](./manifest.md#top-level-fields)).

### Slot S7: <a id="slot-s7"></a> Class docstring

- **Rule.** A one-sentence summary, then what a caller acts on: the semantics and any deviation
  from the reference. An `Example:` block is optional.
- The class docstring has no `Args:` block. Constructor parameters are documented in the
  `__init__` docstring, and tensor inputs in the `forward` docstring.
- An op that writes an input other than `out` says "in place" in the first line.
- An op with a `validate_inputs` parameter states what a violated content obligation causes when
  the check is off.

### Slot S12: <a id="slot-s12"></a> `__init__` signature

- **Rule.** `__init__` takes `signature.params` as
  [manifest.md § Parameters](./manifest.md#parameters) states. The execution-policy parameters of
  [manifest.md table 7](./manifest.md#t-policy) follow as keyword-only: `target` first, then the
  op's injected implementation objects and launch-policy parameters.

### Slot S13: <a id="slot-s13"></a> `__init__` body

- **Rule.** Assign each manifest parameter to `self.<name>`, then call
  `super().__init__(target=target)`, which checks them. Derived attributes and sub-ops follow.
- The constructor builds no kernel and holds no kernel cache: `forward` fetches kernels through
  `kernel_for` ([Kernel caching](./ops-design.md#kernel-caching-and-enumeration)).

### Slot S14: <a id="slot-s14"></a> `interfaces` and the kernel registry

- **Rule.** `interfaces` maps each place the op calls a kernel to its kernel interface. The op
  names no kernel class.
- An op of TileOPs reads its kernels from the default kernel package's registry, keyed by op and
  dispatch key. The manifest lists no kernels.
- An op defined outside TileOPs assigns `kernel_types` itself.

### Slot S15: <a id="slot-s15"></a> `forward` signature

- **Rule.** `forward` takes the call-time inputs as
  [manifest.md § Argument Types](./manifest.md#argument-types) states, with `out` where
  [manifest.md § Effects](./manifest.md#effects) declares it. Code-defined execution parameters
  may follow. A single output is returned as the tensor itself, or `None` where it is nullable and absent;
  other return structures follow
  [Effects](./manifest.md#effects).

### Slot S16: <a id="slot-s16"></a> `forward` body

- **Rule.** The generated checks run before the body. The body, in order:
  1. normalizes parameter-dependent axes with the manifest's axis rule;
  1. makes contiguous each input the kernel needs contiguous, and passes a written input as is;
  1. calls `self.kernel_for(<interface>, <spec function>)` on every call;
  1. calls what it returned with exactly the parameters the interface's `forward` declares, in
     that order, `None` standing for an absent optional buffer.
- The spec function builds the call spec and reads no tensor contents.
- The op states no device requirement and does not reshape for a kernel. Rank reduction, padding
  and their inverses belong to the kernel's call wrapper.

### Slot S17: <a id="slot-s17"></a> Generated methods

- **Rule.** The op file defines no `_infer_output_shapes`, signature check or `eval_roofline`.
  They are generated from the manifest entry
  ([manifest.md § Call Semantics](./manifest.md#call-semantics),
  [roofline.md § Op Codegen](./roofline.md#44-op-codegen)).

### Slot S20: <a id="slot-s20"></a> Package registration

- **Rule.** The op is exported from its public module `tileops.<family>` and listed in its
  `__all__`, as [manifest.md § Top-Level Fields](./manifest.md#top-level-fields) states for
  `family`.

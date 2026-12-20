# Op Interface Design — Reference

The contracts beside [ops-design.md](ops-design.md): what the base classes guarantee, family bases, naming, and what the generated code offers other readers. Per-slot rules are in [op-slot-rules.md](op-slot-rules.md); each member's own contract is in its docstring.

## Base Classes

`Op` ([`op_base.py`](../../src/tileops/_ops/op_base.py)) and `Kernel` ([`kernel_base.py`](../../src/tileops/_kernels/kernel_base.py)) state each member's contract in its docstring; [ops-design.md](ops-design.md) states the decisions behind the call protocol, kernel selection and caching. A kernel also holds to these:

- A kernel publishes its configuration in generations. Assigning `config` publishes one, and a tuning publishes its result only once it succeeds. `forward` launches only programs from `program(build, *facts)`, and one launch reads one generation. Why: a launch never mixes two configurations.
- A config field left `None` is resolved per launch by the program builder; a stated value overrides it. Why: some best values depend on a launch fact, such as the row count.
- A tuning publishes one configuration for the whole kernel. Why: tuning per launch fact costs more than it gains.
- A requested tuning that raises leaves tuned mode, and a build that raises puts back the kernel handle it found. Why: a failure must not decide a later request or launch.
- CUDA autotuning and benchmarks rank by the same metric, median device-busy time, and flush L2 the same way before each timed call. Why: tuning selects what performs best under the reported metric and cache state.
- A candidate config key names a parameter of the builder being tuned. Why: TileLang binds candidates by parameter name.
- A kernel whose integer tensor inputs decide how much work it runs supplies them through `autotune_supply_prog`; one whose integer inputs are data or masks sets `autotune_accepts_random_int_inputs = True`. Tuning refuses a kernel that does neither. Why: TileLang fills an unsupplied integer tensor with small random values, so every candidate would time a collapsed kernel.

## Family Bases

- An L2 base declares the protocol variables and hooks its family's ops share, such as the reduction family's `_op_kind`; their values follow the family's kernel dispatch convention, so the scaffold emits none, and the base documents them. Adding one updates the base and every op of the family.
- A restriction on the accepted domain is a refinement of the signature, never a hook. A hook that compensates for what a kernel cannot do belongs to that kernel: the op hands over the tensor its manifest declares.
- A new op inherits `Op` directly. A family base is extracted when several ops share one `forward()` control flow, the shared code is substantial, and per-op differences fit class variables or hooks; not for one op, nor for ops that share math but differ in flow, nor where a base would need branches per op. Moving ops onto a base leaves their tests unchanged.

## Naming Conventions

- **Op class:** `{PascalCaseName}{Direction}Op`. `Direction` ∈ {`Fwd`, `Bwd`}, mandatory. Manifest key must equal `cls.__name__`. Abbreviation casing: `RMSNormFwdOp`, `SSDRecurrentFwdOp` — fully uppercase per [code-style.md](../code-style.md). Slot [S6](op-slot-rules.md#slot-s6).
- **Kernel class:** `{PascalCaseName}Kernel`, naming the algorithm and its variant, e.g. `BatchNormBwdSplitKernel`. No direction suffix is required: the interface it inherits carries the direction.
- **Kernel interface:** `{PascalCaseName}{Direction}Interface`, beside the call spec it names: in the family's `call_spec.py`, or in the kernel module of a family with one kernel file. Same direction-suffix rule as the op class: variant words precede the direction, e.g. `BatchNormTrainFwdInterface`. Its `request` names the frozen `CallSpec` subclass; its abstract `forward` states the tensors handed and the value returned.
- **`kernel_types` keys:** `snake_case`, decoupled from Kernel class names. Values must match the Kernel `cls.__name__`. The table does not describe dispatch strategy. Slot [S14](op-slot-rules.md#slot-s14).
- **Builder functions:** `snake_case`, e.g. `def _rms_norm_kernel(M, N, ...): ...`.
- **Filenames:** all-lowercase with underscores. Multi-word abbreviations stay fully lowercase (`rms_norm.py`, `ssd_decode.py`; never `RMSNorm.py` or `Ssd_decode.py`). Norm-related names never contract (`rms_norm`, not `rmsnorm`).

## Generated Code

The manifest ([`src/tileops/manifest/`](../../src/tileops/manifest/)) is the sole source of the call checks, dtype validation, shape inference and the fake; roofline codegen is defined in [roofline.md](roofline.md), and what the validator holds the code to in [manifest.md § Validation](manifest.md#validation).

A reader that runs no op, such as the validator or a graph compiler, calls `_infer_output_shapes` with concrete shape tuples, and the input dtypes (keyword `dtypes`) where an output shape reads a dtype index, without constructing tensors. Roofline readers use the interfaces in [roofline.md](roofline.md).

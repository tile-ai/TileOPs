# Op Interface Design

The decisions behind an op's interface: what an op is, how a call finds its kernel, what a call
guarantees, and how an op compiles. How to write an op is in [op-slot-rules.md](op-slot-rules.md).

## Concepts

An operator has an **Op** and the **Kernels** it calls. The Op runs on the host: it checks the call, selects kernels and assembles outputs. A Kernel computes on the device: it owns the TileLang program, its tile configuration, its compilation and its launch. A Kernel's tile strategy changes independently of its Op. A composite op delegates to sub-ops and may have no kernel of its own.

### Execution timing

**Construction takes only what the tensors do not carry.** That is the manifest's `signature.params` and the execution-policy parameters of [manifest.md table 6](manifest.md#t-policy). Shapes and dtypes are read from the tensors on every call. Why: a fact stated twice lets an instance disagree with the tensors it is handed.

**Kernels are built on the first call that needs them.** What a kernel is compiled for travels in the call spec, and the kernel decides which facts make another build necessary.

### Variants

- A different input schema, output schema or math is a separate class. Why: the manifest fixes an op's outputs.
- A semantic mode of one computation with the same schemas is a construction parameter.
- An argument that is a scalar in one form and a tensor in another is one argument of a union type, and the member it holds may select the kernel.

### Admission

A public op is one of three kinds. Any other op is folded into another op or removed. Why: every public op is an API kept across releases, with its own tests, benchmarks and docs.

| Kind            | Admitted when                                                                                                                                                                                   |
| --------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Basic op        | It is an independent op every operator library provides: elementwise, reduction, scan, pool, conv, fft, norm, and quantization or dequantization at each granularity. It needs no model caller. |
| Hot-path op     | It names a real model whose hot path calls it, and matches or beats the best existing kernel on that model's shapes.                                                                            |
| Independent API | It follows an external public API, and no other public op covers the same semantics.                                                                                                            |

An op only one composite calls stays public while it owns a traced node of that composite.

### Shared semantics

- **Softmax scale.** A softmax-attention op that takes a scale takes `sm_scale: float | None = None`; `None` is the query-key head dimension `** -0.5`, and the manifest requires `0 < sm_scale < inf`.
- **Rows without a key.** An attention row that sees no key has `o = 0` and `lse = -inf`, unless the op's manifest entry rules such rows out.
- **Backward pairing.** A `Bwd` op accepts what its forward returns in the modes that feed a backward. The `Bwd` docstring names that forward and any of its modes whose results a backward cannot use.
- **Reference defaults.** A default follows the entry's `ref_api`; the manifest comments a default the reference does not have.

## Kernels

### Interfaces and implementations

**A kernel interface is a place an op calls a kernel.** Its class publishes the call contract: the call spec, the tensors handed over, what returns, and what `entry_for(call)` owes. An op opens another interface only where the semantics or that contract changes. Why: a backend implements an interface from the contract alone.

**An implementation is a kernel class that inherits an interface.** It is one complete algorithm. Tile sizes, split counts and fusion among fixed stages are its plan; a change of decomposition or data flow is another implementation. Why: it is the unit a backend replaces and selection chooses.

**A call spec holds the immutable facts of one call.** A construction parameter that decides which implementation serves the call is one of them. Tuning, priority and device facts such as `arch` or `sm_count` take no part in its equality. Why: equal call specs denote one call, so one resolved entry serves every recurrence.

### Kernel selection

Selection takes three steps:

1. **Availability.** An implementation is available where its `devices` and `supported_archs` allow. One that declares `supported_archs` runs on one device type.
1. **Service.** `refusal(call)` returns `None` for a call the implementation serves, and otherwise names the limit it hits. An override that narrows a base class keeps the base's limits.
1. **Precedence.** `general` ranks below every other implementation, and `preferred_over` names those one wins over, transitively and without cycles. Several winners are an error. Why: a declared relation composes implementations unaware of each other, where order or a numeric priority cannot.

An implementation that declares nothing runs on CUDA devices of every architecture, serves every call and has no precedence.

**Each implementation answers for its own limits.** The op checks none of them, and the signature holds only what the algorithm requires ([manifest.md § Refinements](manifest.md#refinements)).

**A device type's facts come from one reader.** TileOPs reads CUDA's, a backend registers the reader of another device type, and an unregistered type reports none. Why: selection, construction checks and builds must read the same facts.

**Construction reads no device property.** A device that cannot run the op is refused when a kernel is first selected, built or called. Why: the tensors arrive later, perhaps on a device the process has not touched.

### Kernel packages

**A kernel package registers, per op, a function that returns its kernels by key.** The built-in kernels are the default package. A call asks the package `target=` names first, and the default one for what that package does not serve. Precedence holds within one package, and a package other than the default takes no call unless named. Why: a package is written without knowing another's keys, and installing one must not change which kernel runs.

[kernel-package.md](../kernel-package.md) is the guide to writing one.

### Caching

**The `Op` base owns get-or-build.** An op reaches a kernel only through `kernel_for`, on every call, and keeps no cache. The implementation's `entry_for` names what makes two builds one entry.

**An entry is the unit built once.** Kernels that must be built together come from one factory as one immutable entry; kernels keyed independently are separate interfaces. What an op remembers about dispatch is bounded separately, so changing calls cannot grow it without limit.

**Builds are shared only between compatible targets.** The cache key includes the device type and the device facts the build depends on.

**Sub-ops follow the same rule.** A composite declares the sub-op classes it may hold in `delegate_types` and holds each through `delegate_for`.

### Tuning

- `request_tune()`, called on a constructed op, is the one way into tuned mode. No constructor takes a tuning flag.
- A config field left `None` is resolved per launch, and a stated value overrides it. Why: some best values depend on a launch fact, such as the row count.
- A tuning publishes one configuration for the whole kernel, which replaces the programs compiled under the previous one. One launch reads one configuration. A kernel may keep its default for launches the tuned configuration does not fit.
- CUDA tuning ranks candidates by median device-busy time and flushes L2 before each timed call, as benchmarks do. Why: tuning must select what performs best under the reported metric.
- Tuning refuses a kernel whose integer tensor inputs TileLang would fill with random values, unless the kernel supplies them or declares random values safe.

## Targets

**A target replaces the whole op.** A target that registers a builder for an op serves every call of it with the tensors its builder was described with, and the op's own body does not run.

**The op layer guarantees a target a checked call and nothing more.** The generated checks run first, so the call meets the signature, tensors are aligned, written tensors overlap only what the entry allows, and every input the call does not write is contiguous. Every tensor is on the call device except those declaring `device: cpu`.

**The call device is decided once.** The generated check places the call; selection reads that device's facts, and builds and tuning run with it current. Why: a build may compile or allocate for the current device.

**A composite needs no builder.** When the target registers none for it, the op runs its composition, and each sub-op, given the composite's `target`, settles on a target itself.

## Call protocol

**Every eager call that runs an implementation goes through one executor.** No op opts in or out. Why: a second executor for repeated calls is a second copy of the checks, effects and recording, and the copies drift.

**A plan reuses decisions, never observations.**

- *Reused* while the specialization is unchanged: the checked facts, the effect branch, the output descriptors, and the call specs `forward` builds from them. A plan holds no tensor of any call.
- *Read on every call:* the dispatcher state, the specialization, call-time scalar values, storage relationships, enabled content checks, caller buffers, alignment, tensors and stream.

Why: a decision held past what it depends on answers wrong once that changes.

**Every call is checked before an implementation runs.** Besides the signature:

- Every tensor an implementation receives starts on a 16-byte boundary. Why: TMA descriptors and 16-byte vector loads fault on a misaligned base.
- Written tensors satisfy the overlap rule of [manifest.md § Effects](manifest.md#effects). Why: a kernel that tiles, gathers, scatters or reduces reads while it writes.

**Every call checks what it returned:** the structure, each output's shape, dtype, device and layout, the identities of `out` and written inputs, and the storage fresh outputs own. A check is skipped only where the executor constructed the checked value itself. Numerical correctness belongs to tests ([testing.md](testing.md#shared-correctness-contract)).

## Compile Dispatch Boundary

How an op compiles under `torch.compile(fullgraph=True)` while it resolves kernels at call time.

**A traced `forward` MUST NOT construct a `Kernel` or enter a TileLang builder.** Dynamo cannot trace TileLang's JIT. An eager warm-up before `torch.compile` only hides the miss and does not satisfy a cold call.

- **Which ops have a boundary.** Every op whose manifest entry has no `composition`. Each implemented one passes a cold `fullgraph=True` compile, and the registered compile tests cover exactly these ops. A composite has none: its sub-ops own their nodes.
- **One node.** A traced op is one graph node whichever kernel package or target serves it; the choice happens inside its operator.
- **Generated operators.** The operators come from the manifest entry, one `torch.library.custom_op` per effect branch, and their fake comes from the signature. No op writes registration code, so a schema cannot drift from its entry.
- **Failure before effect.** A method that composes several calls into one output checks and selects every part before it changes any state.
- **Forward only.** No operator carries an autograd formula. A caller that needs to backpropagate wires its own `torch.autograd.Function` around the forward and backward ops.

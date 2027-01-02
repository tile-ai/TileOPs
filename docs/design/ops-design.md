# Op Interface Design

The decisions an op's interface rests on, and the compile boundary the manifest entry gives an op. Per-slot rules are in [`op-slot-rules.md`](op-slot-rules.md).

## Concepts

An operator has an **Op** and the **Kernels** it calls. The Op is host-side: it checks the call, selects kernels and assembles outputs. A Kernel is device-side: it owns the TileLang program, the tile configuration and JIT compilation. A composite delegates to sub-ops and may build no kernel of its own. A Kernel's tile strategy changes independently of its Op.

### Execution timing

An op knows its `signature.params` at construction. Every index the call's tensors carry is solved per call.

**A shape the tensors carry arrives with the call.** Only `signature.params` belongs in `__init__`, plus the code-owned execution-policy parameters of [manifest.md table 6](manifest.md#t-policy). What the kernel is compiled for goes in the call spec, so a second shape builds a second kernel. Why: a dimension taken twice lets an instance disagree with the tensors it is handed.

**A dtype the inputs determine arrives with the call.** An op reads it from the input tensors in `forward()`. Why: the caller states the dtype once, and an op cannot be constructed in a state that disagrees with its tensors.

Kernel construction is deferred to the first `forward()`, keyed by every input that selects a specialization, dtype among them.

The generated signature check is the only dtype gate, and every eager call is held to it.

### Variants

**A different input schema, different math or a different output schema is a separate class.** Why: the manifest fixes an op's outputs. **A semantic mode of one computation with the same schemas is a construction parameter.** **An argument that is a scalar in one form and a tensor in another is one argument of a union type**, and the member it holds selects the kernel.

### Admission

**A public op is a basic op, a hot-path op or an independent API.**

| Kind            | Admitted when                                                                                                                                                                                   |
| --------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Basic op        | It is an independent op every operator library provides: elementwise, reduction, scan, pool, conv, fft, norm, and quantization or dequantization at each granularity. It needs no model caller. |
| Hot-path op     | A real model's hot path calls it, and it matches or beats the best existing kernel on that model's shapes.                                                                                      |
| Independent API | It follows an external public API, and no other public op covers the same semantics.                                                                                                            |

**Any other op is folded into another op or removed.** An op only one composite calls stays public while it owns a traced node of that composite. Why: every public op is an API kept across releases, with its own tests, benchmarks and docs.

**A new hot-path op names the model hot path it serves and shows that it matches or beats the best existing kernel there.**

### Shared semantics

- **Softmax scale.** A softmax-attention op that takes a scale takes `sm_scale: float | None = None`; `None` is the query-key head dimension `** -0.5`, and the manifest requires `0 < sm_scale < inf`.
- **Rows without a key.** An attention row that sees no key has `o = 0` and `lse = -inf`, unless the op's manifest entry rules such rows out.
- **Backward pairing.** A `Bwd` op accepts what its forward returns and every default its forward accepts; its docstring names the forward and the calls it does not feed.
- **Reference defaults.** A default follows the entry's `ref_api`; the manifest comments a default the reference does not have.

### Kernel selection

**Construction reads no device property.** Installing the kernel types resolves classes only; a device that cannot run the op is refused when a kernel is first selected, built or called. Why: the tensors arrive later, perhaps on a device the process has not touched.

**A kernel interface is a place an op calls a kernel.** Its class publishes the call contract: the call spec, the tensors handed, what returns, and what `entry_for(call)` owes. An op opens one only where semantics or that contract changes. Why: a backend implements an interface from the contract alone.

**An implementation is a kernel class that inherits an interface, registered under a key.** It is one complete algorithm; tile sizes, split counts and fusion among fixed stages are its plan, and a shape-selected change of decomposition or data flow is another implementation. Why: it is the unit a backend replaces and selection chooses.

**A call spec holds the immutable facts of one call.** Its equality covers no `tune`, priority or device fact, such as `arch` or `sm_count`; device facts are read from its device on a miss. A construction parameter that decides which implementation serves the call travels in the call spec, and every op installs all of its `kernel_types`. Why: equal call specs denote one call, so one resolved entry serves every recurrence.

**Availability filters before selection.** An implementation is available where its `devices` and `supported_archs` allow. Why: where a kernel runs is a fact of the implementation.

**A device type's facts come from one reader.** TileOPs reads CUDA's; a backend registers the reader of another device type, and an unregistered type reports none. A kernel reads device facts from its call spec, or from its build target where no call is at hand. An implementation declaring `supported_archs` runs on one device type. Why: selection, the construction check and builds read the same facts, and an architecture number compares only within one device type.

**`refusal(call)` states the calls an implementation serves.** It returns `None` for a call the implementation serves and names the limit it hits otherwise. An override that narrows a base class keeps the base's limits. An op checks no implementation's limits, and the signature holds only what the algorithm requires ([manifest.md § Refinements](manifest.md#refinements)). Why: each implementation answers for itself.

**Precedence picks among the available implementations that serve the call.** `general` is below every other, and `preferred_over` names the implementations one wins over, transitively and acyclically; several winners are an error, and with none the next package is asked. Why: a declared relation composes implementations unaware of each other, where order or numeric priority cannot.

**Build reuse is scoped to compatible targets.** Cache identity includes the device type and build-relevant device facts. Compilation and tuning use the intended device even when another device is current.

**A kernel is listed in its family's registry.** It states `refusal` where it does not serve every call, and `preferred_over` where it overlaps another non-general implementation. Undeclared, an implementation is available on the CUDA devices of every architecture, serves every call and has no precedence. Why: a single-implementation op only inherits its interface.

**A kernel package provides the kernels of kernel interfaces.** It registers a function per op that returns its kernels by key, and the built-in kernels are the default package. A call asks the package `target=` names first and the default one for what that package does not serve; `preferred_over` and `general` hold within one package. A package other than the default one takes no call unless named. Why: a package is written without knowing another's keys, and installing one must not change which kernel runs.

### Target boundary

**A target replaces the whole op.** A target that registers a builder for an op serves every call of it, and its kernel is called with the tensors its builder was described with. The op's own body is the in-tree implementation and does not run for a target.

**A test adds an implementation under a new key**, never over an existing one. Why: each key has one implementation, so what selects a key is declared in one place.

**The call device is decided once.** The generated check places the call. Selection reads that device's facts; the build and tuning run with it current, for a kernel package's entry and a target alike. Why: a build may compile or allocate for the current device, and the kernel is keyed by the device it was built for.

**The op layer guarantees a target the manifest, aligned call tensors and written tensors that overlap no tensor their entry does not list and none whose shape and strides show it overlapping itself, and nothing more.** The generated checks run before the target is called. Every tensor is on the call device except those declaring `device: cpu`, every input the call does not write is contiguous, and the call, a caller-supplied output buffer included, meets the signature.

**A traced op is one graph node whichever target serves it.** An op on the [compile boundary](#compile-dispatch-boundary) chooses between a kernel package and a target inside its operator.

**A composite needs no builder of its own.** An op that builds no kernel of its own runs its composition when the target registers no builder for it; each sub-op, given the composite's `target`, settles on a target itself.

### Kernel caching and enumeration

The `Op` base owns get-or-build. An op reaches a kernel only through `kernel_for`, on every call, and carries no cache of its own; the selected implementation's `entry_for` names what makes two builds one entry.

The entry is the unit built once. A specialization that must build several kernels together returns them as one immutable entry from one factory; kernels keyed independently of each other are separate interfaces. Dispatch memoization is bounded independently of build reuse. Why: repeated calls need one lookup, and changing call facts must not grow dispatch state without bound.

**Sub-ops follow the rule for kernels.** A composite declares the sub-op classes it may hold in `delegate_types` and holds every sub-op through `delegate_for`, so it never overrides `request_tune()`.

`request_tune()`, called on a constructed op, is the one way into tuned mode, and tuning acts on the entry. No op or kernel constructor takes a tuning flag.

### Call protocol

**Every eager call runs one executor.** The compile boundary runs it directly for a plain eager call and as its operator's eager body otherwise; an op without a boundary runs it from `__call__`. No op opts in or out. Why: a second executor for repeated calls is a second copy of the checks, effects and recording, and the copies drift.

**A decision is resolved once and held by the owner whose lifetime matches its dependencies.**

| Decision                                         | Owner             | Resolved again when          |
| ------------------------------------------------ | ----------------- | ---------------------------- |
| Checked facts, effect branch, output descriptors | Op plan           | The specialization changes   |
| Call specs `forward` builds                      | Op plan           | The specialization changes   |
| Compiled programs                                | Kernel generation | A configuration is published |
| Launch, output and trace properties of a program | Program           | The program is replaced      |

A specialization holds the facts reusable decisions depend on. A plan holds no tensor of any call. Why: a decision held past its dependencies answers wrong once one changes, and one held by a shorter-lived owner is resolved again for nothing.

**A plan reuses decisions, never observations.** Every call observes the dispatcher state and its specialization, and a call the dispatcher would do more for than run the body goes through the registered operator. Call-time scalar values, storage relationships, enabled content checks, caller buffers, alignment, tensors and stream are read from the call itself, and one launch runs on one generation.

**Every call checks what it returned.** The returned structure, each output's shape, dtype, device and layout, the identities of `out` and written inputs, and the storage fresh outputs own are checked on every call. A check is skipped only where the executor constructed the checked value itself. A previous success, a default kernel or a reused plan proves nothing about this call. Numerical correctness belongs to tests ([testing.md](testing.md#shared-correctness-contract)).

**Every call tensor an implementation receives starts on a 16-byte boundary.** Why: TMA descriptors and 16-byte vector loads fault on a misaligned base.

**Before any implementation runs, every call checks that a written tensor shares no byte with another call tensor outside its `overlaps`, and that no two of its elements share an address ([manifest.md § Effects](manifest.md#effects)).** Why: a kernel that tiles, gathers, scatters or reduces reads while it writes, so the overlaps an op tolerates are part of its contract, and a target honours the same ones.

**Effects follow the registered schema on either route.**

## Compile Dispatch Boundary

Contract for every op registered for `fullgraph=True` compilation while resolving kernels at call time.

**Invariant.** A dynamo-traced `forward` MUST NOT construct a `Kernel` or enter a TileLang builder. Kernel-cache misses run TileLang JIT machinery that dynamo cannot trace; an eager warm-up before `torch.compile` only hides the miss path and does not satisfy the cold-call contract.

**Decisions.**

- The manifest entry decides the boundary: an entry with no `composition` gives its class one. Every implemented op with a boundary passes a cold `fullgraph=True` compile, and the registered compile tests cover exactly these ops.
- The operators are generated from the manifest entry, one `torch.library.custom_op` per effect branch ([manifest.md § Effects](manifest.md#effects)), so no op writes registration code and a schema cannot drift from its entry. The operator's fake comes from the signature.
- The operator's name is derived from the family and the class; an op does not choose it.
- `forward` is the op's computation for every op, and a subclass writes nothing else to call it.
- A method that composes several calls into one output checks and selects every part before it changes any state, under compilation as in eager mode.
- The boundary covers forward-only compilation. No operator carries an autograd formula, so a backward op's operator refuses an input that tracks history; a caller that needs to backpropagate wires its own `torch.autograd.Function` around the forward and backward ops.
- A composite's sub-ops own their nodes, so the composite has no boundary; the invariant still applies to it.

## Further Reference

- [Slot Rules](op-slot-rules.md) — the rule per slot of an op file
- [Base Classes](ops-design-reference.md#base-classes) — what a kernel guarantees
- [Family Bases](ops-design-reference.md#family-bases) — when a family base is extracted
- [Naming Conventions](ops-design-reference.md#naming-conventions) — class / `kernel_types` key / builder function rules
- [manifest.md](manifest.md) — manifest entry structure, signature, workloads, call semantics
- [roofline.md](roofline.md) — roofline formula syntax, codegen, evaluator surface boundary

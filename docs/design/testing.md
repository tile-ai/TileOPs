# Testing and Benchmarking

Workloads define each op's inputs, reference and tolerance once ([layer-boundaries.md §Workloads layer](layer-boundaries.md#workloads-layer)). Every call a benchmark publishes comes from a manifest workload row.

## Tests

→ Boundary: [layer-boundaries.md §Test](layer-boundaries.md#test)

**Contract:** the ops are the external interface. A test guards what an op call promises for the inputs and parameters a caller can pass, tuned mode (`request_tune()`) included. A test of a kernel package's internals may construct and run a kernel directly; it establishes no promise of the op. A call-protocol test may publish a configuration on a kernel the op reached ([ops-design.md § Call protocol](ops-design.md#call-protocol)).

**Location:**

- [`tests/ops/`](../../tests/ops/): what an op promises whichever package serves it. It reaches the kernel through the op's dispatch, the only path a caller has.
- [`tests/kernels/`](../../tests/kernels/): only a shared mechanism no single kernel owns that a promise depends on, such as an autotune sweep helper.
- [`targets/nvidia/h200/tests/`](../../targets/nvidia/h200/tests/): what holds of that package's kernels alone — which of them serves a call, its tuning and its internals. Other tests import no kernel package.

**Reachability:**

- A test reaches a path with an input that dispatch sends there.
- A path no input reaches on any device is a dispatch defect: dispatch is fixed, or the code is removed.
- A stand-in implementation a test adds with `add_kernel` tests selection only.
- A path another device selects is tested on that device; a test does not emulate a device.
- Cache-isolation tests may substitute device facts; this does not establish correctness on the substituted hardware.
- A test of such a path carries that architecture's marker and is skipped elsewhere. Its docstring names the hardware fact the path depends on, never a byte count or threshold of the current kernel unless the test is that kernel's own.
- A tuned-mode test of each op checks the result of the configuration tuning chose.
- An input inside the signature domain that every implementation refuses is a coverage gap. A test of each gap asserts that the op refuses it before building anything and names the reason.
- `check(runs=...)` takes only a compiled or wrapped form of the op; it refuses a kernel.

**Target:**

- A run defaults to `BUILTIN`, so an installed backend does not serve it. `--tileops-target=detect` restores device detection; `--tileops-target=<name>` selects a target.
- A test of target dispatch names its target or isolates the registry.
- An op contract test asserts nothing about the implementation that serves it — the kernel class, strategy or config chosen, or how a cache key folds a shape.
- A test that depends on the default package's kernels carries `in_tree_kernels`, which deselects it off the builtin target.
- The full `tests/ops` suite on a device other than CUDA runs under a `--tileops-target` naming a backend that serves the device; `cpu` with the builtin target is not a configuration of that suite.
- A test of an op or a call the run's target does not serve is reported unvalidated, neither a failure nor evidence, so a backend can run the suite before it serves every op. Any other error, an op-layer refusal included, fails the test.

**Device:**

- A test places its tensors, and checks availability, on the device the run names.
- A device query or control goes through `torch.accelerator` where it has an equivalent, so the test runs on any accelerator.
- Device exclusions state a concrete requirement and do not repeat restrictions already implied by architecture or implementation requirements. Accelerator capabilities do not themselves imply CUDA.
- A test that calls `torch.compile` requests `isolated_dynamo`, which skips where Inductor cannot compile for the run device.
- Backend-independent contracts are tested on a non-CUDA accelerator. Exclusion checks require evidence of the missing capability; unrelated failures provide none.
- Backend runs make excluded coverage visible. Infrastructure checks do not replace per-op numerical validation on the backend.

### Shared correctness contract

- Structural checks (shape, dtype, device) apply wherever a workload's reference does. A change of operator semantics changes the workload's declaration.
- An implementation that returns only some of the outputs carries a workload-defined partial declaration, which names what stays unchecked. Missing evidence yields no ratio.
- `ref_program` computes a float result at float32 or wider, never below the output's precision, and rounds once to the output dtype. It rounds an intermediate only where the op's contract stores or documents it. Integer, boolean and data-movement results are exact at their own dtype.
- A reference out of memory records no verification. A subject failure propagates.
- Framework self-tests call the shared verifier directly and impersonate no operator.
- A call-protocol test covers a cold call, a repeat, a changed dependency and a return to an earlier specialization, and fails when the step it guards is removed.

### Tolerance

The default bound is per output dtype, from `reference_tolerance(dtype)`.

- Non-floating outputs compare exactly unless the workload declares a numerical contract for them.
- A workload declares another bound only when its semantics need one, and measures before loosening.

### Coverage rules

- Tests cover the dtype domain the signature declares: supported dtypes pass, unsupported ones are rejected, and an output dtype that differs from the input is asserted.
- Correctness evidence comes from running on the accelerator being validated.
- CUDA Graph support is qualified per public call by verifying outputs and observable state against the shared workload after replay with updated inputs.
- Benchmark coverage requires correctness evidence for every declared implemented-op call exactly once.

### Test case policy

- A case guards a named promise: a dtype, a code path, a feature or a fixed bug. A regression test's docstring states the fault it guards.
- A shape is the smallest one that reaches its path. Typical paths are a tile or vector remainder, a dimension of 1, a shape that selects another kernel, and broadcasting.
- Combinations of parameters are added where each reaches a distinct path. Different behavior gets its own function.
- Every case carries exactly one tier: `smoke`, `full` or `nightly`. Smoke covers every supported dtype once.

### Infrastructure rules

- A change to shared test infrastructure (`check()`, common fixtures, the shared verifier) keeps default semantics unless every affected test migrates with it.

### Model tests

- Tests under [`tests/models/`](../../tests/models/) run nightly, all of them, not in a pull request's gate.
- A model test runs on random weights; it reads no real checkpoint and needs no network.
- A model is checked against its authors' code, run without any TileOPs kernel. That reference is a package the runner image installs, or an unmodified, revision-pinned file the runner image installs as a package, such as `deepseek_v4_flash_reference`. A missing reference fails the test.

## Benchmarks

→ Boundary: [layer-boundaries.md §Benchmark](layer-boundaries.md#benchmark)

**Target and device:**

- Tests and benchmarks share the selection of target and device. A backend measuring itself names its target.
- A benchmark runs on CUDA or on the process's accelerator, and times every implementation in a row on that device.
- Every measurement starts from a consistent cache state. Cache preparation is excluded from the timed work and recorded with the result. Historical comparisons require matching preparation.
- A row records how it was timed. An event-timed row's `device_busy_ms` equals its `latency_ms`, because events cannot separate execution from gaps.
- A baseline library unavailable on the run device skips a row that selects it and drops the tag of one that prefers it. On CUDA, a missing selected library fails the row. Why: the runner image installs every selected baseline.
- `torch-compile` is part of torch, not a selected library. Off CUDA, on a device Inductor cannot compile for, the tag is left out with a pytest warning and the rest of the row is recorded. On CUDA, a torch-compile failure fails the row.

### Implementations compared

- A benchmark takes its cases from the manifest and compares the op with at least one independent implementation where one exists. A library that cannot express the case is left out, and the file states why.
- Every implementation preserves the shared inputs. Inputs it overwrites are private copies, restored on the measured stream outside the timed call.
- Device copies an implementation issues as part of its work are timed for every implementation of a case or for none.
- A timed callable launches the work attributed to it.

### Verification

- Every comparable implementation is checked against one run of the reference before any is timed. One declared incomparable is timed without a ratio.
- The torch baseline runs the workload's torch program, or the reference where it declares none. A timed reference takes the verification status of the op.
- An implementation's adapter returns the workload's output structure, shape and dtype, or the part its partial declaration covers.
- A benchmark asserts what it needs to trust a measurement, not the op's behavioral contract.
- A torch-compile row compiles to one graph with no break.
- A row with no applicable reference carries an explicit verification gap and no ratio.

### Reporting rules

- Numbers come from a real GPU, after the targeted correctness suite has passed on the same GPU.
- Report every case, regressions included.
- Each row measures one op and names the op that ran.
- Use an existing baseline tag. A new tag means updating its downstream consumers.

# Layer Boundaries

Each layer depends only on the manifest, the op interface,
[`src/tileops/validation/workloads/`](../../src/tileops/validation/workloads/) and other layers' published outputs, never on
their internals, so each can be replaced without touching the others.

## Dependencies

| Layer                                                       | Depends on                                                                                                                 |
| ----------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------- |
| Validator (CI)                                              | the manifest and the roofline analysis; for an implemented entry, the op's public interface and its `roofline.func` module |
| Generated checks, fake, operator schemas, `eval_roofline()` | the signature; `roofline` for `eval_roofline()`                                                                            |
| Implementation                                              | the signature, through the generated checks that wrap `forward`                                                            |
| Tests                                                       | workload rows, the workload reference, the op interface                                                                    |
| Benchmarks                                                  | workload rows, the workload reference, the op interface (including `eval_roofline()` and `roof_key()`)                     |
| Roofline tool                                               | benchmark output and the GPU profile; it never instantiates an op                                                          |
| Docs site                                                   | the manifest YAML (read without torch), op docstrings, benchmark and roofline output                                       |
| Models                                                      | the public op interface                                                                                                    |
| Engine integrations                                         | the models, the public op interface and the inference engine                                                               |

### Imports

- Kernels do not import ops at run time; benchmarks, workloads, models and integrations reach ops only through the public op interface.
- A kernel package, `targets/<vendor>/<device>/`, imports from the core only `tileops.contracts`, `tileops._kernels`, `tileops._perf`, `tileops.backend`, `tileops.manifest` and `tileops.trace`. The core imports no kernel package: it finds kernels through the registry.
- `src/tileops/validation/` reaches ops only through the public op interface, and nothing else under `src/tileops/` imports it: running an op needs nothing of it.
- Code under `src/tileops/` or `targets/` imports no inference engine.
- Code under `src/tileops/` or `targets/` imports a single-underscore symbol only from a module in its own package directory.

## Manifest

Source of truth for op interfaces: signatures (shapes, dtypes, presence,
effects), workload rows, roofline formulas, status and composition.

It carries no kernel internals, dispatch strategy, or test logic. Those are
implementation choices; freezing one into the spec makes every later
implementation conform to an accident.

→ Spec: [manifest.md](manifest.md)

## Test

Tests own fixtures, pytest outcomes and assertions about behavior, such as aliasing,
cache reuse and rejection. Numerical op-vs-reference checks consume the workload's
`ref_program` and `verification` through `check()` or `compare_outputs()`; tests do
not define a second tolerance or comparator. Tests do not import from
[`benchmarks/`](../../benchmarks/).

Input construction and the reference computation of an op that has a workload
named for it belong in [`src/tileops/validation/workloads/`](../../src/tileops/validation/workloads/), not in tests. A
benchmark cannot import from `tests/` ([§Benchmark](#benchmark)), so anything
left there gets copied and drifts.

→ Rules: [testing.md §Tests](testing.md#tests)

## Implementation

PyTorch is the spec oracle, not a runtime path. The Op layer produces results
through TileLang kernels or tensor primitives. Delegating to a higher-level
PyTorch operator (`torch.sum`, `F.softmax`, …) at forward time is forbidden,
because the library would then measure and ship PyTorch. The one exception is
an operation that TileLang cannot express at the required shape and no
composition of tensor primitives replaces; its call site names the blocking
limitation. A helper such as `x.float().mean(...)` is a tensor primitive, not a
fallback.

→ Rules: [ops-design.md](ops-design.md), [code-style.md](../code-style.md)

## Models

[`tileops.models`](../../src/tileops/models/) composes published models from the public ops on one
device. It ships in the package. An inference engine serves them through its own integration
package under [`integrations/<engine>/`](../../integrations/), released beside `tileops`.

- A model calls public ops only; between calls it uses tensor primitives. A computation no op serves becomes a new op, not a helper under `src/`.
- A served model's layers hold only weights and static configuration; the caller passes the request state, such as the KV cache, and each call's index metadata.
- Nothing else under `src/`, no reference, no op test and no benchmark depends on a model.
- A model package imports no other model package, only its own modules and the shared ones, so each model can be released alone. A computation two model packages compose moves into a shared module named by what it computes. Its reference and its tests follow the same rule.
- A model is tested against its authors' code, which [`tests/models/references/`](../../tests/models/references/) runs without any TileOPs kernel.

→ Rules: [testing.md §Model tests](testing.md#model-tests)

## Benchmark

Benchmarks consume the same workload reference and verification contract as tests,
and own timing, competitor selection and reporting. They do not import from
[`tests/`](../../tests/) or override the workload reference or numerical policy.

Each comparable implementation is verified against that reference before timing.
A torch baseline times the workload's `torch_program`, not its reference, and is
verified like any other implementation. A competitor with different semantics
must be explicitly marked incomparable; its timing produces no performance ratio.

Reports identify the operator that actually ran. Coverage is checked against
those runtime identities, not inferred from source code.

→ Rules: [testing.md §Benchmarks](testing.md#benchmarks)

## Validation

[`src/tileops/validation/`](../../src/tileops/validation/) ships with TileOPs, so a kernel
package in another repository is held to the same references and tolerances. It owns the
cases of an op, the runner that verifies and times an implementation, and the command
`python -m tileops.validation`. Tests and benchmarks use it; it imports neither.

A validated case names the packages whose kernels ran it. A case that another package
served, or whose reference gave no result, is not validated, whatever its output.

Competitors stay in `benchmarks/`: validation compares an op with its reference alone.

→ Guide: [kernel-package.md](../kernel-package.md)

## Workloads layer

[`src/tileops/validation/workloads/`](../../src/tileops/validation/workloads/) owns input generation, reference computation and
numerical verification. A concrete workload combines these through
`gen_inputs`, `ref_program` and `verification`; related operators may share a
parameterized workload.

`ref_program` is the correctness reference; its precision rules are in
[testing.md §Shared correctness contract](testing.md#shared-correctness-contract).
An optional `torch_program` is the op as torch runs it at the input dtype. It is
a performance baseline, never a reference. Manifest rows supply shapes, dtypes
and other declared parameters. Numerical policy belongs at the narrowest shared
workload boundary, so changing it changes validation for both tests and
benchmarks.

Declared state updates are part of the observable result, alongside returned
tensors. Workloads expose the same result structure for the implementation and
reference. Partial or unavailable verification must be explicit; a timing or an
error metric alone does not establish correctness.

Workloads do not own pytest outcomes, timing, roofline calculations or benchmark
competitor selection. Those remain at the consumer boundary.

→ Cross-refs: [testing.md](testing.md)

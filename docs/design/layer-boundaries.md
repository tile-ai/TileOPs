# Layer Boundaries

## Dependencies

| Layer                                                       | Depends on                                                                                                                 |
| ----------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------- |
| Validator (CI)                                              | the manifest and the roofline analysis; for an implemented entry, the op's public interface and its `roofline.func` module |
| Generated checks, fake, operator schemas, `eval_roofline()` | the signature; `roofline` for `eval_roofline()`                                                                            |
| Ops                                                         | the signature, through the generated checks that wrap `forward`; the kernel interfaces                                     |
| Kernel packages                                             | the kernel interfaces, the kernel base class and the shared constants                                                      |
| Tests                                                       | workload rows, the workload reference, the op interface                                                                    |
| Benchmarks                                                  | workload rows, the workload reference, the op interface (including `eval_roofline()` and `roof_key()`)                     |
| Roofline tool                                               | benchmark output and the GPU profile; it never instantiates an op                                                          |
| Docs site                                                   | the manifest YAML (read without torch), op docstrings, benchmark and roofline output                                       |
| Models                                                      | the public op interface                                                                                                    |
| Engine integrations                                         | the models, the public op interface and the inference engine                                                               |

### Imports

- Kernels do not import ops at run time; benchmarks, workloads, models and integrations reach ops only through the public op interface.
- Only the registry loads a kernel package, the default one included. No other core module imports one.
- A kernel package released on its own depends on the [public modules](../stability.md#public-modules). The bundled one, released in lockstep with the core, also reads the internal core modules its import lint lists.
- The validation code calls ops through their public interface and reads the generated signature for the inputs a call writes. It imports no kernel. Running an op needs nothing of it.
- Code under `src/tileops/` or `targets/` imports no inference engine.
- Code under `src/tileops/` or a kernel package imports a single-underscore symbol only from a module in its own package directory. The package's tests are exempt.

## Manifest

Source of truth for op interfaces: signatures (shapes, dtypes, presence,
effects), workload rows, roofline formulas, status and composition.

It carries no kernel internals, dispatch strategy, or test logic. Those are
implementation choices; freezing one into the spec makes every later
implementation conform to an accident.

→ Spec: [manifest.md](manifest.md)

## Test

Tests own fixtures, outcomes and assertions about observable behavior, such as aliasing, cache reuse and rejection. Numerical checks use the workload's reference and tolerance. Tests and benchmarks share workloads and import nothing from each other.

→ Rules: [testing.md §Tests](testing.md#tests)

## Ops and kernels

| Module                                                                                    | Owns                                                                                                                        |
| ----------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------- |
| Core, `src/tileops/`                                                                      | what an op call promises, the kernel interfaces, the selection of a kernel, the call protocol, the constants packages share |
| Kernel package, [`targets/<vendor>/<device>/`](../../targets/) or a repository of its own | the kernels, their limits, precedence and tuning, the constants of its hardware, the tests of all these                     |

PyTorch is the spec oracle; TileLang kernels and tensor primitives produce the results.
An op never delegates its computation to PyTorch's implementation of that op, because the
library would then measure and ship PyTorch. The one exception is an operation that TileLang
cannot express at the required shape and no composition of tensor primitives replaces; its
call site names the limitation.

→ Rules: [ops-design.md §Kernels](ops-design.md#kernels), [code-style.md](../code-style.md)

## Models

[`tileops.models`](../../src/tileops/models/) composes published models from the public ops on one
device. It ships in the package. An inference engine serves them through its own integration
package under [`integrations/<engine>/`](../../integrations/), released beside `tileops`.

- A model calls public ops only; between calls it uses tensor primitives. A computation no op serves becomes a new op, not a helper under `src/`.
- A served model's layers hold only weights and static configuration; the caller passes the request state, such as the KV cache, and each call's index metadata.
- Nothing else under `src/`, no reference, no op test and no benchmark depends on a model.
- A model package imports no other model package, only its own modules and the shared ones, so each model can be released alone. A computation two model packages compose moves into a shared module named by what it computes. Its reference and its tests follow the same rule.

→ Rules: [testing.md §Model tests](testing.md#model-tests)

## Benchmark

Benchmarks own the choice of competitors, the ratios and the published report. The shared runner checks the comparable implementations against the reference and times every one.

→ Rules: [testing.md §Benchmarks](testing.md#benchmarks)

## Validation

The validation code ships with TileOPs, so every kernel package is held to the same references and tolerances. It owns the cases of an op, the runner that verifies and times an implementation, and the command that validates a package. It depends on neither tests nor benchmarks.

→ Guide and pass criteria: [kernel-package.md § Validate it](../kernel-package.md#validate-it)

## Workloads layer

Workloads own input construction, the independent reference and the numerical policy of an op.

- Each reference and tolerance lives at the narrowest boundary that names one operator, and serves tests, benchmarks and validation alike.
- The observable result is the returned tensors and the declared state updates.
- A workload may add the op as torch runs it at the input dtype. That is a performance baseline; the reference alone decides correctness.
- Test outcomes, timing, roofline formulas and the choice of competitors belong to the consumers.

→ Cross-refs: [testing.md](testing.md)

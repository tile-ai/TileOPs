# TileOPs Documentation

Design-first, spec-driven documentation for TileOPs. [`src/tileops/manifest/`](../src/tileops/manifest/) and the documents below are the authoritative spec; code conforms to the spec, not the other way around.

## Using TileOPs

- [Docs site](https://tile-ai.github.io/TileOPs.github.io/) — API reference, user guides and nightly benchmarks.
- [Backends](https://tile-ai.github.io/TileOPs.github.io/backends/) — serving ops on another device or with your own kernels.

## Contributing

- [development.md](development.md) — install from source, the dev Docker image, test tiers, lint, benchmarks, packaging checks.
- [releasing.md](releasing.md) — how to cut a release.
- [code-style.md](code-style.md) — code rules a reader applies by hand; the mechanical ones are `pre-commit` hooks.
- [kernel-package.md](kernel-package.md) — writing and validating a kernel package in another repository.
- [stability.md](stability.md) — public modules, compatibility promise, support scope, writing an op outside TileOPs.

## Design

| Document                                                  | Scope                                                                                                                                                      |
| --------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------- |
| [manifest.md](design/manifest.md)                         | `src/tileops/manifest/` spec: signature, workloads, roofline fields, composition.                                                                          |
| [ops-design.md](design/ops-design.md)                     | Op interface design decisions.                                                                                                                             |
| [ops-design-reference.md](design/ops-design-reference.md) | Op interface reference: kernel contracts, family bases, naming.                                                                                            |
| [op-slot-rules.md](design/op-slot-rules.md)               | The rule for each slot of an op file.                                                                                                                      |
| [roofline.md](design/roofline.md)                         | `src/tileops/manifest/` `roofline` field spec: performance model, authoring, and per-consumer contracts (validator, benchmark, roofline tool, op codegen). |

## Process

| Document                                          | Scope                                                                                                                            |
| ------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------- |
| [layer-boundaries.md](design/layer-boundaries.md) | What the manifest, op library, tests and benchmarks each own, and the interfaces they compose through; workloads layer contract. |
| [testing.md](design/testing.md)                   | Test and benchmark framework: tolerances, reporting rules.                                                                       |

## Performance Guides

- [perf/trace-timeline.md](perf/trace-timeline.md) — in-kernel timeline tracer: annotate, build, run, and read

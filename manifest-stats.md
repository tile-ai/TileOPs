## Manifest status

![ops](https://img.shields.io/badge/ops-216-blue) ![implemented](https://img.shields.io/badge/implemented-216%20%2F%20216%20%28100%25%29-brightgreen) ![spec--only](https://img.shields.io/badge/spec--only-0-orange)

### Per-family coverage

| Family | Implemented | Spec-only | Total | Progress | Workloads |
| --- | ---: | ---: | ---: | --- | ---: |
| `attention` | 26 | 0 | 26 | `██████████` 100% | 309 |
| `convolution` | 3 | 0 | 3 | `██████████` 100% | 43 |
| `elementwise` | 64 | 0 | 64 | `██████████` 100% | 239 |
| `fft` | 1 | 0 | 1 | `██████████` 100% | 10 |
| `gemm` | 9 | 0 | 9 | `██████████` 100% | 337 |
| `indexing` | 3 | 0 | 3 | `██████████` 100% | 24 |
| `linear_attention` | 10 | 0 | 10 | `██████████` 100% | 200 |
| `mamba` | 5 | 0 | 5 | `██████████` 100% | 49 |
| `moe` | 15 | 0 | 15 | `██████████` 100% | 162 |
| `norm` | 14 | 0 | 14 | `██████████` 100% | 131 |
| `pool` | 13 | 0 | 13 | `██████████` 100% | 44 |
| `quantization` | 11 | 0 | 11 | `██████████` 100% | 77 |
| `reduction` | 19 | 0 | 19 | `██████████` 100% | 115 |
| `rope` | 5 | 0 | 5 | `██████████` 100% | 29 |
| `sampling` | 4 | 0 | 4 | `██████████` 100% | 40 |
| `sequence_modeling` | 13 | 0 | 13 | `██████████` 100% | 44 |
| `transform` | 1 | 0 | 1 | `██████████` 100% | 6 |

### Spec coverage

| Field | Coverage |
| --- | ---: |
| `ref_api` | 216 / 216 (100%) |
| `roofline` (func or flops) | 216 / 216 (100%) |

**Workloads:** 1859 total — 8.61 per implemented op.

### Conformance gaps

- Implemented ops without `roofline`: **0**
- Implemented ops without `workloads`: **0**
- Implemented ops with fewer than two workloads: **0**

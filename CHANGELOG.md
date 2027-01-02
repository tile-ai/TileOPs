# Changelog

All notable changes to TileOPs are listed here, newest first. Versions follow [Semantic Versioning](https://semver.org/).

## Unreleased

## 0.2.0 - 2027-01-03

Kernels now ship in a package of their own, and five models run on the ops. This release breaks calls written against 0.1.0; each break is listed below with its replacement.

### Breaking changes

Requires PyTorch 2.14 or 2.15 and TileLang 0.1.16; 0.1.0 required PyTorch 2.13 and TileLang 0.1.12.

Replaced ops:

| Removed                                          | Use                                                                                          |
| ------------------------------------------------ | -------------------------------------------------------------------------------------------- |
| `ClampScalarFwdOp`, `ClampTensorFwdOp`           | `ClampFwdOp`                                                                                 |
| `LerpScalarFwdOp`, `LerpTensorFwdOp`             | `LerpFwdOp`                                                                                  |
| `MaskedFillScalarFwdOp`, `MaskedFillTensorFwdOp` | `MaskedFillFwdOp`                                                                            |
| `TopKMaskFwdOp`, `TopPMaskFwdOp`                 | `TopKTopPMaskFwdOp`, passing only `top_k` or only `top_p`; `top_p=1` now keeps the whole row |
| `MoEPrePermuteFwdOp`                             | `MoEPrePermuteWithScalesFwdOp`, whose first three outputs are the old op's                   |
| `RoPENeoxPositionIdsFwdOp`                       | `RoPEFwdOp`, which takes the positions of every call                                         |
| `MoEExpertMLPFwdOp`                              | Two `MoEGroupedGEMMFwdOp` calls                                                              |

Removed ops:

- `SSDChunkCumsumFwdOp`, `SSDChunkCouplingFwdOp`, `SSDChunkStateFwdOp`, `SSDStatePassingFwdOp` and `SSDChunkScanFwdOp` are internal stages of `Mamba2FwdOp`.
- `MHCPreFwdOp` and `MHCPostFwdOp`: `HyperConnectionPreFwdOp`, `HyperConnectionPostFwdOp` and `HyperConnectionHeadFwdOp` compute the hyper-connections of DeepSeek-V4 and take different arguments.
- `EngramGateConvFwdOp`, `EngramGateConvBwdOp`, `EngramDecodeFwdOp`, `AlibiFwdOp` and `SinusoidalFwdOp`.

Changed signatures:

- `RoPEFwdOp`, `RoPELlama31FwdOp`, `YaRNFwdOp` and `LongRoPEFwdOp` take positions: `forward(positions, query, key=None)` returns the rotated query and key, with the heads of each token flattened into the last axis; `LongRoPEFwdOp` requires `key`. A position outside the cache is clamped into it unless `validate_inputs=True`, which raises. The old ops rotated one tensor at positions 0 to S-1. The constructors take `head_size`, `rotary_dim`, `max_position_embeddings` and the parameters of the scaling in place of `input_layout` and `rope_layout`; their docstrings list them.
- `FP8QuantPerTokenGroupFwdOp` requires `group_size`, and its scales have one entry per group on the last axis. `eps` defaults to 1e-10; pass 1e-4 for the old floor. `forward` returns a third value, `None` unless `inplace` is set.
- `BatchNormFwdOp.forward` requires `running_mean` and `running_var`, and `CausalConv1dFwdOp.forward` requires `bias`; each may be `None`.
- `RoutingEpilogueSpec` has no `accumulation_dtype`, and `tileops.manifest.Call.arguments` takes no `tensors`.
- The torch operators of the removed ops are gone, and so is `tileops::quantization_fp8_quant_per_token_group_fwd`.

Changed spec format, for specs written outside TileOPs:

- `optional` is gone: an input that may be `None` declares `type: "Tensor | None"`, and one a call may omit also a `default`. Every tensor is an input, never a parameter.
- `tileops.manifest.primitives` has no `mhc.expansion`, `random_ids` or `indices_within`. `random_ints` replaces `random_ids`.

Reserved name:

- `nvidia-h200` names the default kernel package, so a backend can no longer register a target under it.

### Added

- The kernels are in `tileops-nvidia-h200`, which `pip install tileops` installs at the same version.
- A kernel package registers kernels per op through `tileops.backend.register_kernels`, implements the interfaces of `tileops.contracts`, and is checked and timed by `python -m tileops.validation`. See [docs/kernel-package.md](https://github.com/tile-ai/TileOPs/blob/main/docs/kernel-package.md).
- `tileops.models` holds DeepSeek-V4-Flash, GLM-5.3-Flash, Qwen3.8-27B, Qwen3.8-Flash-Next and Qwen3.6-35B-A3B. Its checkpoint loading needs `pip install 'tileops[models]'`.
- New family `tileops.indexing`: `ConcatFwdOp`, `EmbeddingFwdOp` and `MaskedScatterFwdOp`.
- New ops in the attention, GEMM, MoE, norm, quantization, RoPE and sequence modeling families, among them `GatedPoolCompressFwdOp`, `BMMW8A16FwdOp`, `MoEGroupedGEMMMXFP4FwdOp`, `RMSNormGatedFwdOp`, `FP4QuantPerGroupFwdOp`, `RoPECosSinFwdOp` and `NGramHashFwdOp`.
- `GEMMFwdOp` takes an optional bias, and many GEMM programs take the row count M at launch instead of compiling once for each.
- `GDNFwdOp`, `KDAFwdOp` and the causal convolution ops read and write a pool of request states by slot index.

### Changed

- Verified on SM90 (H200) with Python 3.12 and 3.13, TileLang 0.1.16 and CUDA Toolkit 13.2.

## 0.1.0 - 2026-10-27

### Added

The first release. [docs/stability.md](https://github.com/tile-ai/TileOPs/blob/main/docs/stability.md) states what is public and what later 0.x releases may change.

- Ops are imported as `tileops.<family>.<Op>`; every op has a manifest entry in `tileops.manifest` that states its signature, workloads and roofline.
- `tileops.backend` lets a backend distribution serve whole ops on its own device through `register_kernel_builder`.
- `tileops.authoring` lets code outside TileOPs write a new op by subclassing `Op` with its own `spec`.
- `tileops.trace` records an in-kernel timeline of a TileLang kernel.
- Verified on SM90 (H200) with Python 3.12 and 3.13, PyTorch 2.13, TileLang 0.1.12 and CUDA Toolkit 13.2.

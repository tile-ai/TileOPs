# Changelog

All notable changes to TileOPs are listed here, newest first. Versions follow [Semantic Versioning](https://semver.org/).

## Unreleased

## 0.2.0 - 2027-01-03

Kernels now ship in a package of their own, and five models run on the ops. This release breaks calls written against 0.1.0; each break is listed below with its replacement.

### Breaking changes

Replaced ops:

| Removed                                          | Use                                                                        |
| ------------------------------------------------ | -------------------------------------------------------------------------- |
| `ClampScalarFwdOp`, `ClampTensorFwdOp`           | `ClampFwdOp`                                                               |
| `LerpScalarFwdOp`, `LerpTensorFwdOp`             | `LerpFwdOp`                                                                |
| `MaskedFillScalarFwdOp`, `MaskedFillTensorFwdOp` | `MaskedFillFwdOp`                                                          |
| `TopKMaskFwdOp`, `TopPMaskFwdOp`                 | `TopKTopPMaskFwdOp`, passing only `top_k` or only `top_p`                  |
| `MoEPrePermuteFwdOp`                             | `MoEPrePermuteWithScalesFwdOp`, whose first three outputs are the old op's |
| `RoPENeoxPositionIdsFwdOp`                       | `RoPEFwdOp`, which takes the positions of every call                       |
| `MoEExpertMLPFwdOp`                              | `FusedMoEExpertsFwdOp`, or two `MoEGroupedGEMMFwdOp` calls                 |

Removed ops:

- `SSDChunkCumsumFwdOp`, `SSDChunkCouplingFwdOp`, `SSDChunkStateFwdOp`, `SSDStatePassingFwdOp` and `SSDChunkScanFwdOp` are internal stages of `Mamba2FwdOp`.
- `MHCPreFwdOp` and `MHCPostFwdOp`: `HyperConnectionPreFwdOp`, `HyperConnectionPostFwdOp` and `HyperConnectionHeadFwdOp` compute the hyper-connections of DeepSeek-V4 and take different arguments.
- `EngramGateConvFwdOp`, `EngramGateConvBwdOp`, `EngramDecodeFwdOp`, `AlibiFwdOp` and `SinusoidalFwdOp`.

Changed signatures:

- `RoPEFwdOp`, `RoPELlama31FwdOp`, `YaRNFwdOp` and `LongRoPEFwdOp` are constructed from `head_size`, `rotary_dim` and `max_position_embeddings`, and `forward` takes the positions first. They rotated positions 0 to S-1 only.
- `FP8QuantPerTokenGroupFwdOp` requires `group_size`.
- `BatchNormFwdOp.forward` requires `running_mean` and `running_var`, and `CausalConv1dFwdOp.forward` requires `bias`; each may be `None`.
- `RoutingEpilogueSpec` has no `accumulation_dtype`, and `tileops.manifest.Call.arguments` takes no `tensors`.

### Added

- The kernels are in `tileops-nvidia-h200`, which `pip install tileops` installs at the same version.
- A kernel package registers kernels per op through `tileops.backend.register_kernels`, implements the interfaces of `tileops.contracts`, and is checked and timed by `python -m tileops.validation`. See [docs/kernel-package.md](https://github.com/tile-ai/TileOPs/blob/main/docs/kernel-package.md).
- `tileops.models` holds DeepSeek-V4-Flash, GLM-5.3-Flash, Qwen3.8-27B, Qwen3.8-Flash-Next and Qwen3.6-35B-A3B. Its checkpoint loading needs `pip install 'tileops[models]'`.
- New family `tileops.indexing`: `ConcatFwdOp`, `EmbeddingFwdOp` and `MaskedScatterFwdOp`.
- New ops in the attention, GEMM, MoE, norm, quantization, RoPE and sequence modeling families, among them `GatedPoolCompressFwdOp`, `BMMW8A16FwdOp`, `MoEGroupedGEMMMXFP4FwdOp`, `RMSNormGatedFwdOp`, `FP4QuantPerGroupFwdOp`, `RoPECosSinFwdOp` and `NGramHashFwdOp`.
- `GEMMFwdOp` takes an optional bias, and many GEMM programs are compiled once and serve every row count M.
- `GDNFwdOp`, `KDAFwdOp` and the causal convolution ops read and write a pool of request states by slot index.

### Changed

- Verified on SM90 (H200) with Python 3.12 and 3.13, TileLang 0.1.16 and CUDA Toolkit 13.2. PyTorch 2.14 and 2.15 are supported.

## 0.1.0 - 2026-10-27

### Added

The first release. [docs/stability.md](https://github.com/tile-ai/TileOPs/blob/main/docs/stability.md) states what is public and what later 0.x releases may change.

- Ops are imported as `tileops.<family>.<Op>`; every op has a manifest entry in `tileops.manifest` that states its signature, workloads and roofline.
- `tileops.backend` lets a backend distribution serve whole ops on its own device through `register_kernel_builder`.
- `tileops.authoring` lets code outside TileOPs write a new op by subclassing `Op` with its own `spec`.
- `tileops.trace` records an in-kernel timeline of a TileLang kernel.
- Verified on SM90 (H200) with Python 3.12 and 3.13, PyTorch 2.13, TileLang 0.1.12 and CUDA Toolkit 13.2.

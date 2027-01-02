# tileops-nvidia-h200

The NVIDIA H200 kernels of [TileOPs](https://github.com/tile-ai/TileOPs). `pip install tileops` installs this package at the same version; it is not used on its own.

A kernel limited to some architectures names them in `supported_archs`; the others run on any CUDA device.

This is the package TileOPs loads by default. Another package registers its kernels with `tileops.backend.register_kernels`.

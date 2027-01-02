# Op Interface Design — Reference

What a kernel guarantees, when a family base is extracted, and how ops and kernels are named. The decisions behind them are in [ops-design.md](ops-design.md).

## Base Classes

A kernel holds to these rules:

- A kernel publishes its configuration in generations, and one launch reads one generation. Why: a launch never mixes two configurations.
- A config field left `None` is resolved per launch by the program builder; a stated value overrides it. Why: some best values depend on a launch fact, such as the row count.
- A tuning publishes one configuration for the whole kernel.
- CUDA autotuning and benchmarks rank by the same metric, median device-busy time, and flush L2 the same way before each timed call. Why: tuning selects what performs best under the reported metric and cache state.
- Tuning refuses a kernel whose integer tensor inputs TileLang would fill with random values, unless the kernel supplies them or declares random values safe.

## Family Bases

- A family base declares and documents the protocol variables and hooks its family's ops share. Adding one updates the base and every op of the family.
- A new op inherits `Op` directly. A family base is extracted when several ops share one `forward()` control flow and per-op differences fit class variables or hooks. Ops that share math but differ in flow keep separate `forward()` methods, and a base needing branches per op is not extracted. Moving ops onto a base leaves their tests unchanged.

## Naming Conventions

- **Op class:** `{PascalCaseName}{Direction}Op`. `Direction` ∈ {`Fwd`, `Bwd`}, mandatory. Abbreviation casing: `RMSNormFwdOp`, `SSDRecurrentFwdOp` — fully uppercase per [code-style.md](../code-style.md).
- **Kernel class:** `{PascalCaseName}Kernel`, naming the algorithm and its variant, e.g. `BatchNormBwdSplitKernel`. The interface it inherits carries the direction, so the kernel class needs no direction suffix.
- **Kernel interface:** `{PascalCaseName}{Direction}Interface`, with the direction-suffix rule of the op class; variant words precede the direction, e.g. `BatchNormTrainFwdInterface`. It lives beside the call spec it names in `tileops.contracts.<family>`, which imports no kernel module and no TileLang.
- **Dispatch keys:** `snake_case`, decoupled from Kernel class names.
- **Builder functions:** `snake_case`.
- **Filenames:** all-lowercase with underscores. Multi-word abbreviations stay fully lowercase (`rms_norm.py`, `ssd_decode.py`; never `RMSNorm.py` or `Ssd_decode.py`). Norm-related names never contract (`rms_norm`, not `rmsnorm`).

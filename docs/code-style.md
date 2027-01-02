# Code Style

Rules a reader has to apply by hand. A rule that can be checked mechanically lives in
`scripts/lint/`, the ruff configuration or `.pre-commit-config.yaml`, which state why each
one holds.

- The `__init__.py` of a kernel package's subpackage imports nothing: import a symbol from the module that defines it. Importing one module of it then loads no other kernel.

- Reach a C++/CUDA source in a kernel package's `csrc/` through that package's `_csrc`: `csrc_include("<file>")` for compiler flags, `csrc_path("<file>")` for a path.

- Each TileLang kernel is one `@T.prim_func` whose body opens `with T.Kernel(...)`; sub-routines use `@T.macro`, never nested `prim_func`.

- A value only one kernel reads — a tile size, a thread count, a register budget, a barrier id, a mask value — is a local of the function that reads it, with its reason beside it. A module-level constant is reserved for a value several functions in the module must agree on, and its comment states that reason.

- Promote overflow-prone fp16/bf16 math (cubic, division, `exp`, softmax accumulators) to fp32; cast back to storage dtype at the boundary.

- Memoize each `_<op>_kernel` builder with `tileops._kernels.build_target.target_cache`; every parameter must be hashable. Device-independent helpers may use `functools` caches with `# lint: target-cache allow: <reason>` on the cache use.

- A `@tilelang.jit` builder closes over scalars only; an op body or a stride tuple goes in a registry, and the builder closes over its name. Why: TileLang reads every free variable into the autotune cache key, asserts on anything but `int`, `float`, `str`, `bool` and `None`, and tells two tuned kernels apart by that name.

- Tag code degraded by something outside its own scope — a contract stub that cannot be made abstract until every op migrates, a benchmark that must skip a manifest workload no kernel can run — with `FIXME(staged-rollout)`. Scan: `grep -rn 'FIXME(staged-rollout)'`.

  ```python
  # FIXME(staged-rollout): <one-line summary of what's degraded>
  #
  # Broken invariant: <what contract is currently violated>
  # Why: <which process constraint requires this temporary state>
  # Cleanup: <concrete condition that triggers removal of this marker>
  ```

- Abbreviation spellings have one source of truth, `ABBREVIATIONS` in `src/tileops/_ops/_naming.py`; manifest entry names, classes and the torch operator names derived from them follow it.

- Filenames are lowercase with underscores and spell an abbreviation out as a word (`rms_norm.py`, not `rmsnorm.py`; `paged_warp_specialized.py`, not `paged_ws.py`).

- Op, workload, kernel, test and benchmark files of one op share its name (`MLAKVCacheWriteFwdOp` → `mla_kv_cache_write`), or its family's (`nsa`, `mha`).

- A kernel file adds only what tells it from its siblings, in the order phase, dtype, schedule: `dense_decode.py`, `paged_fp8.py`, `dense_prefill_persistent.py`. Name the schedule only where several files serve the same calls.

- Docstrings: Google style. One-line summary, blank line, then optional `Args:` / `Returns:` / `Raises:` / `Example:`. Never mix Sphinx or NumPy headers in one file.

- A guarantee a caller acts on — an accuracy bound, a deviation from torch — goes in the op's class docstring, which the docs site renders; a kernel comment does not reach the caller.

- Expand domain abbreviations on first use in a docstring: `State Space Model (SSM)`, `State-Space Dual (SSD)`. Later uses may abbreviate.

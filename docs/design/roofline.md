# Roofline

How TileOPs judges a kernel against the hardware limit: what the metric means, how an op states its cost, and what each reader of that cost may assume.

## 1. Performance Model

### 1.1 Baseline Selection

SOL efficiency measures a kernel against the hardware Speed-of-Light (SOL). Benchmark ratios compare implementations with each other. The `roofline` field supplies the per-op inputs of the SOL model (§2).

### 1.2 Metric Definition

```
memory_time  = bytes_moved / hbm_bandwidth
compute_time = total_flops / peak_flops
sol_time     = max(memory_time, compute_time)
efficiency   = sol_time / actual_time
```

Inputs:

- `bytes_moved`, `total_flops` — manifest `roofline` (§2).
- `hbm_bandwidth` — GPU profile (§5.1), `hbm` section, effective value.
- `peak_flops` — GPU profile section named by `op.roof_key()` (§1.4), effective value.
- `actual_time` — benchmark output (§4.2): device-busy time plus any device copies excluded from it.

Bound type is whichever term dominates `sol_time`; a tie is memory-bound. The roofline tool computes it per workload row, and the manifest does not declare it.

The metric is **algorithmic** SOL efficiency. These statements delimit what a reading means:

1. `bytes_moved` is the algorithm's minimum traffic, counted from the call:

   | Tensor                                        | Counts              |
   | --------------------------------------------- | ------------------- |
   | an input storage the algorithm reads          | one read            |
   | a public output                               | one write           |
   | a `mutated` input, on a branch that writes it | one read, one write |
   | a `write_only` input                          | one write           |
   | an output that aliases an input               | nothing of its own  |
   | an intermediate, or an input it does not read | nothing             |

1. An input the algorithm reads in part counts the distinct elements it reads. A formula may charge the whole storage instead where the two differ by under 1% on every workload row.

1. The metric is defined on a call that binds one storage per declared input, as every `workloads` row does. An aliasing call such as `add(x, x)` is priced at two operands; the metric does not describe it.

1. `total_flops` follows the §1.3 counting convention, not per-instruction hardware cost; the metric does not certify an SFU-bound kernel as at its limit.

Rows the model cannot price honestly are handled three ways:

- **Blank, never guessed** — an input of the model is missing: a CUPTI reading, a nonzero `bytes`, or a calibrated profile section for both ceilings.
- **Labeled latency-bound** — `sol_time` and measured time are each below their own floor: launch overhead dominates the reading. Regression detection still covers the row.
- **Reported as a formula error, never as a fast kernel** — the row implies a rate above a *theoretical* ceiling.

### 1.3 Convention

Per-element FLOP rule for elementwise ops:

- One basic arithmetic op (add, sub, mul, div, neg, abs, recip) counts as 1 FLOP.
- One transcendental call (`exp`, `log`, `erf`, `tanh`, `sin`, `sqrt`, `rsqrt`, …) counts as 1 FLOP, whatever it costs on the hardware.
- One compare-and-select (`max`, `min`, `maximum`, `minimum`, single- or two-bound clamp, `relu`-style branch, `where`) counts as 1 FLOP per output element.
- Predicate-only outputs (`eq`, `gt`, etc.) count as 1 FLOP per element.

Composite ops sum their primitives — `sigmoid = neg + exp + add + recip = 4` FLOPs/elem; `silu = sigmoid + mul = 5` FLOPs/elem.

Beyond the elementwise rule, `total_flops` is the least arithmetic of the algorithm the op runs:

- A value the algorithm has already computed counts once.
- A recurrent op — a linear attention or a state-space scan — whose signature carries a chunk size is priced as the chunked algorithm at that chunk size; one whose signature carries none is priced as its per-token recurrence.
- An attention forward counts, per score, the QK and PV contractions (2 per multiply-add), the softmax and every per-score epilogue the op applies; each output element adds the softmax's normalizing divide.
- A mixture-of-experts op counts every stage it runs — routing, the expert GEMMs, the gated activation, the weighted combine — each as the op that runs that stage alone counts it. An expert that receives no rows reads no weights.
- An operation that is the identity on the call's dtype counts 0.

### 1.4 Compute Roof

`Op.roof_key()` returns the GPU-profile key (§5.1) of the unit that prices the op's FLOPs — `"cuda_core.fp32"`, `"tensor_core.bf16"`, `"tensor_core.fp8"`, ….

- The key states the unit an **optimal** implementation would use, declared by the op author in code. It is never inferred from the running kernel, which would hide the gap the metric exists to expose, nor from the input dtype alone: an fp8-backend attention takes fp16/bf16 tensors.
- The base default, fp32 CUDA cores, covers elementwise ops, reductions, norms and scans. An op whose FLOPs are matmul contractions declares a tensor-core unit of its contraction dtype, following instance state (a backend switch, a quantized path) where that decides the dtype.
- The declaration is valid whenever `eval_roofline()` is, after the op's dtype is bound.
- A wrong declaration prices the op against the wrong ceiling; the physics check (§4.3) catches it once the implied rate breaches that ceiling.

## 2. Field Specification

### 2.1 Output Contract

Per workload, the `roofline` field yields `(flops: int, bytes: int)`. Consumers read these integers through `op.eval_roofline()` (§4.4).

### 2.2 Formula Modes

An entry uses one of two modes:

| Mode   | Form                      | When                                                                              |
| ------ | ------------------------- | --------------------------------------------------------------------------------- |
| Inline | `flops`, optional `bytes` | The formula is an expression.                                                     |
| Func   | `func: "module.path"`     | The formula needs Python logic, or shares a term with `roofline_written_bytes()`. |

**Inline.** `flops` and `bytes` are expressions in the manifest expression language ([manifest.md](manifest.md#t-lang)) over the signature's indices, construction parameters and `let`s, plus `present(t)`, `member(t)`, `bytes(t)` and the built-in primitives.

**Derived `bytes`.** An entry omitting `bytes` is charged the minimum traffic of §1.2, each tensor at `prod(shape) * bits(dtype) / 8`. An input whose contents its `requires` fixes from other inputs is charged no read; its writes still count. An entry whose traffic differs writes `bytes` and a test for it.

**Func.** A module-level function `f(call) -> tuple[int, int]` in `tileops._perf.formulas`. It reads the checked call and nothing else: the facts an inline formula reads, each tensor's shape and dtype, the metadata tensors whose values decide traffic (§4.7) and, for a composite, the checked calls of its stages. It never reads the op; a fact the call lacks means the call model is incomplete.

## 3. Consumers

| Reader                   | Reads                                             | Section |
| ------------------------ | ------------------------------------------------- | ------- |
| Validator                | the form of the field                             | §4.1    |
| Benchmarks               | `op.eval_roofline()` and `op.roof_key()`          | §4.2    |
| Roofline tool            | benchmark records and the GPU profile             | §4.3    |
| Bytes audit              | the read half of `bytes`, against DRAM counters   | §4.5    |
| Structural oracle (test) | `bytes`, against its own count from the signature | §4.6    |

The formula has one source, the manifest field. The oracle counts `bytes` independently of it, and the audit holds it to measured traffic.

## 4. Consumer Specifications

### 4.1 Schema Validator / CI

The validator checks structure only; names and forms belong to the analysis (§4.4), whose defects it renders without its own copy of the rules. Numeric values are left to tests, which run the generated `eval_roofline()` on each workload.

### 4.2 Benchmark Layer

- A benchmark never computes `(flops, bytes)` itself.
- Its output records raw time, `(flops, bytes)` and the roof key from `op.roof_key()` (§1.4). The roofline tool prices these records against the GPU profile in a separate step, without instantiating ops. Why: historical records are re-priced when a profile changes.

### 4.3 Roofline Tool

- **Anomaly.** Efficiency above the calibrated ceiling beyond the tool's noise margin means the formula or the calibration is wrong. The tool reports the row as a warning.
- **Physics check.** A row whose implied rate (`bytes / time` or `flops / time`) exceeds the *theoretical* ceiling of its roof is physically impossible. It is reported as a formula error and fails the run's health; this is the standing guard on overestimated formulas. Errors too small to breach a ceiling are left to the structural oracle and the bytes audit.

### 4.4 Op Codegen

An inline entry is decided from the entry alone — no op instance, no tensor library, no device — which is what lets the validator (§4.1) ask the question wherever the manifest can be read.

Analysis and emission are separate: analysis reads the entry and decides, emission writes the method from those decisions and decides nothing. Three properties follow, and each is a rule:

- **Total.** Analysis accepts whatever YAML produced and never raises on it. A defect is a diagnostic.
- **Lossless.** A fact is absent, malformed or valid, and the three are distinguished. Collapsing the first two makes a missing dependency indistinguishable from a satisfied one.
- **Accumulating.** A defect does not stop the pass. Only a judgment that needs the defective fact is skipped.

#### 4.4.1 Generated Method

Every manifest entry is served by a generated `eval_roofline()` returning `(flops: int, bytes: int)`. The method belongs to that entry: a subclass with its own entry receives its own evaluator rather than inheriting another entry's formula.

#### 4.4.2 Evaluation Timing

`eval_roofline()` prices `Op.last_call`, the last completed call, so no op can be priced before its first `forward()`. It recomputes each time and holds no cache, which would outlive the shapes it was computed for. A call's record never changes, and a failed call keeps the previous one. Metadata contents are read when the formula runs, so a caller pricing a call as it ran leaves them unchanged until then; a call on meta tensors holds no values, and a formula that reads them raises `OpNotAvailableError`.

#### 4.4.3 Evaluator Surface Boundary

Roofline expressions live in one place at run time: the Python code emitted once from checked expressions and installed as each op's `eval_roofline()`. Nothing parses or evaluates a formula string at run time, and no other evaluator, op-local or manifest-level, is built.

### 4.5 Bytes Audit (NCU)

The bytes audit compares an op's `bytes` formula against DRAM counters. Its verdict covers the read side only: writes still resident in L2 when the kernel ends fall outside the profiled range, so the write side is measured and reported but never judged.

The read-side verdict rests on two premises:

- Each kernel is replayed from cold caches, which can only inflate a multi-kernel op's reads.
- Every conforming implementation fetches what the formula charges. A call where some input positions decide nothing breaks it: a kernel may skip those loads, while the formula charges the whole input (§4.7).

A call that breaks the second premise is exempted in the audit script, not the manifest, with a reason that comes from a measurement of the behaviour it names.

`(flops, bytes)` carries no read/write split. The read half is `bytes` less what the signature says the call writes; an op that writes a tensor only in part states that part. An op whose read half cannot be settled gets NO-VERDICT, which is not a pass.

The audited calls come from the manifest's own rows, one per branch of the formula before any branch repeats. Scaled-up shapes are not used: they can cross kernel-selection thresholds and audit an implementation the benchmark never runs.

### 4.6 Structural Oracle (tests)

A CI test recomputes each `bytes` value from the tensors the workload binds, by the rules of §2.2 and without reading the `roofline` block, and requires equality with `eval_roofline()`. Content-dependent traffic is recounted from a selecting tensor the case builds itself. Cases are golden workloads per op. Every implemented op is recounted, from its signature and workload rows or by a hand-written case for a call the contract does not settle; a completeness test fails for an op with neither.

### 4.7 Value-Determined Traffic

A few ops move an amount their inputs' values decide: a routed MoE reads the experts `topk_ids` names, a sparse attention the blocks its selection kept. Such a formula prices the values of this call:

- It reads the checked call's metadata tensors — the routing, the offsets, the block table — and never a quantity the op computed for itself, which would make a recount an identity.
- A data-dependent cost that no checked call carries is priced at its data-independent lower bound, the least the signature admits for every value. It can understate efficiency, never overstate it, so it remains the algorithm's minimum traffic (§1.2).
- Its workload row builds those inputs from a generator of its own: a draw added anywhere upstream would otherwise move the traffic and the efficiency the row reports.
- It states what decided the number in `Op.roofline_data_terms()`, which the benchmark records beside the reading. Nothing judges it; it is what makes a moved number readable.

## 5. Reference

### 5.1 GPU Profile

Hardware parameters are theoretical values with calibration factors from one-time microbenchmark measurements: `effective = theoretical × calibration`. A profile stores the two inputs, never the derived value, and is selected by matching the device name.

Every calibration is the **envelope** over the conditions its microbenchmark measures: the maximum over them. A legitimate kernel above the ceiling widens the measured conditions.

A profile may also hold a measured latency with no datasheet value, such as the busy time one more dependent kernel launch adds. The launch latency is stored as a median: kernel selection charges it as a typical cost.

Kernel selection reads profile values only through the device facts. A device whose profile lacks a value a kernel prices a choice with keeps that kernel's unpriced default.

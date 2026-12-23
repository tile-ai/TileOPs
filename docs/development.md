# Development

How to install, test, lint, and benchmark TileOPs from a source checkout.

Commands here are the ones CI runs. Where CI passes `-c constraints.txt`, use it locally too — that file pins the versions CI validates, and omitting it resolves a different dependency set than the one your PR is tested against.

## Install from source

A CUDA-capable GPU is required for in-tree kernel tests. See [Prerequisites](../README.md#installation) for supported Python, PyTorch, CUDA, and TileLang versions.

```bash
git clone https://github.com/tile-ai/TileOPs
cd TileOPs
pip install -e . --group dev -c constraints.txt
pre-commit install
```

If CUDA and TileLang are already installed system-wide and the build fails while re-resolving them, skip build isolation:

```bash
PIP_NO_BUILD_ISOLATION=1 pip install -e . --group dev -c constraints.txt
```

The `dev` dependency group (pip 25.1 or later) adds the linters, pre-commit, pytest and its plugins, the references tests import (einops, flash-linear-attention, safetensors, transformers) and ninja for the PrivateUse1 test backend. The `bench` dependency group adds the baseline libraries the benchmarks compare against — see [Benchmarks](#benchmarks).

## Dev Docker image

The prebuilt dev image ships the whole stack — CUDA 13.2, PyTorch 2.14 (cu132), the TileLang release TileOPs declares, and the benchmark baselines — so nothing needs resolving locally:

```bash
docker run --rm -it --gpus all \
  -v "$(pwd)":/workspace -w /workspace \
  ghcr.io/tile-ai/tileops-dev:cuda13.2-torch2.14-tilelang0.1.16

# inside the container
pip install -e . --no-deps
python -m pytest -q tests -m smoke
```

`--no-deps` is deliberate: the image already carries the pinned stack, and letting pip resolve dependencies would replace it.

Tags follow `cuda<major.minor>-torch<major.minor>-tilelang<version>`, where `<version>` is the release [Prerequisites](../README.md#installation) names; pull that one rather than a floating tag. CI runs on the same software stack.

## SGLang dev image

For work on SGLang, the dev image tagged with an `sglang<version>-` prefix carries SGLang 1.0.1, PyTorch 2.15, TileLang 0.1.16 and TileOPs installed editable at `/workspace/TileOPs`:

```bash
docker run --rm -it --gpus all -v "$(pwd)":/workspace/TileOPs \
  ghcr.io/tile-ai/tileops-dev:sglang1.0.1-cuda13.2-torch2.15-tilelang0.1.16
```

Build the [serving images](../.github/serving/Dockerfile) from the repository root.
The build reads the TileLang pin from the local `pyproject.toml`. For either dev target,
set `TILEOPS_REF` to an upstream commit with the same pin. A commit ID also prevents
Docker from reusing a cached checkout of a moving branch.

```bash
docker build -f .github/serving/Dockerfile --target sglang \
  --build-arg TILEOPS_REF="$(git rev-parse origin/main)" -t tileops-sglang-dev .
```

## vLLM dev image

The `vllm` target installs TileOPs editable alongside vLLM 0.35.0 and PyTorch 2.14.0+cu132.
Build from the repository root and mount your working tree for local development.

```bash
docker build -f .github/serving/Dockerfile --target vllm \
  --build-arg TILEOPS_REF="$(git rev-parse origin/main)" -t tileops-vllm-dev .
docker run --rm -it --gpus all -v "$PWD":/workspace/TileOPs tileops-vllm-dev bash
```

The `vllm-ci` target leaves TileOPs uninstalled so each job can test a fresh wheel.
This example builds the current `main` and checks the imports.

```bash
docker build -f .github/serving/Dockerfile --target vllm-ci -t tileops-vllm-ci .
docker run --rm tileops-vllm-ci bash -ec '
  git clone --depth=1 --branch main https://github.com/tile-ai/TileOPs.git /tmp/TileOPs
  git -C /tmp/TileOPs rev-parse HEAD
  uv build --wheel --no-build-isolation /tmp/TileOPs -o /tmp/dist
  # Check the wheel against the frozen stack, including its own TileLang pin.
  env -u UV_OVERRIDE uv pip install /tmp/dist/*.whl
  python -c "import tileops, vllm"
'
```

Use `uv pip install` in all three images. Both pip and uv respect the frozen versions in
`/etc/tileops/constraints.txt`. Only uv applies `UV_OVERRIDE` to read
`/etc/tileops/overrides.txt`, which selects TileOPs' TileLang version and a compatible
Transformers version for each framework. Plain pip can fail to resolve the framework's
older TileLang pin. `pip check` still reports that mismatch.

The CI example unsets `UV_OVERRIDE` when installing the TileOPs wheel so the job fails
if the wheel requires a different TileLang version from the one in the image.

## Tests

Tests are tiered by marker. Pick the tier by how much you need to cover, not by how long you can wait:

| Command                                                   | Covers                                  |
| --------------------------------------------------------- | --------------------------------------- |
| `python -m pytest -q tests -m smoke`                      | Fast critical path. What every PR runs. |
| `python -m pytest -q tests -m "smoke or full"`            | Standard correctness coverage.          |
| `python -m pytest -q tests -m "smoke or full or nightly"` | Exhaustive and long-running cases.      |
| `python -m pytest -q tests`                               | Everything, including unmarked tests.   |

Narrow to one file or case the usual way — `python -m pytest -q tests/ops/test_gemm.py -k tuned`.

Two suites do not need a GPU and are worth running before pushing:

```bash
python -m pytest -q tests/test_validate_manifest.py   # manifest spec validator
python -m pytest -q benchmarks/tests                  # benchmark base-class contract
```

CI runs on SM90, so it skips every test marked `sm80`, `sm86` or `sm89`: those guard paths a device of that architecture selects. On such a device, run its group across tiers, for example on SM89:

```bash
python -m pytest -q tests -m sm89
```

A test that needs CUDA carries `cuda_only("cuda-generator")`, `cuda_only("cuda-graph")`, `cuda_only("cuda-kernel")` or `cuda_only("cuda-reference")`, according to what requires CUDA. Run the portable infrastructure tests and CUDA exclusion checks without a GPU using the PrivateUse1 backend (requires a host C++ compiler):

```bash
python -m pytest -q -p tests.privateuse1 --tileops-device=tileops_test tests benchmarks/tests --ignore=tests/ops
python -m pytest -q -p tests.privateuse1.target --tileops-device=tileops_test --tileops-target=tileops_test \
  -m smoke tests/ops tests/test_privateuse1.py
python -m pytest -q -p tests.privateuse1 --tileops-device=tileops_test --tileops-cuda-only-must-fail tests --ignore=tests/ops
python -m pytest -q -p tests.privateuse1.target --tileops-device=tileops_test --tileops-target=tileops_test \
  --tileops-cuda-only-must-fail tests/ops
```

The second command runs the `tests/ops` smoke tests under the `tileops_test` target, whose kernel for each op computes that op's reference on the test device. The last two run only the `cuda_only` tests. Unexpected passes, skips, fixture failures and errors unrelated to the required CUDA capability fail the check. Under the target, a test whose op call the target refuses is reported unvalidated rather than failed. Set `OMP_NUM_THREADS=1` when running these with `-n`: each worker otherwise starts a thread per core.

The `packaging` marker is separate from the tiers: its cases run against an installed wheel rather than a source checkout.

### CUDA Graph validation

[`tests/cuda_graph_contract.py`](../tests/cuda_graph_contract.py) lists the ops with qualified
calls. Each `cuda_graph(op=...)` test defines its supported shapes, dtypes and options; the
qualification does not extend to untested specializations or other ops. A test captures
through the file's `CapturedGraph`, which warms each call up on copies of its inputs and
refuses to replay until the test has changed every input it does not hold; `check_replay`
captures, renews, replays and checks one call. Run them on H200:

```bash
python -m pytest -q tests/ops -m cuda_graph
```

- Warm up with the intended options and any requested tuning before capture.
- Replay changes tensor contents at captured addresses. Changes to shapes, strides, dtypes, host metadata or dispatch options require a new graph.

## Lint

`pre-commit install` (above) runs the hooks on every commit. To check the whole tree as CI does:

```bash
pre-commit run --all-files
```

## Docstrings

Docstrings are the API reference on
[the docs site](https://tile-ai.github.io/TileOPs.github.io/), and mkdocstrings
renders them **as Markdown** — reStructuredText reaches the page as literal text.

Three docstrings per op, each answering one question:

| Docstring  | Answers             | Sections                                               |
| ---------- | ------------------- | ------------------------------------------------------ |
| the class  | what the op is      | prose: the formula, the shapes, when a kernel rebuilds |
| `__init__` | how to construct it | `Args:`                                                |
| `forward`  | how to call it      | `Args:`, `Returns:`, `Raises:`, `Example:` last        |

Both members need one: the page gives every member an entry, so a missing
docstring publishes a heading with nothing under it. Parameters go on `__init__`,
not in the class's `Args:`, and the example goes last in `forward` — a class
docstring renders above both signatures.

How to write each element:

| Element                | Write                                                              | Not                                                              |
| ---------------------- | ------------------------------------------------------------------ | ---------------------------------------------------------------- |
| Code example           | a fenced block inside `Example:`: ```` ```python linenums="1" ```` | `>>>` prompts — `>` is a Markdown blockquote                     |
| Tensor shape           | `$[B \\times M \\times K]$`                                        | `` `[B, M, K]` ``                                                |
| Formula                | `$d_i = a_i \\mathbin{@} b_i$`, or `$$…$$` on its own line         | `.. math::`                                                      |
| Four or more variants  | a table                                                            | an indented bullet list, which Markdown folds into one paragraph |
| Callout                | `!!! note "Title"`, body indented four spaces                      | `.. note::`                                                      |
| Cross-reference        | `` `torch.nn.functional.rms_norm` ``                               | `:func:` and the other roles                                     |
| Identifier, path, flag | inline code                                                        | math                                                             |

Two that bite:

- **Double every backslash.** A docstring is a regular string literal, so
  `\\times` is a tab followed by `imes`. Write `\\\\times`, or make the docstring raw.
- **A shape is a product of dimensions.** `` `(flops, bytes)` `` is a return pair
  and stays code.

[`bmm.py`](../src/tileops/_ops/gemm/bmm.py) carries all of it and is the one to copy
from. The `op-docstrings-lint` pre-commit hook fails a missing docstring,
reStructuredText, or an `Args:` left on a class.

## Benchmarks

Benchmarks compare against external baselines, which the `bench` dependency group pulls in. vLLM pins an older TileLang than TileOPs and caps transformers below the `dev` group's pin, and only uv can replace those pins:

```bash
UV_NO_BUILD_ISOLATION=1 uv pip install -e . --group dev --group bench \
  -c constraints.txt --override .github/runner/overrides.txt
```

FlashAttention-3 is not on PyPI and no FlashAttention-2 release builds against PyTorch 2.14, so neither is in the group. Build both from the Dockerfile's `FLASH_ATTENTION_GIT_SHA` (FA3 from `hopper/`), or use the dev image.

`UV_NO_BUILD_ISOLATION=1` is required here: several baselines build against the installed PyTorch, and an isolated build environment would fetch a different one.

Prefer the dev Docker image, which carries FlashAttention-2/3, flash-linear-attention, vLLM and flashinfer prebuilt against its own CUDA and PyTorch — the FA3 build in particular takes a long time from source.

```bash
python -m pytest benchmarks/            # all benchmarks
python -m pytest benchmarks/ops/bench_gqa.py -q
```

Benchmark reporting rules and tolerances are in [design/testing.md](design/testing.md).

## Packaging check

To build the wheel and check its metadata:

```bash
pip install build twine
python -m build
twine check dist/*
```

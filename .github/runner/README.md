# Runner and dev images

Multi-stage images for the self-hosted GPU runner and for local development. They bake a
tilelang wheel plus the test/benchmark stack onto a public CUDA base, so CI never recompiles
tilelang per PR.

Built **manually on a GPU host** — never in CI. Three packages are built from the same layers,
and the package name says who uses the image:

| Package                             | Target     | Used by                               |
| ----------------------------------- | ---------- | ------------------------------------- |
| `ghcr.io/tile-ai/tileops-ci-runner` | `final`    | CI runners; carries the Actions agent |
| `ghcr.io/tile-ai/tileops-dev`       | `tilelang` | Local development; no agent           |
| `ghcr.io/tile-ai/tileops-release`   | `release`  | Users; tileops + tilefoundry releases |

The runner and dev images share one tag, naming the three versions that decide what they can run:

```
cuda<major.minor>-torch<major.minor>-tilelang<version>
```

`<version>` is the tilelang release `constraints.txt` pins, the one a PyPI install of tileops
resolves. The `ARG` block in the Dockerfile lists the other options, with defaults.

The release tag prefixes it with `tileops<version>-tilefoundry<version>-`. The `release` target
builds only when the published tileops declares the tilelang and torch `constraints.txt` names;
until then, skip its build, verify and push lines below.

The [serving Dockerfile](../serving/Dockerfile) builds separate [SGLang](../../docs/development.md#sglang-dev-image)
and [vLLM](../../docs/development.md#vllm-dev-image) images. The SGLang dev tag uses the
prefix `sglang<version>-`, for example `sglang1.0.1-cuda13.2-torch2.15-tilelang0.1.16`.

## Build and roll out

Needs a GPU host with a CUDA 13.2-capable driver and `nvcc`, Docker with BuildKit, and the
GitHub CLI (`gh`). Run from the repository root; the context must contain `constraints.txt`,
`constraints-runner-lock.txt`, `scripts/ci/`, `.github/runner/overrides.txt`, and
`.github/runner/entrypoint.sh`.

```bash
TAG=cuda13.2-torch2.14-tilelang$(sed -n 's/^tilelang==\([^ ]*\).*/\1/p' constraints.txt)
IMG=ghcr.io/tile-ai/tileops-ci-runner:$TAG
DEV=ghcr.io/tile-ai/tileops-dev:$TAG
TILEOPS_VERSION=$(gh release view -R tile-ai/TileOPs --json tagName -q .tagName | sed 's/^v//')
TILEFOUNDRY_VERSION=$(gh release view -R tile-ai/TileFoundry --json tagName -q .tagName | sed 's/^v//')
REL=ghcr.io/tile-ai/tileops-release:tileops$TILEOPS_VERSION-tilefoundry$TILEFOUNDRY_VERSION-$TAG

# 1. Build the images. Each later one reuses the earlier layers.
DOCKER_BUILDKIT=1 docker build -f .github/runner/Dockerfile --target final \
  --provenance=false --sbom=false \
  --build-arg TILEOPS_RUNNER_IMAGE="$IMG" -t "$IMG" .
DOCKER_BUILDKIT=1 docker build -f .github/runner/Dockerfile --target tilelang \
  --provenance=false --sbom=false \
  --build-arg TILEOPS_RUNNER_IMAGE="$DEV" -t "$DEV" .
DOCKER_BUILDKIT=1 docker build -f .github/runner/Dockerfile --target release \
  --provenance=false --sbom=false \
  --build-arg TILEOPS_VERSION="$TILEOPS_VERSION" --build-arg TILEFOUNDRY_VERSION="$TILEFOUNDRY_VERSION" \
  --build-arg TILEOPS_RUNNER_IMAGE="$REL" -t "$REL" .

# 2. Verify on GPU (the build already ran the GPU-free stack check).
docker run --rm --gpus all -v "$PWD:/src" "$IMG" python /src/scripts/ci/verify_runner_image.py
docker run --rm --gpus all -v "$PWD:/src" "$DEV" python /src/scripts/ci/verify_runner_image.py
scripts/verify_release_image.sh --no-pull --image "$REL"

# 3. Smoke-test against a checkout.
docker run --rm --gpus all -v "$PWD:/src" -w /src --user root "$IMG" \
  bash -c 'scripts/ci/install_tileops.sh && pytest -m smoke'

# 4. Push.
docker push "$IMG"
docker push "$DEV"
docker push "$REL"
```

**Point the runners at the new tag** — a maintainer task outside this repository. Merging a
TileOPs PR only changes the recipe; the live runners keep their image until this happens.

**Pass the digest to the runner.** The tag is a moving name; the digest is what identifies the
image a night's numbers were produced on, and a container cannot read its own. The host that
starts the runner reads it once and passes it in:

```bash
DIGEST="$(docker image inspect "$IMG" --format '{{index .RepoDigests 0}}')"
docker run ... -e TILEOPS_RUNNER_IMAGE="$IMG" -e TILEOPS_RUNNER_IMAGE_DIGEST="${DIGEST#*@}" ...
```

`scripts/ci/collect_env.py` records it, and the published `meta.json` carries it beside the tag.
Without it the nightly still publishes; the snapshot simply cannot say which image it ran on.

What the flags are for:

- `--user root` — `final` runs as `ci-runner`, which cannot write the editable install's
  `src/tileops.egg-info` into a bind mount owned by the host user. `--target tilelang` sets no
  user and needs no override.
- `--provenance=false --sbom=false` — keeps the tag one manifest. BuildKit's default
  attestations add two untagged versions per tag and nothing reads them.
- `--build-arg TILEOPS_RUNNER_IMAGE` — bakes the tag in, so a run reports which image produced
  it; the registry cannot answer that later. `-e TILEOPS_RUNNER_IMAGE=<tag>` overrides it for an
  image built before this. With neither, the nightly reports the image as unknown.
- `--target runtime`, `--target fa2`, … — build an earlier stage to debug.

## Bump tilelang

1. Update `tilelang` in `pyproject.toml`, `constraints.txt` and `.github/runner/overrides.txt`.
   Drop the runner override when its vLLM version pins the same TileLang release.
1. Regenerate `constraints-runner-lock.txt` and rebuild the runner under a new tag.
   The constraints invalidate the first layer. The runner Dockerfile needs no edit.
1. Rebuild the `sglang`, `vllm` and `vllm-ci` targets in the [serving Dockerfile](../serving/Dockerfile)
   from the updated repository root. They generate their TileLang override from `pyproject.toml`.
   Use a `TILEOPS_REF` with the same pin for both dev images.
1. Update the image tags in [the development guide](../../docs/development.md#dev-docker-image)
   and the examples above.

## Pinning

Four files. `PIP_CONSTRAINT` and `UV_CONSTRAINT` hand the middle two to every install in the
build; `UV_OVERRIDE` hands `overrides.txt` to every `uv pip install`.

| File                          | Written by | Holds                                                    |
| ----------------------------- | ---------- | -------------------------------------------------------- |
| `requirements.in`             | by hand    | Direct requirements, for the lock compile alone.         |
| `constraints.txt`             | by hand    | Chosen versions and why. Also used by the CPU preflight. |
| `constraints-runner-lock.txt` | generated  | The transitive closure of both.                          |
| `overrides.txt`               | by hand    | Pins replacing a dependency's own; each a known gap.     |

The lock is what makes a version stick: an install that would move a settled version fails the
build instead of winning silently. After changing a version or a requirement, regenerate it with
the `uv pip compile` command in its own header and read the diff.

`verify_runtime_stack.py` fails the build on any unmet requirement outside `overrides.txt` and
flag_gems' named pins.

## Runner registration

`entrypoint.sh` registers an ephemeral runner — one job per container — and deregisters on
exit. It strips `RUNNER_TOKEN` from the environment before the runner starts, so jobs cannot
read it.

The image expects a cache directory bind-mounted at `/ci-cache`; `TILELANG_CACHE_DIR`,
`TRITON_CACHE_DIR` and friends point under it and are pre-created, so the container also works
unmounted. Which labels a runner registers with, and how the pools are provisioned, is a
maintainer task outside this repository.

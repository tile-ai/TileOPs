# syntax=docker/dockerfile:1.7
# Build and usage: docs/development.md.
ARG BASE_IMAGE=nvidia/cuda:13.2.1-devel-ubuntu22.04

# TileLang and FlashInfer need nvcc at runtime.
FROM ${BASE_IMAGE} AS base
ARG DEBIAN_FRONTEND=noninteractive
ENV PIP_NO_CACHE_DIR=1 PIP_BREAK_SYSTEM_PACKAGES=1
# Python 3.12 requires a PPA on Ubuntu 22.04.
RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        software-properties-common ca-certificates gnupg \
    && add-apt-repository -y ppa:deadsnakes/ppa \
    && apt-get update \
    && apt-get install -y --no-install-recommends \
        python3.12 python3.12-dev python3.12-venv git build-essential \
    && apt-get purge -y --auto-remove software-properties-common \
    && apt-get clean && rm -rf /var/lib/apt/lists/* \
    && python3.12 -m ensurepip --upgrade \
    && ln -s /usr/bin/python3.12 /usr/local/bin/python3 \
    && ln -s /usr/bin/python3.12 /usr/local/bin/python
RUN python -m pip install --upgrade pip "uv>=0.14"
ENV UV_PIP_SYSTEM_PYTHON=1 UV_BREAK_SYSTEM_PACKAGES=1 UV_NO_CACHE=1 \
    UV_INDEX_URL=https://download.pytorch.org/whl/cu132 \
    UV_EXTRA_INDEX_URL=https://pypi.org/simple \
    UV_INDEX_STRATEGY=unsafe-best-match \
    UV_OVERRIDE=/etc/tileops/overrides.txt \
    CUDA_HOME=/usr/local/cuda PATH=/usr/local/cuda/bin:${PATH}

# Both engines pin an older TileLang. Follow the exact runtime pin in this build context.
RUN --mount=type=bind,source=pyproject.toml,target=/tmp/pyproject.toml python - <<'EOF'
import tomllib
from pathlib import Path

deps = tomllib.loads(Path("/tmp/pyproject.toml").read_text())["project"]["dependencies"]
pin, = (dep for dep in deps if dep.startswith("tilelang=="))
out = Path("/etc/tileops/overrides.txt")
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(pin + "\n")
EOF
# Autotuning uses CUPTI. Let the framework choose cuda-bindings.
RUN uv pip install --no-deps cupti-python==13.2.0

# Only development targets need a checkout. Pass a commit to refresh the cached layer.
FROM base AS checkout
ARG TILEOPS_REPO=https://github.com/tile-ai/TileOPs.git
ARG TILEOPS_REF=main
RUN git clone "${TILEOPS_REPO}" /workspace/TileOPs \
    && git -C /workspace/TileOPs checkout "${TILEOPS_REF}"

FROM base AS sglang
ARG SGLANG_VERSION=1.0.1
# SGLang's transformers pin takes precedence over the TileOPs dev group.
RUN echo 'transformers==5.19.0' >> "$UV_OVERRIDE" \
    && uv pip install "sglang==${SGLANG_VERSION}"
COPY --from=checkout /workspace/TileOPs /workspace/TileOPs
WORKDIR /workspace/TileOPs
RUN uv pip install "sglang==${SGLANG_VERSION}" -e . --group pyproject.toml:dev
RUN python - <<'EOF'
import importlib.metadata as md, os
import cupti, tilelang, tileops, torch, transformers
want = {"torch": "2.15.0+cu132", "transformers": "5.19.0", "sglang": os.environ["SGLANG_VERSION"]}
assert {name: md.version(name) for name in want} == want
assert torch.version.cuda == "13.2"
assert "tilelang==" + md.version("tilelang") in md.requires("tileops")
EOF
RUN uv pip freeze --exclude-editable > /etc/tileops/constraints.txt
# Later installs keep these versions. pip honours the constraints and ignores UV_OVERRIDE.
ENV UV_CONSTRAINT=/etc/tileops/constraints.txt PIP_CONSTRAINT=/etc/tileops/constraints.txt

FROM base AS vllm-runtime
ENV VLLM_NO_USAGE_STATS=1
ARG VLLM_VERSION=0.35.0
# TorchCodec needs FFmpeg. vLLM caps transformers below the TileOPs dev pin.
RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg \
    && apt-get clean && rm -rf /var/lib/apt/lists/*
RUN echo 'transformers==5.22.2' >> "$UV_OVERRIDE" \
    && uv pip install "vllm==${VLLM_VERSION}" "torchcodec==0.16.0+cu132" \
        "setuptools>=77" "setuptools-scm>=8" wheel
RUN python - <<'EOF'
import importlib.metadata as md, os
from pathlib import Path
import cupti, tilelang, torch, torchcodec, transformers, vllm
want = {"torch": "2.14.0+cu132", "transformers": "5.22.2",
        "vllm": os.environ["VLLM_VERSION"], "flashinfer-python": "0.7.6.post1"}
assert {name: md.version(name) for name in want} == want
assert torch.version.cuda == "13.2"
assert "tilelang==" + md.version("tilelang") in Path(os.environ["UV_OVERRIDE"]).read_text().splitlines()
EOF

# CI builds its wheel from a fresh checkout at job time.
FROM vllm-runtime AS vllm-ci
RUN uv pip freeze --exclude-editable > /etc/tileops/constraints.txt
ENV UV_CONSTRAINT=/etc/tileops/constraints.txt PIP_CONSTRAINT=/etc/tileops/constraints.txt

FROM vllm-runtime AS vllm
COPY --from=checkout /workspace/TileOPs /workspace/TileOPs
WORKDIR /workspace/TileOPs
RUN uv pip install "vllm==${VLLM_VERSION}" -e . --group pyproject.toml:dev
RUN python - <<'EOF'
import importlib.metadata as md
import tileops, vllm
assert "tilelang==" + md.version("tilelang") in md.requires("tileops"), md.requires("tileops")
EOF
RUN uv pip freeze --exclude-editable > /etc/tileops/constraints.txt
ENV UV_CONSTRAINT=/etc/tileops/constraints.txt PIP_CONSTRAINT=/etc/tileops/constraints.txt

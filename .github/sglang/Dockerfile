# syntax=docker/dockerfile:1.7
# Build and usage: docs/development.md.
ARG BASE_IMAGE=nvidia/cuda:13.2.1-devel-ubuntu22.04

# TileLang and FlashInfer need nvcc at runtime.
FROM ${BASE_IMAGE}
ARG DEBIAN_FRONTEND=noninteractive
ENV PIP_NO_CACHE_DIR=1 PIP_BREAK_SYSTEM_PACKAGES=1
# Python 3.12 requires a PPA on Ubuntu 22.04. The CI runner agent, mounted at run time, needs ICU.
RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        software-properties-common ca-certificates gnupg \
    && add-apt-repository -y ppa:deadsnakes/ppa \
    && apt-get update \
    && apt-get install -y --no-install-recommends \
        python3.12 python3.12-dev python3.12-venv git build-essential libicu70 \
    && apt-get purge -y --auto-remove software-properties-common \
    && apt-get clean && rm -rf /var/lib/apt/lists/* \
    && python3.12 -m ensurepip --upgrade \
    && ln -s /usr/bin/python3.12 /usr/local/bin/python3 \
    && ln -s /usr/bin/python3.12 /usr/local/bin/python
RUN python -m pip install --upgrade pip "uv>=0.14"
COPY overrides.txt /etc/tileops/overrides.txt
ENV UV_PIP_SYSTEM_PYTHON=1 UV_BREAK_SYSTEM_PACKAGES=1 UV_NO_CACHE=1 \
    UV_INDEX_URL=https://download.pytorch.org/whl/cu132 \
    UV_EXTRA_INDEX_URL=https://pypi.org/simple \
    UV_INDEX_STRATEGY=unsafe-best-match \
    UV_OVERRIDE=/etc/tileops/overrides.txt \
    CUDA_HOME=/usr/local/cuda PATH=/usr/local/cuda/bin:${PATH}

ARG SGLANG_VERSION=1.0.1
RUN uv pip install "sglang==${SGLANG_VERSION}"
ARG TILEOPS_REPO=https://github.com/tile-ai/TileOPs.git
# Cached builds do not refresh branch refs.
ARG TILEOPS_REF=main
RUN git clone "${TILEOPS_REPO}" /workspace/TileOPs \
    && git -C /workspace/TileOPs checkout "${TILEOPS_REF}"
WORKDIR /workspace/TileOPs
# setuptools-scm: CI installs TileOPs without build isolation.
RUN uv pip install "sglang==${SGLANG_VERSION}" setuptools-scm -e . -e ./targets/nvidia/h200 \
        --group pyproject.toml:dev
# Autotuning times kernels through CUPTI. --no-deps keeps torch's cuda-bindings pin.
RUN uv pip install --no-deps cupti-python==13.2.0
RUN python - <<'EOF'
import importlib.metadata as md, os
import cupti, tilelang, tileops, torch, transformers
want = {"torch": "2.15.0+cu132", "tilelang": "0.1.16", "transformers": "5.19.0",
        "sglang": os.environ["SGLANG_VERSION"]}
got = {name: md.version(name) for name in want}
assert got == want, got
assert torch.version.cuda == "13.2", torch.version.cuda
print(got, "tileops", md.version("tileops"))
EOF
RUN uv pip freeze --exclude-editable > /etc/tileops/constraints.txt
# Later installs keep these versions. pip honours the constraints but not UV_OVERRIDE.
ENV UV_CONSTRAINT=/etc/tileops/constraints.txt PIP_CONSTRAINT=/etc/tileops/constraints.txt

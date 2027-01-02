# tileops-sglang

An SGLang 1.0.1 plugin that runs TileOPs models' forward steps. SGLang keeps tokenization, weight
loading, scheduling, sampling and streaming.

| Checkpoint             | Adapter                                                                         |
| ---------------------- | ------------------------------------------------------------------------------- |
| Qwen3.8-27B, text only | [`models/qwen3_8.py`](src/tileops_sglang/models/qwen3_8.py)                     |
| DeepSeek-V4-Flash      | [`models/deepseek_v4_flash.py`](src/tileops_sglang/models/deepseek_v4_flash.py) |

## Install

In the [SGLang dev image](../../docs/development.md#sglang-dev-image), which has TileOPs installed
editable, from the repository root:

```bash
uv pip install -e integrations/sglang
```

Use `uv pip`: plain pip ignores the image's `UV_OVERRIDE` and fails on SGLang's TileLang pin.

The plugin replaces SGLang's model of the same architecture. Under any other SGLang version, the
server stops at startup.

## Serve

For Qwen3.8-27B:

```bash
sglang serve \
  --model-path <Qwen3.8-27B> \
  --json-model-override-args '{"language_model_only": true}' \
  --page-size 64 \
  --disable-prefill-cuda-graph \
  --disable-radix-cache \
  --chunked-prefill-size 8192 \
  --max-running-requests 1
```

The adapter of another model gives its command. To serve SGLang's own model instead, set
`SGLANG_PLUGINS=none`.

New request shapes compile kernels, which can take minutes. In a container, keep the
[kernel cache](../../docs/stability.md#caching-and-logging) on a volume, so that a restart does not
compile them again.

## Limits

The models compute causal attention over token ids, on one GPU, and their weights stay fixed while
the server runs. A setting known to need more of a model stops the server at startup, and such a
request gets an error; both are named. Settings outside a model's launch command are untested.

## Test

On the CPU, after [Install](#install):

```bash
pytest integrations/sglang/tests
```

# tileops-sglang

An SGLang 1.0.1 plugin that runs TileOPs models' forward steps. SGLang keeps weight loading,
scheduling, sampling, and the KV cache and state pools.

| Architecture                      | Checkpoint             |
| --------------------------------- | ---------------------- |
| `Qwen3_5ForConditionalGeneration` | Qwen3.8-27B, text only |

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

| Flag                                                         | Why                                                  |
| ------------------------------------------------------------ | ---------------------------------------------------- |
| `--json-model-override-args '{"language_model_only": true}'` | Text only: SGLang builds no vision tower.            |
| `--page-size 64`                                             | The model reads 64-token pages of SGLang's KV cache. |
| `--disable-prefill-cuda-graph`                               | The model is checked under a decode CUDA graph only. |
| `--disable-radix-cache`                                      | The model writes no prefix-cache state snapshots.    |
| `--chunked-prefill-size 8192`                                | Prefills long prompts faster than in one call.       |
| `--max-running-requests 1`                                   | The model runs one request at a time.                |

The first request of a new prompt length compiles kernels, which takes one to two minutes. Prompts
longer than a chunk share the full chunks' kernels, so only the length of their last chunk counts.
The kernels are cached under `TILELANG_CACHE_DIR`, by default `~/.tilelang/cache`. In a container,
put that directory on a volume: a restart then compiles nothing it has compiled before.

To serve SGLang's own model instead, set `SGLANG_PLUGINS=none`.

## Limits

The server refuses at startup:

- tensor or pipeline parallelism;
- a page size other than 64 or a running-request limit other than 1;
- a prefill CUDA graph, a breakable decode CUDA graph or the radix cache;
- unified memory, speculative decoding, multi-item scoring or embedding serving;
- model overrides other than `language_model_only`.

It refuses requests with input embeddings or a bidirectional prompt prefix.

## Test

On the CPU, after [Install](#install):

```bash
pytest integrations/sglang/tests
```

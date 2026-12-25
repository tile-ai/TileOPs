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
  --page-size 1 \
  --disable-prefill-cuda-graph \
  --disable-radix-cache \
  --chunked-prefill-size -1 \
  --max-running-requests 1
```

| Flag                                                         | Why                                                   |
| ------------------------------------------------------------ | ----------------------------------------------------- |
| `--json-model-override-args '{"language_model_only": true}'` | Text only: SGLang builds no vision tower.             |
| `--page-size 1`                                              | The model reads the KV cache one token per page.      |
| `--disable-prefill-cuda-graph`                               | The model is checked under a decode CUDA graph only.  |
| `--disable-radix-cache`                                      | The model writes no prefix-cache state snapshots.     |
| `--chunked-prefill-size -1`                                  | The configuration checked against SGLang's own model. |
| `--max-running-requests 1`                                   | The model runs one request at a time.                 |

Startup builds the kernels that serve every prompt length. The first request of each new prompt length still compiles the others, which takes minutes.

To serve SGLang's own model instead, set `SGLANG_PLUGINS=none`.

## Limits

The server refuses at startup:

- tensor or pipeline parallelism;
- a page size or running-request limit other than 1;
- a prefill CUDA graph, a breakable decode CUDA graph or the radix cache;
- unified memory, speculative decoding, multi-item scoring or embedding serving;
- model overrides other than `language_model_only`.

It refuses requests with input embeddings or a bidirectional prompt prefix.

## Test

On the CPU, after [Install](#install):

```bash
pytest integrations/sglang/tests
```

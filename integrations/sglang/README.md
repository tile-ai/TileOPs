# tileops-sglang

An SGLang 1.0.1 plugin that runs TileOPs models' forward steps. SGLang keeps tokenization, weight
loading, scheduling, sampling and streaming.

| Architecture                      | Checkpoint             | KV cache and states     |
| --------------------------------- | ---------------------- | ----------------------- |
| `Qwen3_5ForConditionalGeneration` | Qwen3.8-27B, text only | SGLang's pools          |
| `DeepseekV4ForCausalLM`           | DeepSeek-V4-Flash      | The model's, in TileOPs |

## Install

In the [SGLang dev image](../../docs/development.md#sglang-dev-image), which has TileOPs installed
editable, from the repository root:

```bash
uv pip install -e integrations/sglang
```

Use `uv pip`: plain pip ignores the image's `UV_OVERRIDE` and fails on SGLang's TileLang pin.

The plugin replaces SGLang's model of the same architecture. Under any other SGLang version, the
server stops at startup. `--use-ray` is not supported: SGLang's Ray scheduler actors load no
plugins, so its own model runs, behind the plugin's checks of requests.

## Serve

To serve SGLang's own model instead, set `SGLANG_PLUGINS=none`.

### Qwen3.8-27B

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
In a container, keep the [kernel cache](../../docs/stability.md#caching-and-logging) on a volume, so a
restart does not compile them again.

### DeepSeek-V4-Flash

```bash
sglang serve \
  --model-path <DeepSeek-V4-Flash> \
  --json-model-override-args '{"num_hidden_layers": 10}' \
  --disable-radix-cache \
  --disable-decode-cuda-graph \
  --disable-prefill-cuda-graph \
  --disable-flashinfer-autotune \
  --max-running-requests 32 \
  --context-length 8192 \
  --chunked-prefill-size 1024 \
  --max-total-tokens 262144 \
  --swa-full-tokens-ratio 0.25 \
  --watchdog-timeout 3600
```

| Flag                                                     | Why                                                                                                 |
| -------------------------------------------------------- | --------------------------------------------------------------------------------------------------- |
| `--json-model-override-args '{"num_hidden_layers": 10}'` | Runs the first layers only, which does not give useful text: the whole model does not fit one H200. |
| `--disable-radix-cache`                                  | The model shares no prefixes between requests.                                                      |
| `--disable-decode-cuda-graph`                            | The model captures its decode steps in CUDA graphs of its own.                                      |
| `--disable-prefill-cuda-graph`                           | A prompt's chunks run without a graph.                                                              |
| `--disable-flashinfer-autotune`                          | It tunes SGLang's kernels by a decode step of no request, which the model cannot run.               |
| `--max-running-requests 32`                              | The requests the model's cache holds, allocated at startup; SGLang's default is 256.                |
| `--context-length 8192`                                  | The tokens it holds of each, a multiple of 128; the default is the model's 1M.                      |
| `--chunked-prefill-size 1024`                            | Long prompts share the kernels of a full chunk.                                                     |
| `--max-total-tokens 262144`                              | Requests times context. SGLang admits requests by its own KV pool, allocated but not used.          |
| `--swa-full-tokens-ratio 0.25`                           | Sizes the sliding-window part of that pool, which limits admission too.                             |
| `--watchdog-timeout 3600`                                | SGLang stops a server whose step takes longer, and compiling can take minutes.                      |

The first chunk of each new length and the first decode step of each new number of requests compile
kernels, which takes minutes while every request waits. Keep the kernel cache, as above.

## Limits

With Qwen3.8-27B, the server refuses at startup:

- tensor or pipeline parallelism;
- a page size other than 64 or a running-request limit other than 1;
- a prefill CUDA graph, a breakable decode CUDA graph or the radix cache;
- unified memory, speculative decoding, multi-item scoring or embedding serving;
- SGLang's Rust server, which would skip the plugin's checks of requests;
- model overrides other than `language_model_only`.

With DeepSeek-V4-Flash, the server refuses at startup:

- SGLang's CUDA graphs, FlashInfer autotuning or the radix cache;
- a context length that is not a multiple of 128;
- model overrides other than `num_hidden_layers`;
- SGLang's Rust server, as above;
- settings that ask something else of the model, such as parallelism, speculative decoding or LoRA:
  all but those in `_SERVED` of `models/deepseek_v4_flash.py`;
- the engine settings in `_REFUSED` there, such as more than one tokenizer worker, mixed chunks or
  streaming sessions.

With either model, it refuses requests with input embeddings, of the whole prompt or of single
tokens, or a bidirectional prompt prefix, and updates of the weights while it runs. With
DeepSeek-V4-Flash it also refuses requests for logprobs with a `logprob_start_len`, whose positions
may lie in the prompt, or for logits at chosen prompt positions.

## Test

On the CPU, after [Install](#install):

```bash
pytest integrations/sglang/tests
```

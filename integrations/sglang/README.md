# tileops-sglang

An SGLang plugin that serves TileOPs models: SGLang schedules, samples and keeps the KV cache and
recurrent states; TileOPs computes each forward step from the embedding to the LM head.

Installed next to SGLang 1.0.1, it replaces SGLang's `Qwen3_5ForConditionalGeneration` (Qwen3.8-27B,
text only) through the `sglang.srt.plugins` entry point. Set `SGLANG_PLUGINS` to a list without
`tileops` to serve SGLang's own model instead.

Supported: one GPU (TP=1), one request at a time, bfloat16 weights and KV cache, page size 1, no
CUDA graph, no radix cache, causal text generation from token ids. The model refuses other
server settings at startup, and requests with input embeddings or a bidirectional prefix.

```
sglang serve --model-path <Qwen3.8-27B> --json-model-override-args '{"language_model_only": true}' \
  --page-size 1 --disable-decode-cuda-graph --disable-prefill-cuda-graph --disable-radix-cache \
  --chunked-prefill-size -1 --max-running-requests 1
```

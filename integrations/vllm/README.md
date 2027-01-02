# tileops-vllm

Serve the TileOPs Qwen3.8-27B text decoder using vLLM 0.35.0. The separate
wheel registers `TileOpsQwen3_8ForCausalLM` through `vllm.general_plugins`.
Omit `hf_overrides` below to run the native checkpoint architecture.
The LM head follows vLLM's generation dtype (BF16 by default). To request
FP32 logits as in the earlier adapter, add `"head_dtype": "float32"` to
`hf_overrides` in both runs. The decoder reads its settings from the checkpoint.

## Run

Use the [vLLM development image](../../docs/development.md#vllm-dev-image) with this
checkout of TileOPs. The image resolves the different TileLang pins in vLLM
and TileOPs. From the repository root inside the container, run

```bash
uv pip install --no-deps ./integrations/vllm
export VLLM_SSM_CONV_STATE_LAYOUT=DS
```

If you restrict plugin discovery with `VLLM_PLUGINS`, include `tileops`.
Save the following as a Python script and point `model` at the checkpoint.

```python
from vllm import LLM, SamplingParams

if __name__ == "__main__":
    llm = LLM(
        model="/model",
        hf_overrides={"architectures": ["TileOpsQwen3_8ForCausalLM"]},
        language_model_only=True,
        dtype="bfloat16",
        attention_config={"backend": "FLASH_ATTN"},
        mamba_ssm_cache_dtype="float32",
        kv_cache_memory_bytes=1 << 30,
        enable_prefix_caching=False,
        enforce_eager=True,
        max_num_seqs=1,
        max_model_len=2048,
        max_num_batched_tokens=2048,
        gpu_memory_utilization=0.63,
        enable_flashinfer_autotune=False,
        seed=42,
    )
    params = SamplingParams(temperature=0, max_tokens=48)
    result = llm.generate(["The capital of France is"], params)
    print(result[0].outputs[0].text)
```

## Decode CUDA graph

For single-request decode, define the following settings before constructing
the engine. In the example above, replace `enforce_eager=True,` with
`**decode_graph,` and keep the other arguments unchanged.

```python
decode_graph = {
    "enforce_eager": False,
    "compilation_config": {
        "mode": 0,
        "cudagraph_mode": "FULL_DECODE_ONLY",
        "decode_cudagraph_capture_request_sizes": [1],
    },
}
```

vLLM owns capture and replay. This configuration disables torch.compile and
keeps the first prompt chunk eager, even for one token. To check replay,
compare greedy token IDs and logprobs with the same TileOPs model in eager
mode. Include one-token prompts, a repeated request and a generation that
crosses a KV page.

## Execution and limits

vLLM loads weights, schedules requests, allocates cache pages and samples
tokens. The adapter declares 16 attention and 48 GDN cache layers. On each
forward it builds a TileOPs `Step` and per-layer state views, runs the
decoder's `_hidden_states` and exposes the LM head through `compute_logits`.

- **GQA.** FlashAttention supplies the cache layout and metadata. TileOPs
  reads interleaved K/V views with the original block table. vLLM's
  FlashAttention writer skips padding slots in both execution modes.
- **GDN.** The adapter uses vLLM's GDN prefill count to select the cache
  path. Eager prefill uses a view of each active slot and clears it at
  position zero. This includes one-token prompts, even though TileOPs
  uses single-token kernels for them. Decode uses the BF16 convolution
  and FP32 recurrent state pools with their original strides and GPU
  slot indices in both execution modes.
- **Memory.** Set an explicit cache budget. Dummy profiling has no live
  GDN slots and skips the decoder. The example uses 1 GiB for a 2048-token
  context on one H200.

This path supports dense BF16 text inference on one CUDA GPU (TP1, PP1).
Prefix caching, ReplaySSM, speculation, LoRA, quantization and prompt
embeddings are unsupported.

## Serving benchmark

Use a full Git checkout in the vLLM development image with one idle H200
and at least 96 GiB free. Mount the checkpoint at `/models/Qwen3.8-27B`.
From the repository root, run

```bash
python -m pip install --no-deps --no-build-isolation -e . -e ./targets/nvidia/h200 ./integrations/vllm
python scripts/serving_benchmark.py --target vllm-qwen3.8-27b \
  --model-root /models --output-dir serving_out
```

The benchmark starts the TileOPs and native servers in sequence. Both use
BF16 weights, FP32 logits, a 24 GiB cache budget, 8192-token prefill chunks
and a single-request decode graph. Prefix caching is off. Each workload
runs once cold and five more times. The native model scores the generated
tokens, including cases with 831, 832 and 833 prompt tokens around the
832-token KV page boundary.

Check `serving_out/report.md` for correctness and eligible timings.
`result.json` and both server logs contain the underlying measurements.
In the manual Serving workflow, `include_vllm` adds a `serving-vllm` runner
with the same environment and `TILEOPS_MODEL_ROOT` set to the checkpoint
parent directory.

## Tests

After installing the wheel and pytest, run
`python -m pytest -q integrations/vllm/tests`. The tests use synthetic
caches and require no checkpoint. CUDA tests cover graph replay with
changing state slots and KV writes across padded pages. For a native
vLLM reference, omit the architecture override in the example above.

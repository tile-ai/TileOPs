# tileops-vllm

Serve the TileOPs Qwen3.8-27B text decoder using vLLM 0.35.0. The separate
wheel registers `TileOpsQwen3_8ForCausalLM` through `vllm.general_plugins`.
Omit `hf_overrides` below to run the native checkpoint architecture.
The LM head follows vLLM's generation dtype, BF16 by default. For FP32 logits,
add `"head_dtype": "float32"` to `hf_overrides`.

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
keeps prefill eager.

## Limits

The plugin serves dense BF16 text inference on one CUDA GPU, one request at a time. Prefix
caching, ReplaySSM, speculative decoding, LoRA, quantization and prompt embeddings are
unsupported. The cache budget must be explicit, because vLLM's memory profiling runs without
GDN state; the example's 1 GiB holds a 2048-token context.

## Tests

After installing the wheel and pytest, run
`python -m pytest -q integrations/vllm/tests`. The tests need no checkpoint.

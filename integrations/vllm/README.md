# tileops-vllm

Serve the TileOPs Qwen3.8-27B text decoder using vLLM 0.35.0. The separate
wheel registers `TileOpsQwen3_8ForCausalLM` through `vllm.general_plugins`.
Omit `hf_overrides` below to run the native checkpoint architecture.
Only the `architectures` override is supported. The decoder reads all other
settings from the checkpoint.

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

## Execution and limits

vLLM loads weights, schedules requests, allocates cache pages and samples
tokens. The adapter declares 16 attention and 48 GDN cache layers. On each
forward it builds a TileOPs `Step` and per-layer state views, runs the
decoder's `_hidden_states` and exposes the LM head through `compute_logits`.

- **GQA.** FlashAttention supplies the cache layout and metadata. TileOPs
  reads interleaved K/V views with the original block table. The adapter
  writes to vLLM's slots with PyTorch because the TileOPs writer expects
  packed pools. Whole-row padding between pages is skipped on writes.
- **GDN.** The adapter takes a view of the active BF16 convolution history
  and FP32 recurrent state in each layer. It clears these slots at the
  start of a request. Selecting the slots requires a host read, so this
  path runs eagerly with one request at a time.
- **Memory.** Set an explicit cache budget. Dummy profiling has no live
  GDN slots and skips the decoder. The example uses 1 GiB for a 2048-token
  context on one H200.

This path supports dense BF16 text inference on one CUDA GPU (TP1, PP1).
Prefix caching, ReplaySSM, speculation, LoRA, quantization and prompt
embeddings are unsupported.

## Tests

After installing the wheel and pytest, run
`python -m pytest -q integrations/vllm/tests`. The tests use synthetic
caches and require no checkpoint. For a GPU check, run the script with
and without the architecture override and compare generated token IDs.

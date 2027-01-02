"""SGLang plugin serving TileOPs models: the ``sglang.srt.plugins`` entry point."""

__all__ = ["register"]


def register() -> None:
    """Register this package's models over SGLang's own.

    Failures raise ``SystemExit``: on an ``Exception`` SGLang would serve its own model.
    """
    import sglang

    served = "1.0.1"
    if sglang.__version__ != served:
        raise SystemExit(f"tileops-sglang serves SGLang {served}, not {sglang.__version__}")
    from sglang.srt.models.registry import ModelRegistry
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    try:
        ModelRegistry.register("tileops_sglang.models", overwrite=True, strict=True)
    except Exception as e:
        raise SystemExit(f"tileops-sglang failed to register its models: {e!r}") from e
    HookRegistry.register(
        "sglang.srt.managers.tokenizer_manager.TokenizerManager._validate_one_request",
        _refuse_request,
        HookType.BEFORE,
    )


def _refuse_request(manager, obj, *args, **kwargs) -> None:
    """Refuse requests the model would fail on inside the scheduler."""
    architectures = manager.model_config.hf_config.architectures or ()
    deepseek = "DeepseekV4ForCausalLM" in architectures
    if not deepseek and "Qwen3_5ForConditionalGeneration" not in architectures:
        return
    embeds = ("input_embeds", "positional_embed_overrides")
    if any(getattr(obj, name, None) is not None for name in embeds):
        raise ValueError("tileops-sglang serves token ids, not input embeddings")
    bidir = getattr(obj, "bidir_prefix_len", None)
    if bidir is not None and bidir >= 0:
        raise ValueError("tileops-sglang computes causal attention only")
    if not deepseek:
        return
    if getattr(obj, "return_logprob", False) and obj.logprob_start_len >= 0:
        raise ValueError("tileops-sglang computes no logprobs of DeepSeek-V4-Flash's prompt tokens")
    readouts = ("token_indices_to_pool", "multi_item_delimiter_indices")
    if any(getattr(obj, name, None) is not None for name in readouts):
        raise ValueError(
            "tileops-sglang reads no logits at positions of a DeepSeek-V4-Flash prompt"
        )

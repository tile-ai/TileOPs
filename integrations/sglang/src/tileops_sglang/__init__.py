"""SGLang plugin serving TileOPs models: the ``sglang.srt.plugins`` entry point."""

__all__ = ["register"]

_SGLANG_VERSION = "1.0.1"


def register() -> None:
    """Register this package's models over SGLang's own.

    Failures raise ``SystemExit``: on an ``Exception`` SGLang would serve its own model.
    """
    import sglang

    if sglang.__version__ != _SGLANG_VERSION:
        raise SystemExit(
            f"tileops-sglang serves SGLang {_SGLANG_VERSION}, not {sglang.__version__}"
        )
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
    if "Qwen3_5ForConditionalGeneration" not in architectures:
        return
    if getattr(obj, "input_embeds", None) is not None:
        raise ValueError("tileops-sglang serves token ids, not input embeddings")
    bidir = getattr(obj, "bidir_prefix_len", None)
    if bidir is not None and bidir >= 0:
        raise ValueError("tileops-sglang computes causal attention only")

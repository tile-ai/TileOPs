"""SGLang plugin serving TileOPs models: the ``sglang.srt.plugins`` entry point."""

__all__ = ["register"]

_SGLANG_VERSION = "1.0.1"


def register() -> None:
    """Register this package's models over SGLang's own of the same architectures.

    SGLang logs an ``Exception`` from a plugin and serves its own model, so an SGLang version
    this package was not built against, or a model that fails to import, ends the process with
    ``SystemExit`` instead.
    """
    import sglang

    if sglang.__version__ != _SGLANG_VERSION:
        raise SystemExit(
            f"tileops-sglang serves SGLang {_SGLANG_VERSION}, not {sglang.__version__}"
        )
    from sglang.srt.models.registry import ModelRegistry

    try:
        ModelRegistry.register("tileops_sglang.models", overwrite=True, strict=True)
    except Exception as e:
        raise SystemExit(f"tileops-sglang failed to register its models: {e!r}") from e

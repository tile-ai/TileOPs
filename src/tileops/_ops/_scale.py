def attention_scale(dim: int, scale: float | None) -> float:
    """*scale*, or ``dim ** -0.5`` when it is ``None``: the default score scale of
    attention and query scale of linear attention over a head of *dim* columns."""
    return dim**-0.5 if scale is None else scale

import torch


def write_back(caller: torch.Tensor, used: torch.Tensor) -> torch.Tensor:
    """*caller* holding what a kernel wrote into *used*, the contiguous stand-in it was
    handed in place of *caller*; *used* may be *caller* itself."""
    if used is not caller:
        caller.copy_(used)
    return caller

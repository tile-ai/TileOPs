"""What a kernel launching ``GEMMTemplate`` shares: a config of the template's parameters, the
template built from it inside ``program``, and tuning over the template's legal configs."""

from abc import abstractmethod
from typing import Any

import torch

from tileops._kernels.autotune import candidate_busy_ms, tune_launch
from tileops._kernels.kernel_base import Kernel
from tileops_nvidia_h200.gemm.persistent.heuristics import (
    CONFIG_KEYS,
    complete_config,
    legal_configs,
)
from tileops_nvidia_h200.gemm.persistent.template import GEMMTemplate

__all__ = ["TemplateKernel"]


class TemplateKernel(Kernel):
    """A kernel that launches a ``GEMMTemplate`` built from its own published config.

    Its config names every ``CONFIG_KEYS`` key; one left ``None`` is resolved per launch by
    the template's selector. Tuning times each config ``legal_configs`` lists for the
    description of :meth:`_tuning_call`, and the untuned one, and publishes the fastest: one
    config for every call of the entry.

    A subclass builds the template in :meth:`_template`, maps its ``forward`` arguments to the
    template's in :meth:`_template_call`, and states a call it serves in :meth:`_tuning_call`.
    """

    @property
    def default_config(self) -> dict:
        """Every key ``None``, or where the class pins a spec, every value of that spec."""
        pins = self._template_pins()
        if not pins:
            return dict.fromkeys(CONFIG_KEYS)
        completed = self.__dict__.get("_completed_pins")
        if completed is None:
            args, kwargs = self._tuning_call("meta")
            (a, b, *_), t_kwargs = self._template_call(*args, **kwargs)
            template = self._template(dict.fromkeys(CONFIG_KEYS))
            desc = template.describe(a, b, t_kwargs.get("bias") is not None)
            completed = self.__dict__["_completed_pins"] = complete_config(desc, pins)
        return dict(completed)

    def _template_pins(self) -> dict:
        """The template parameters of the spec the untuned config pins, the others defaulting
        as ``spec_from_config`` defaults them; none by default."""
        return {}

    @abstractmethod
    def _template(self, cfg: dict) -> GEMMTemplate:
        """The template of config *cfg*."""

    @abstractmethod
    def _template_call(self, *args: Any, **kwargs: Any) -> tuple[tuple, dict]:
        """The template's positional and keyword arguments for these ``forward`` arguments."""

    @abstractmethod
    def _tuning_call(self, device: "torch.device | str | None") -> tuple[tuple, dict]:
        """The positional and keyword ``forward`` arguments of a call this kernel serves, on
        *device*."""

    def _launch(self, *args: Any, **kwargs: Any) -> Any:
        """Run the published config's template on these ``forward`` arguments."""
        t_args, t_kwargs = self._template_call(*args, **kwargs)
        return self.program(self._template)(*t_args, **t_kwargs)

    @property
    def autotune_configs(self) -> list[dict]:
        args, kwargs = self._tuning_call("meta")
        (a, b, *_), t_kwargs = self._template_call(*args, **kwargs)
        desc = self.program(self._template).describe(a, b, t_kwargs.get("bias") is not None)
        return legal_configs(desc)

    def autotune(self, warmup: int = 25, rep: int = 50) -> None:
        """Time the legal configs on :meth:`_tuning_call`'s inputs and publish the fastest;
        do nothing without candidates."""
        if self.autotune_configs is None:
            return
        args, kwargs = self._tuning_call(self._build_device)
        tune_launch(
            self,
            lambda: self.forward(*args, **kwargs),
            warmup,
            rep,
            candidate_busy_ms,
            self._publish_tuned,
        )

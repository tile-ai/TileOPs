"""TileOPs' Qwen3.8-27B (``Qwen3_5ForConditionalGeneration``, text only) for SGLang."""

from __future__ import annotations

import json
from collections.abc import Iterable
from types import SimpleNamespace

import torch
from sglang.srt.environ import envs
from sglang.srt.layers.logits_processor import LogitsProcessor, LogitsProcessorOutput
from sglang.srt.model_executor.cuda_graph_config import Backend, CudaGraphConfig
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.runtime_context import get_exec, get_server_args
from torch import nn
from transformers.utils import cached_file

from tileops.models._hf_config import refuse
from tileops.models.qwen3_8 import Qwen3_8Config, Qwen3_8ForCausalLM
from tileops_sglang.batch import hybrid_step

__all__ = ["EntryClass", "Qwen3_5ForConditionalGeneration"]


def _check_server_args(args, graphs: CudaGraphConfig) -> None:
    """Raise ``ValueError`` on a server setting the model does not support."""
    overrides = set(json.loads(args.json_model_override_args or "{}")) - {"language_model_only"}
    refused = {
        "tp_size or pp_size other than 1": args.tp_size != 1 or args.pp_size != 1,
        "page_size other than 64": args.page_size != 64,
        "max_running_requests other than 1": args.max_running_requests != 1,
        "a prefill CUDA graph": graphs.prefill.backend != Backend.DISABLED,
        "a breakable decode CUDA graph": graphs.decode.backend == Backend.BREAKABLE,
        "the radix cache": not args.disable_radix_cache,
        "unified memory": args.enable_unified_memory,
        "multi-item scoring": args.enable_mis,
        "speculative decoding": args.speculative_algorithm is not None,
        "an embedding server": args.is_embedding,
        "SGLang's Rust server": envs.SGLANG_RUST_SERVER.get(),
        f"model overrides {sorted(overrides)}": bool(overrides),
    }
    refuse(refused, "SGLang settings")


class _LogitsProcessor(LogitsProcessor):
    """SGLang's logits processor with a TileOPs float32 GEMM as the LM head."""

    def __init__(self, config, gemm_f32) -> None:
        super().__init__(config)
        self._gemm_f32 = gemm_f32

    def _compute_lm_head(self, hidden_states, lm_head, embedding_bias=None, *, out=None):
        if embedding_bias is not None:
            raise ValueError("tileops-sglang computes no LM head bias")
        logits = self._gemm_f32(hidden_states, lm_head.weight)
        if out is not None and out.shape == logits.shape:
            return out.copy_(logits)
        return logits


class Qwen3_5ForConditionalGeneration(nn.Module):
    """The TileOPs text model over SGLang's batch and pools. SGLang refuses to update the weights of
    a model with a ``_derived_weight_cache_error``."""

    _derived_weight_cache_error = "tileops-sglang does not update the weights of a running server"

    def __init__(self, config, quant_config=None, prefix: str = "") -> None:
        super().__init__()
        if quant_config is not None:
            raise ValueError("tileops-sglang serves unquantized weights only")
        if not getattr(config, "language_model_only", False):
            raise ValueError(
                "tileops-sglang serves the text model only: start SGLang with "
                """--json-model-override-args '{"language_model_only": true}'"""
            )
        args = get_server_args()
        _check_server_args(args, get_exec().graph.cuda_graph_config)
        # The checkpoint's own config.json: SGLang's config classes rename its fields.
        with open(cached_file(config.name_or_path, "config.json", revision=args.revision)) as f:
            hf_config = json.load(f)
        text = config.text_config
        self._model = Qwen3_8ForCausalLM(
            Qwen3_8Config.from_hf(hf_config),
            device="cuda",
            max_seq_len=text.max_position_embeddings,
            cuda_graph=False,
        )
        self.logits_processor = _LogitsProcessor(text, self._model._ops.gemm_f32)

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> None:
        self._model.load_weights(weights)

    @torch.no_grad()
    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        input_embeds: torch.Tensor | None = None,
    ) -> LogitsProcessorOutput:
        if input_embeds is not None:
            raise ValueError("tileops-sglang serves token ids, not input embeddings")
        model = self._model
        step, states = hybrid_step(forward_batch, model.config.layer_types, model._cos_sin)
        hidden = model._hidden_states(input_ids, step, states)
        lm_head = SimpleNamespace(weight=model._lm_head)
        return self.logits_processor(input_ids, hidden, lm_head, forward_batch)


EntryClass = Qwen3_5ForConditionalGeneration

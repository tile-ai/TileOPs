"""TileOPs' Qwen3.8-27B (``Qwen3_5ForConditionalGeneration``, text only) for SGLang."""

from __future__ import annotations

import functools
import json
import logging
import time
from collections.abc import Iterable
from types import SimpleNamespace

import torch
from sglang.srt.layers.logits_processor import LogitsProcessor, LogitsProcessorOutput
from sglang.srt.model_executor.cuda_graph_config import Backend, CudaGraphConfig
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.runtime_context import get_exec, get_server_args
from torch import nn
from transformers.utils import cached_file

from tileops import prepare
from tileops.models.qwen3_8 import Qwen3_8Config, Qwen3_8ForCausalLM
from tileops_sglang.batch import hybrid_step, witness_step

__all__ = ["EntryClass", "Qwen3_5ForConditionalGeneration"]

logger = logging.getLogger(__name__)


def _check_server_args(args, graphs: CudaGraphConfig) -> None:
    """Raise ``ValueError`` on a server setting the model does not support."""
    overrides = set(json.loads(args.json_model_override_args or "{}")) - {"language_model_only"}
    refused = {
        "tp_size or pp_size other than 1": args.tp_size != 1 or args.pp_size != 1,
        "page_size other than 1": args.page_size != 1,
        "max_running_requests other than 1": args.max_running_requests != 1,
        "a prefill CUDA graph": graphs.prefill.backend != Backend.DISABLED,
        "a breakable decode CUDA graph": graphs.decode.backend == Backend.BREAKABLE,
        "the radix cache": not args.disable_radix_cache,
        "unified memory": args.enable_unified_memory,
        "multi-item scoring": args.enable_mis,
        "speculative decoding": args.speculative_algorithm is not None,
        "an embedding server": args.is_embedding,
        f"model overrides {sorted(overrides)}": bool(overrides),
    }
    named = [name for name, on in refused.items() if on]
    if named:
        raise ValueError(f"tileops-sglang does not serve with {', '.join(named)}")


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
    """The TileOPs text model over SGLang's batch and pools."""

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
    def prepare_before_cuda_graph_capture(self, model_runner) -> None:
        """Build the programs of the ops whose programs no token or request count selects,
        then seal them: serving compiles none of them again."""
        model = self._model
        ops = model._ops
        pools = (model_runner.token_to_kv_pool, model_runner.req_to_token_pool)
        # A one-token and a several-token call give a view different strides; a decode step
        # runs the conv update.
        witnesses = [
            functools.partial(self._witness, pools, tokens, decode)
            for tokens, decode in ((1, False), (2, False), (1, True))
        ]
        sealed = (
            ops.qk_norm_rope,
            ops.kv_write,
            ops.gdn_conv,
            ops.gdn_conv_update,
            ops.gdn_norm,
        )
        start = time.perf_counter()
        builds = prepare(sealed, witnesses)
        logger.info(
            "tileops-sglang prepared %d kernel builds in %.1f s",
            builds,
            time.perf_counter() - start,
        )

    def _witness(self, pools, tokens: int, decode: bool) -> None:
        model = self._model
        layer_types = model.config.layer_types
        ids, step, states = witness_step(*pools, layer_types, model._cos_sin, tokens, decode)
        model._hidden_states(ids, step, states)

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

"""TileOPs' DeepSeek-V4-Flash (``DeepseekV4ForCausalLM``) for SGLang."""

from __future__ import annotations

import json
import re
from collections.abc import Iterable

import torch
from sglang.srt.environ import envs
from sglang.srt.layers.logits_processor import LogitsProcessorOutput, extend_reads_input_logprobs
from sglang.srt.model_executor.cuda_graph_config import Backend
from sglang.srt.model_executor.forward_batch_info import ForwardBatch, ForwardMode
from sglang.srt.runtime_context import get_exec, get_schedule, get_server_args
from sglang.srt.server_args import ServerArgs
from torch import nn
from transformers.utils import cached_file

from tileops.models._hf_config import refuse
from tileops.models.deepseek_v4_flash import (
    DeepseekV4FlashConfig,
    DeepseekV4FlashForCausalLM,
    RequestCache,
)
from tileops_sglang.batch import check_batch

__all__ = ["DeepseekV4ForCausalLM", "EntryClass"]

_REFUSED = {
    "debug_tensor_dump_input_file",
    "debug_tensor_dump_output_folder",
    "enable_mixed_chunk",
    "enable_streaming_session",
    "enable_torch_compile",
    "forward_hooks",
    "kv_canary",
    "msprobe_dump_config",
    "tokenizer_worker_num",
}
"""Settings of the engine's own that may not be set. ``torch.compile``, forward hooks and the dumps
act on SGLang's graphs or a model's submodules, of which this one has neither, and the KV canary
checks a pool that it does not write. Two tokenizer workers can give two running requests one id, by
which the adapter finds a request's slot. A streaming session's later request starts past position
0, where the adapter gives it no slot. Mixed chunks, which bring a running request's token in a
prefill batch, are untested."""

_SERVED = {
    "context_length",
    "disable_flashinfer_autotune",
    "disable_radix_cache",
    "dist_init_addr",
    "dist_timeout",
    "download_dir",
    "engine_info_bootstrap_port",
    "enable_custom_logit_processor",
    "grammar_backend",
    "json_model_override_args",
    "model_loader_extra_config",
    "nccl_port",
    "revision",
    "sampling_backend",
    "trust_remote_code",
    "weight_loader_disable_mmap",
    "weight_loader_drop_cache_after_load",
    "weight_loader_prefetch_checkpoints",
    "weight_loader_prefetch_num_threads",
}


def _unserved(args: ServerArgs) -> dict[str, bool]:
    """Whether ``args`` sets each of the settings that the model does not support.

    SGLang groups its settings. Of the groups in ``engine``, which the engine carries out itself,
    those in ``_REFUSED`` may not be set. Of the others, which ask something of the model, only
    those in ``_SERVED`` may.
    """
    engine = {"device", "exec.graph", "observability", "schedule", "serving"}
    unset = ServerArgs(model_path=args.model_path)
    return {
        name: getattr(args, name) not in (getattr(unset, name), False)
        for name, group in ServerArgs._NS_BY_FIELD.items()
        if (name in _REFUSED if group in engine else name not in _SERVED)
    }


class DeepseekV4ForCausalLM(nn.Module):
    """The TileOPs model over SGLang's batches, with the requests' state in its own cache.

    SGLang gives a running request one of its rows, numbered from 1; row ``r`` is slot ``r - 1`` of
    the cache. SGLang does not tell the model when a request ends, so every slot stays taken, and
    a prompt's first chunk frees its slot and takes it again. SGLang refuses to update the weights
    of a model with a ``_derived_weight_cache_error``.
    """

    _derived_weight_cache_error = "tileops-sglang does not update the weights of a running server"

    def __init__(self, config, quant_config=None, prefix: str = "") -> None:
        """Build the first ``config.num_hidden_layers`` layers of the checkpoint's model. The rotary
        tables are computed on the CPU, as without SGLang, whose default device is the GPU."""
        super().__init__()
        args, graphs = get_server_args(), get_exec().graph.cuda_graph_config
        with open(cached_file(config.name_or_path, "config.json", revision=args.revision)) as f:
            hf_config = json.load(f)
        unit = max(hf_config["compress_ratios"])
        overrides = set(json.loads(args.json_model_override_args)) - {"num_hidden_layers"}
        refused = _unserved(args) | {
            "a decode CUDA graph of SGLang's": graphs.decode.backend != Backend.DISABLED,
            "a prefill CUDA graph": graphs.prefill.backend != Backend.DISABLED,
            "FlashInfer autotuning": not args.disable_flashinfer_autotune,
            "the radix cache": not args.disable_radix_cache,
            "SGLang's Rust server": envs.SGLANG_RUST_SERVER.get(),
            f"a context length that is not a multiple of {unit}": config.context_len % unit != 0,
            f"model overrides {sorted(overrides)}": bool(overrides),
        }
        refuse(refused, "SGLang settings")
        layers = config.num_hidden_layers
        hf_config |= {
            "num_hidden_layers": layers,
            "num_nextn_predict_layers": 0,
            "compress_ratios": hf_config["compress_ratios"][:layers],
        }
        with torch.device("cpu"):
            self._model = DeepseekV4FlashForCausalLM(
                DeepseekV4FlashConfig.from_hf(hf_config),
                device="cuda",
                max_seq_len=config.context_len,
            )
        rows = get_schedule().max_running_requests
        self._cache = RequestCache(self._model.config, rows, config.context_len, self._model.device)
        for _ in range(rows):
            self._cache.allocate()
        self._slots: dict[str, int] = {}

    def is_unused_checkpoint_weight(self, name: str) -> bool:
        """Whether ``name`` is a tensor of a layer past the model's last."""
        layer = re.match(r"layers\.(\d+)\.", name)
        return layer is not None and int(layer[1]) >= self._model.config.n_layers

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> None:
        unused = self.is_unused_checkpoint_weight
        self._model.load_weights((name, t) for name, t in weights if not unused(name))

    def prepare_for_forward(self, forward_batch: ForwardBatch) -> None:
        """Keep SGLang from planning its own attention, which does not run."""
        forward_batch.mark_forward_metadata_ready()

    @torch.no_grad()
    def forward(
        self, input_ids: torch.Tensor, positions: torch.Tensor, forward_batch: ForwardBatch
    ) -> LogitsProcessorOutput:
        """Run a prefill or decode batch; return the logits of each request's last token, as a
        copy: SGLang's sampler writes into them, which PyTorch refuses for the model's own tensor,
        made in inference mode.

        SGLang prefills a retracted request again with its output tokens, asks for the logprobs of
        these once more and drops them: they are NaN."""
        check_batch(forward_batch)
        repeated = None
        if forward_batch.forward_mode == ForwardMode.DECODE:
            starts = [length - 1 for length in forward_batch.seq_lens_cpu.tolist()]
            slots = [self._slots[rid] for rid in forward_batch.rids]
            logits = self._model.decode_batch(input_ids, starts, slots, self._cache)
        else:
            starts = forward_batch.extend_prefix_lens_cpu
            slots = [row - 1 for row in forward_batch.req_pool_indices_cpu.tolist()]
            for rid, start, slot in zip(forward_batch.rids, starts, slots, strict=True):
                if start == 0:
                    self._cache.free(slot)
                    self._cache.allocate()
                    self._slots = {r: s for r, s in self._slots.items() if s != slot} | {rid: slot}
            chunks = input_ids.split(forward_batch.extend_seq_lens_cpu)
            logits = self._model.prefill_batch(chunks, starts, slots, self._cache)
            if extend_reads_input_logprobs(forward_batch):
                repeated = torch.full_like(input_ids, torch.nan, dtype=torch.float32)
        return LogitsProcessorOutput(
            next_token_logits=logits.clone(), input_token_logprobs=repeated
        )


EntryClass = DeepseekV4ForCausalLM

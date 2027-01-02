"""A decoder of Gated DeltaNet and gated attention layers, each followed by an MLP the model
supplies: its config checks, ops, layers, request loop and checkpoint loader."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from typing import Any, ClassVar, Protocol

import torch

from tileops.attention import GQAPagedFwdOp, PagedKVCacheWriteFwdOp
from tileops.elementwise import MulFwdOp, SigmoidFwdOp
from tileops.gemm import GEMMFwdOp
from tileops.indexing import EmbeddingFwdOp
from tileops.models._causal_lm import CausalLM
from tileops.models._components.gated_attention import (
    AttentionState,
    GatedAttention,
    GatedAttentionConfig,
    load_gated_attention,
)
from tileops.models._components.gated_delta_net import (
    GatedDeltaNet,
    GatedDeltaNetConfig,
    GatedDeltaNetOps,
    GatedDeltaNetState,
    load_gated_delta_net,
)
from tileops.models._components.step import RoPEConfig, Step, rope_cos_sin
from tileops.models._loader import load_layers, load_outside, outside_names
from tileops.norm import FusedAddRMSNormFwdOp, FusedQKNormRoPEFwdOp, RMSNormFwdOp
from tileops.reduction import ArgmaxFwdOp

__all__ = [
    "HybridDecoder",
    "HybridDecoderConfig",
    "HybridLayer",
    "HybridOps",
    "check_hybrid_config",
    "hybrid_fields",
    "hybrid_refusals",
    "load_hybrid_layer",
    "load_hybrid_weights",
]

# The ``layer_types`` values of the softmax and the linear attention layers.
FULL_ATTENTION = "full_attention"
LINEAR_ATTENTION = "linear_attention"


class HybridDecoderConfig(GatedDeltaNetConfig, GatedAttentionConfig, RoPEConfig, Protocol):
    """The config fields a hybrid decoder reads besides its MLP's, named as Hugging Face's.

    ``layer_types[i]`` is ``"linear_attention"`` (Gated DeltaNet) or ``"full_attention"``
    (gated GQA). The full attention rotates the first ``rotary_dim`` values of each q and k
    head with interleaved MRoPE over ``mrope_section`` frequencies.
    """

    hidden_size: int
    num_hidden_layers: int
    layer_types: tuple[str, ...]
    rms_norm_eps: float
    mrope_section: tuple[int, ...]


def check_hybrid_config(cfg: HybridDecoderConfig) -> None:
    """Raise ``ValueError`` on a ``cfg`` a hybrid decoder cannot compute."""
    if len(cfg.layer_types) != cfg.num_hidden_layers:
        raise ValueError(
            f"layer_types names {len(cfg.layer_types)} layers, the model has "
            f"{cfg.num_hidden_layers}"
        )
    unknown = set(cfg.layer_types) - {FULL_ATTENTION, LINEAR_ATTENTION}
    if unknown:
        raise ValueError(f"unsupported layer_types {sorted(unknown)}")
    if cfg.num_attention_heads % cfg.num_key_value_heads:
        raise ValueError("num_attention_heads must be a multiple of num_key_value_heads")
    if cfg.linear_num_value_heads % cfg.linear_num_key_heads:
        raise ValueError("linear_num_value_heads must be a multiple of linear_num_key_heads")
    if cfg.linear_key_head_dim != cfg.linear_value_head_dim:
        raise ValueError("the Gated DeltaNet state must be square: key and value head dims differ")
    if 2 * sum(cfg.mrope_section) != cfg.rotary_dim:
        raise ValueError(
            f"mrope_section {list(cfg.mrope_section)} does not cover the {cfg.rotary_dim} "
            "rotary dims"
        )


def hybrid_refusals(config: dict) -> dict[str, bool]:
    """For each setting of a Hugging Face hybrid text ``config`` that a hybrid decoder does not
    compute, whether ``config`` sets it: attention biases, an ungated attention output, an
    activation other than SiLU, a rope type other than default interleaved MRoPE, tied
    embeddings, a dtype other than bfloat16, and a recurrent state other than float32."""
    rope = config["rope_parameters"]
    return {
        "attention_bias": config.get("attention_bias", False) is not False,
        "attn_output_gate": config.get("attn_output_gate", True) is not True,
        "hidden_act": config.get("hidden_act", "silu") != "silu",
        "rope_type": rope.get("rope_type", "default") != "default",
        "mrope_interleaved": rope.get("mrope_interleaved", False) is not True,
        "tie_word_embeddings": config.get("tie_word_embeddings", False) is not False,
        "dtype": config.get("dtype", "bfloat16") != "bfloat16",
        "mamba_ssm_dtype": config.get("mamba_ssm_dtype", "float32") != "float32",
    }


def hybrid_fields(config: dict) -> dict[str, Any]:
    """The ``HybridDecoderConfig`` fields, ``vocab_size`` and ``eos_token_id`` of a Hugging
    Face hybrid text ``config``."""
    rope = config["rope_parameters"]
    head_dim = config["head_dim"]
    return {
        "vocab_size": config["vocab_size"],
        "hidden_size": config["hidden_size"],
        "num_hidden_layers": config["num_hidden_layers"],
        "layer_types": tuple(config["layer_types"]),
        "num_attention_heads": config["num_attention_heads"],
        "num_key_value_heads": config["num_key_value_heads"],
        "head_dim": head_dim,
        "linear_num_key_heads": config["linear_num_key_heads"],
        "linear_num_value_heads": config["linear_num_value_heads"],
        "linear_key_head_dim": config["linear_key_head_dim"],
        "linear_value_head_dim": config["linear_value_head_dim"],
        "linear_conv_kernel_dim": config["linear_conv_kernel_dim"],
        "rms_norm_eps": config["rms_norm_eps"],
        "rope_theta": rope["rope_theta"],
        "rotary_dim": int(head_dim * rope["partial_rotary_factor"]),
        "mrope_section": tuple(rope["mrope_section"]),
        "eos_token_id": config["eos_token_id"],
    }


class HybridOps(GatedDeltaNetOps):
    """One instance of every op a hybrid decoder calls outside its MLP; ops take their shapes
    from each call.

    Every RMSNorm of the decoder, the q/k norms included, scales by ``1 + w``; the Gated
    DeltaNet output norm scales by ``w``, over each value head of a token's row.
    """

    def __init__(self, cfg: HybridDecoderConfig) -> None:
        """Build the ops the decoder runs.

        Args:
            cfg: The model config.
        """
        eps = cfg.rms_norm_eps
        super().__init__(eps, cfg.linear_value_head_dim, "silu", state_v_first=True)
        self.embedding = EmbeddingFwdOp()
        self.norm = RMSNormFwdOp((cfg.hidden_size,), eps, zero_centered=True)
        self.add_norm = FusedAddRMSNormFwdOp(eps, zero_centered=True)
        self.gemm_f32 = GEMMFwdOp(out_dtype=torch.float32)
        self.qk_norm_rope = FusedQKNormRoPEFwdOp(
            cfg.num_attention_heads,
            cfg.num_key_value_heads,
            eps,
            "neox",
            zero_centered=True,
            mrope_section=cfg.mrope_section,
            mrope_interleaved=True,
        )
        self.kv_write = PagedKVCacheWriteFwdOp()
        self.attention = GQAPagedFwdOp(is_causal=True)
        self.sigmoid = SigmoidFwdOp()
        self.mul = MulFwdOp()
        self.argmax = ArgmaxFwdOp(dim=-1)


class HybridLayer:
    """Pre-norm residual block: token mixer, then ``mlp``, called as ``mlp(ops, h)``.

    A call takes the previous layer's ``(out, residual)`` and returns its own; the layer's
    hidden state, HF's decoder-layer output, is ``out + residual``. The first layer takes
    ``residual=None`` and ``x`` the embeddings, and every call its mixer's state.
    """

    def __init__(self, cfg: HybridDecoderConfig, layer_id: int, mlp: Any) -> None:
        """Build layer ``layer_id`` of ``cfg`` around ``mlp``.

        Args:
            cfg: The model config.
            layer_id: The layer's index, which selects its token mixer.
            mlp: The layer's MLP, called as ``mlp(ops, h)``.
        """
        self.layer_id = layer_id
        self.input_norm: torch.Tensor
        self.post_norm: torch.Tensor
        if cfg.layer_types[layer_id] == LINEAR_ATTENTION:
            self.mixer: GatedDeltaNet | GatedAttention = GatedDeltaNet(cfg)
        else:
            self.mixer = GatedAttention(cfg)
        self.mlp = mlp

    def __call__(
        self,
        ops: HybridOps,
        x: torch.Tensor,
        residual: torch.Tensor | None,
        step: Step,
        state: AttentionState | GatedDeltaNetState,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if residual is None:
            residual = x
            h = ops.norm(x, self.input_norm)
        else:
            h, residual = ops.add_norm(x, residual, self.input_norm)
        h, residual = ops.add_norm(self.mixer(ops, h, step, state), residual, self.post_norm)
        return self.mlp(ops, h), residual


def load_hybrid_layer(
    layer: HybridLayer,
    t: dict[str, torch.Tensor],
    load_mlp: Callable[[Any, dict[str, torch.Tensor]], None],
) -> None:
    """Fill one layer from its tensors, named relative to ``layers.<i>.``; ``load_mlp`` pops
    the MLP's ``mlp.`` tensors from them."""
    layer.input_norm = t.pop("input_layernorm.weight")
    layer.post_norm = t.pop("post_attention_layernorm.weight")
    load_mlp(layer.mlp, t)
    if isinstance(layer.mixer, GatedDeltaNet):
        load_gated_delta_net(layer.mixer, t, "linear_attn.")
    else:
        load_gated_attention(layer.mixer, t, "self_attn.")
    if t:
        raise ValueError(f"layer {layer.layer_id}: unused tensors {sorted(t)[:8]}")


def load_hybrid_weights(model: HybridDecoder, weights: Iterable[tuple[str, torch.Tensor]]) -> None:
    """Fill the text decoder from the checkpoint tensors ``weights`` yields, as
    ``load_layers`` does; the vision tower's and the MTP layer's are dropped."""
    prefix = "model.language_model."
    tensors = load_layers(
        model,
        weights,
        prefix=prefix,
        skipped=("model.visual.", "mtp."),
        outside=outside_names(prefix),
        load_layer=lambda i, t: load_hybrid_layer(model._layers[i], t, model._load_mlp),
    )
    load_outside(model, tensors, prefix)


class HybridDecoder(CausalLM):
    """Hybrid text decoder: embedding, ``HybridLayer`` layers, final norm, LM head.

    ``_hidden_states`` runs the decoder over the states its caller passes. Standing alone,
    the model is that caller for one request: a call at ``start_pos`` 0 clears the decoding
    state; a later call continues the request with one token (a decode step) or several (a chunk
    of a chunked prefill). A subclass sets ``_config_type``, ``_ops_type``, ``_mlp_type``, which
    builds a layer's MLP from the config, and ``_load_mlp``, which fills it as
    ``load_hybrid_layer`` calls it.
    """

    _load_weights = staticmethod(load_hybrid_weights)
    _ops_type: ClassVar[type[HybridOps]]
    _mlp_type: ClassVar[Callable[[Any], Any]]
    _load_mlp: ClassVar[Callable[[Any, dict[str, torch.Tensor]], None]]

    def __init__(self, config: HybridDecoderConfig, **options: Any) -> None:
        """Build the decoder for ``config``; ``options`` are ``CausalLM``'s keywords.

        Args:
            config: The model config.
        """
        super().__init__(config, **options)
        self._ops = self._ops_type(config)
        self._layers = [
            HybridLayer(config, i, self._mlp_type(config)) for i in range(config.num_hidden_layers)
        ]
        self._cos_sin = rope_cos_sin(config, self.max_seq_len, self.device)
        self._embed: torch.Tensor
        self._norm: torch.Tensor
        self._lm_head: torch.Tensor
        # The standing-alone request's states, allocated by its first call: each layer's GDN
        # state or KV cache and block table, and the GDN pools a reset clears.
        self._layer_states: list[GatedDeltaNetState | tuple[torch.Tensor, ...]] | None = None
        self._gdn_pools: tuple[torch.Tensor, ...] = ()

    def reset(self) -> None:
        """Attention reads only the cache rows below ``cache_seqlens``, so the KV cache stays."""
        for pool in self._gdn_pools:
            pool.zero_()
        super().reset()

    def _request_states(self, step: Step) -> list[AttentionState | GatedDeltaNetState]:
        """Each layer's state for the standing-alone request's call at ``step``: one GDN slot,
        and per attention layer a KV cache over an identity block table, so a token's cache row
        is its position."""
        if self._layer_states is None:
            # Normal tensors, so that reset() outside inference mode can zero them.
            with torch.inference_mode(False):
                self._layer_states = self._allocate_states()
        return [
            s if isinstance(s, GatedDeltaNetState) else AttentionState(*s, step.positions[0])
            for s in self._layer_states
        ]

    def _allocate_states(self) -> list[GatedDeltaNetState | tuple[torch.Tensor, ...]]:
        cfg, device = self.config, self.device
        # GQAPagedFwdOp's batch-1 decode kernel serves pages of 64 rows or a multiple of 128.
        page_size = 64
        pages = -(-self.max_seq_len // page_size)
        shape = (pages, page_size, cfg.num_key_value_heads, cfg.head_dim)
        block_table = torch.arange(pages, dtype=torch.int32, device=device).view(1, pages)
        self._gdn_pools = GatedDeltaNet.states(cfg, cfg.layer_types.count(LINEAR_ATTENTION), device)
        conv_state, state = self._gdn_pools
        slot = torch.zeros(1, dtype=torch.int32, device=device)
        continues = torch.ones(1, dtype=torch.bool, device=device)
        states: list[GatedDeltaNetState | tuple[torch.Tensor, ...]] = []
        rank = 0
        for kind in cfg.layer_types:
            if kind == LINEAR_ATTENTION:
                states.append(GatedDeltaNetState(conv_state[rank], state[rank], slot, continues))
                rank += 1
            else:
                k_cache = torch.zeros(shape, dtype=torch.bfloat16, device=device)
                states.append((k_cache, torch.zeros_like(k_cache), block_table))
        return states

    def _step(self, start_pos: int, seqlen: int) -> Step:
        return Step.build(start_pos, seqlen, self._cos_sin)

    def _hidden_states(
        self, ids: torch.Tensor, step: Step, states: list[AttentionState | GatedDeltaNetState]
    ) -> torch.Tensor:
        """The final-norm hidden states ``[T, hidden_size]`` of the tokens ``ids`` (``[T]``)
        at ``step``, each layer over its entry of ``states``."""
        if not step.decode and step.cache_seqlens.shape[0] != 1:
            raise ValueError("a call that is not a decode step runs one request")
        ops = self._ops
        x = ops.embedding(ids, self._embed)
        residual = None
        for layer, state in zip(self._layers, states, strict=True):
            x, residual = layer(ops, x, residual, step, state)
        h, _ = ops.add_norm(x, residual, self._norm)
        return h

    def _run(self, ids: torch.Tensor, step: Step) -> torch.Tensor:
        h = self._hidden_states(ids[0], step, self._request_states(step))
        return self._ops.gemm_f32(h[-1:], self._lm_head)

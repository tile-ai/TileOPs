"""GLM-5.3-Flash hyperparameters, read from a Hugging Face ``config.json``."""

from __future__ import annotations

import dataclasses

__all__ = ["Glm5NextConfig", "Glm5NextMultimodalConfig", "Glm5NextVisionConfig"]

LINEAR_ATTENTION = "linear_attention"
SPARSE_ATTENTION = "deepseek_sparse_attention"
DENSE_MLP = "dense"
SPARSE_MLP = "sparse"


@dataclasses.dataclass(frozen=True)
class Glm5NextConfig:
    """The GLM-5.3-Flash text decoder, read from a Hugging Face ``glm5_next`` config.

    Field names are the Hugging Face ``glm5_next_text`` keys; the ``linear_*`` ones are
    transformers' names for the ``linear_attn_config`` entries. ``layer_types[i]`` is
    ``"linear_attention"`` (KDA) or ``"deepseek_sparse_attention"`` (absorbed MLA without
    RoPE, its keys selected by a k-pool indexer), and ``mlp_layer_types[i]`` ``"dense"``
    (SwiGLU) or ``"sparse"`` (routed experts plus shared ones). Every attention and MLP
    block runs between the pre and post steps of a ``hc_mult``-stream mHC. The projections
    the checkpoint quantizes hold FP8 e4m3 weights with float32 128 x 128 block scales.
    ``num_nextn_predict_layers`` MTP layers follow the decoder's in the checkpoint.
    """

    vocab_size: int
    hidden_size: int
    intermediate_size: int
    moe_intermediate_size: int
    num_hidden_layers: int
    layer_types: tuple[str, ...]
    mlp_layer_types: tuple[str, ...]
    linear_num_heads: int
    linear_head_dim: int
    linear_conv_kernel_dim: int
    linear_lower_bound: float
    num_attention_heads: int
    q_lora_rank: int
    kv_lora_rank: int
    qk_nope_head_dim: int
    v_head_dim: int
    index_n_heads: int
    index_head_dim: int
    index_topk: int
    index_kpool: int
    n_routed_experts: int
    n_shared_experts: int
    num_experts_per_tok: int
    routed_scaling_factor: float
    swiglu_limit: float
    hc_mult: int
    hc_eps: float
    hc_sinkhorn_iters: int
    rms_norm_eps: float
    eos_token_id: tuple[int, ...]
    num_nextn_predict_layers: int = 0

    def __post_init__(self) -> None:
        for name in ("layer_types", "mlp_layer_types"):
            if len(getattr(self, name)) != self.num_hidden_layers:
                raise ValueError(
                    f"{name} names {len(getattr(self, name))} layers, the model has "
                    f"{self.num_hidden_layers}"
                )
        unknown = set(self.layer_types) - {LINEAR_ATTENTION, SPARSE_ATTENTION}
        unknown |= set(self.mlp_layer_types) - {DENSE_MLP, SPARSE_MLP}
        if unknown:
            raise ValueError(f"unsupported layer_types {sorted(unknown)}")
        if self.index_topk % self.index_kpool:
            raise ValueError(
                f"index_topk {self.index_topk} is not a whole number of {self.index_kpool}-token "
                "pools"
            )
        if self.num_experts_per_tok > self.n_routed_experts:
            raise ValueError("num_experts_per_tok exceeds n_routed_experts")
        # The FP8 projections' activations are quantized in groups of 128 columns, and their
        # weights carry 128 x 128 block scales.
        fp8_dims = {
            "hidden_size": self.hidden_size,
            "intermediate_size": self.intermediate_size,
            "moe_intermediate_size": self.moe_intermediate_size,
            "q_lora_rank": self.q_lora_rank,
            "kv_lora_rank": self.kv_lora_rank,
        }
        if SPARSE_ATTENTION in self.layer_types:
            fp8_dims["o_proj input width"] = self.num_attention_heads * self.v_head_dim
        ragged = [name for name, dim in fp8_dims.items() if dim % 128]
        if ragged:
            raise ValueError(f"{ragged} are not multiples of the 128-wide FP8 scale blocks")

    @classmethod
    def from_hf(cls, config: dict) -> Glm5NextConfig:
        """Read a ``glm5_next`` config (its ``text_config``) or a bare ``glm5_next_text`` one.

        Raises ``ValueError`` on another model type and on any setting this model does not
        compute: a quantization other than dynamic FP8 e4m3 over 128 x 128 blocks (read from
        the top-level config, which a bare text config lacks), attention biases, an activation
        other than SiLU, tied embeddings, a dtype other than bfloat16, no mHC, RoPE on the
        attention, shared top-k on a sparse attention layer, an indexer that does not pool keys
        or skips the tail, a router other than float32 sigmoid scores over one group with a
        selection bias and renormalized weights, grouped-query attention, and KDA without a
        forget-gate bound (``safe_gate`` false and no ``gate_lower_bound``).
        """
        quant = config.get("quantization_config")
        model_type = config.get("model_type")
        if model_type == "glm5_next":
            config = config["text_config"]
            model_type = config.get("model_type")
        if model_type != "glm5_next_text":
            raise ValueError(f"model_type {model_type!r} is not glm5_next or glm5_next_text")
        linear = config["linear_attn_config"]
        # As transformers resolves it: ``gate_lower_bound``, else the text config's
        # ``linear_lower_bound`` (-5 by default), and -5 for a None bound under ``safe_gate``.
        lower_bound = linear.get("gate_lower_bound", config.get("linear_lower_bound", -5.0))
        if lower_bound is None and linear.get("safe_gate", True):
            lower_bound = -5.0
        # Without ``indexer_types``, transformers builds them from ``index_topk_pattern`` (a
        # string's ``S``, a list's ``shared``), or else shares layer ``i`` unless
        # ``max(i - offset + 1, 0)`` is a multiple of ``index_topk_freq``.
        indexer_types = config.get("indexer_types")
        pattern = config.get("index_topk_pattern")
        if indexer_types is None and isinstance(pattern, str):
            indexer_types = ["shared" if c == "S" else "full" for c in pattern]
        elif indexer_types is None and pattern is not None:
            indexer_types = list(pattern)
        elif indexer_types is None:
            freq = max(config.get("index_topk_freq", 1), 1)
            offset = config.get("index_skip_topk_offset", 2)
            indexer_types = [
                "full" if max(i - offset + 1, 0) % freq == 0 else "shared"
                for i in range(config["num_hidden_layers"])
            ]
        # transformers reads an ``indexed_attention`` or ``full_attention`` layer as the same
        # DeepSeek sparse attention the published config names ``deepseek_sparse_attention``.
        sparse = {"indexed_attention", "full_attention", SPARSE_ATTENTION}
        layer_types = tuple(SPARSE_ATTENTION if t in sparse else t for t in config["layer_types"])
        sparse_layers = [
            i for i, layer_type in enumerate(layer_types) if layer_type == SPARSE_ATTENTION
        ]
        if sparse_layers and len(indexer_types) <= sparse_layers[-1]:
            raise ValueError("indexer_types must name a mode for every sparse attention layer")
        shared_top_k = any(indexer_types[i] == "shared" for i in sparse_layers)
        refused = {
            "quantization_config": quant is not None
            and (
                quant.get("quant_method") != "fp8"
                or quant.get("fmt", "e4m3") != "e4m3"
                or quant.get("activation_scheme", "dynamic") != "dynamic"
                or list(quant.get("weight_block_size", ())) != [128, 128]
            ),
            "attention_bias": config.get("attention_bias", False) is not False,
            "hidden_act": config.get("hidden_act", "silu") != "silu",
            "tie_word_embeddings": config.get("tie_word_embeddings", False) is not False,
            "dtype": config.get("dtype", "bfloat16") != "bfloat16",
            "mhc": config.get("mhc", True) is not True,
            "qk_rope_head_dim": config.get("qk_rope_head_dim", 0) != 0,
            "indexer_types": shared_top_k,
            "index_kpool_compress": config.get("index_kpool_compress", True) is not True,
            "index_kpool_always_select_tail": (
                config.get("index_kpool_always_select_tail", True) is not True
            ),
            "scoring_func": config.get("scoring_func", "sigmoid") != "sigmoid",
            "topk_method": config.get("topk_method", "noaux_tc") != "noaux_tc",
            "n_group": config.get("n_group", 1) != 1 or config.get("topk_group", 1) != 1,
            "norm_topk_prob": config.get("norm_topk_prob", True) is not True,
            "moe_router_dtype": config.get("moe_router_dtype", "float32") != "float32",
            "num_key_value_heads": (
                config.get("num_key_value_heads", config["num_attention_heads"])
                != config["num_attention_heads"]
            ),
            "gate_lower_bound": lower_bound is None,
        }
        if any(refused.values()):
            raise ValueError(f"unsupported config: {[k for k, v in refused.items() if v]}")
        eos = config["eos_token_id"]
        return cls(
            vocab_size=config["vocab_size"],
            hidden_size=config["hidden_size"],
            intermediate_size=config["intermediate_size"],
            moe_intermediate_size=config["moe_intermediate_size"],
            num_hidden_layers=config["num_hidden_layers"],
            layer_types=layer_types,
            mlp_layer_types=tuple(config["mlp_layer_types"]),
            linear_num_heads=linear["num_heads"],
            linear_head_dim=linear["head_dim"],
            linear_conv_kernel_dim=linear["short_conv_kernel_size"],
            linear_lower_bound=lower_bound,
            num_attention_heads=config["num_attention_heads"],
            q_lora_rank=config["q_lora_rank"],
            kv_lora_rank=config["kv_lora_rank"],
            qk_nope_head_dim=config["qk_nope_head_dim"],
            v_head_dim=config["v_head_dim"],
            index_n_heads=config["index_n_heads"],
            index_head_dim=config["index_head_dim"],
            index_topk=config["index_topk"],
            index_kpool=config["index_kpool"],
            n_routed_experts=config["n_routed_experts"],
            n_shared_experts=config["n_shared_experts"],
            num_experts_per_tok=config["num_experts_per_tok"],
            routed_scaling_factor=config["routed_scaling_factor"],
            swiglu_limit=config["swiglu_limit"],
            hc_mult=config["hc_mult"],
            hc_eps=config["hc_eps"],
            hc_sinkhorn_iters=config["hc_sinkhorn_iters"],
            rms_norm_eps=config["rms_norm_eps"],
            eos_token_id=(eos,) if isinstance(eos, int) else tuple(eos),
            num_nextn_predict_layers=config.get("num_nextn_predict_layers", 0),
        )


@dataclasses.dataclass(frozen=True)
class Glm5NextVisionConfig:
    """The GLM-5.3-Flash vision encoder, read from a Hugging Face ``glm5_next_vision`` config.

    Field names are the Hugging Face keys. A patch of ``temporal_patch_size`` frames of
    ``patch_size`` x ``patch_size`` pixels in ``in_channels`` channels is projected to
    ``hidden_size`` and run through ``depth`` pre-norm blocks of bidirectional attention, with
    2D axial RoPE over its row and column, and a clamped SwiGLU MLP. Each
    ``spatial_merge_size`` x ``spatial_merge_size`` block of patches is then merged into one
    ``out_hidden_size`` token by a convolution and a projection, LayerNorm, GELU and a clamped
    SwiGLU of width ``projection_intermediate_size``.
    """

    depth: int
    hidden_size: int
    num_heads: int
    intermediate_size: int
    out_hidden_size: int
    projection_intermediate_size: int
    patch_size: int
    temporal_patch_size: int
    in_channels: int
    spatial_merge_size: int
    rms_norm_eps: float
    swiglu_limit: float
    rope_theta: float

    def __post_init__(self) -> None:
        if self.hidden_size % self.num_heads:
            raise ValueError("hidden_size is not a whole number of heads")
        # Each head's RoPE angles are split between the row and the column, each into pairs.
        if (self.hidden_size // self.num_heads) % 4:
            raise ValueError("the head dimension is not a multiple of 4")

    @property
    def head_dim(self) -> int:
        return self.hidden_size // self.num_heads

    @property
    def patch_dim(self) -> int:
        """The values of one patch: ``in_channels * temporal_patch_size * patch_size ** 2``."""
        return self.in_channels * self.temporal_patch_size * self.patch_size**2

    @classmethod
    def from_hf(cls, config: dict) -> Glm5NextVisionConfig:
        """Read a ``glm5_next_vision`` config. Raises ``ValueError`` on another model type and
        on any setting this encoder does not compute: an activation other than SiLU, no
        attention and MLP biases, and RoPE other than axial."""
        if config.get("model_type") != "glm5_next_vision":
            raise ValueError(f"model_type {config.get('model_type')!r} is not glm5_next_vision")
        rope = config.get("rope_parameters") or {}
        refused = {
            "hidden_act": config.get("hidden_act", "silu") != "silu",
            "attention_bias": config.get("attention_bias", True) is not True,
            "rope_parameters": rope.get("rope_type", "axial") != "axial",
        }
        if any(refused.values()):
            raise ValueError(f"unsupported vision config: {[k for k, v in refused.items() if v]}")
        return cls(
            depth=config.get("depth", 24),
            hidden_size=config.get("hidden_size", 1024),
            num_heads=config.get("num_heads", 16),
            intermediate_size=config.get("intermediate_size", 4096),
            out_hidden_size=config.get("out_hidden_size", 1536),
            projection_intermediate_size=config.get("projection_intermediate_size", 10240),
            patch_size=config.get("patch_size", 14),
            temporal_patch_size=config.get("temporal_patch_size", 2),
            in_channels=config.get("in_channels", 3),
            spatial_merge_size=config.get("spatial_merge_size", 2),
            rms_norm_eps=config.get("rms_norm_eps", 1e-5),
            swiglu_limit=config.get("swiglu_limit", 10.0),
            rope_theta=rope.get("rope_theta", 10000.0),
        )


@dataclasses.dataclass(frozen=True)
class Glm5NextMultimodalConfig:
    """GLM-5.3-Flash with its vision encoder, read from a Hugging Face ``glm5_next`` config.

    Images and videos are written into the prompt as runs of ``image_token_id`` placeholders,
    one per merged token; a video's runs lie between ``video_start_token_id`` and
    ``video_end_token_id``.
    """

    text: Glm5NextConfig
    vision: Glm5NextVisionConfig
    image_token_id: int
    video_start_token_id: int
    video_end_token_id: int

    def __post_init__(self) -> None:
        if self.vision.out_hidden_size != self.text.hidden_size:
            raise ValueError(
                f"the vision encoder's out_hidden_size {self.vision.out_hidden_size} is not the "
                f"text decoder's hidden_size {self.text.hidden_size}"
            )

    @classmethod
    def from_hf(cls, config: dict) -> Glm5NextMultimodalConfig:
        """Read a ``glm5_next`` config with its ``text_config`` and ``vision_config``, refusing
        what :meth:`Glm5NextConfig.from_hf` and :meth:`Glm5NextVisionConfig.from_hf` refuse."""
        if config.get("model_type") != "glm5_next":
            raise ValueError(f"model_type {config.get('model_type')!r} is not glm5_next")
        return cls(
            text=Glm5NextConfig.from_hf(config),
            vision=Glm5NextVisionConfig.from_hf(config["vision_config"]),
            image_token_id=config.get("image_token_id", 154854),
            video_start_token_id=config.get("video_start_token_id", 154832),
            video_end_token_id=config.get("video_end_token_id", 154833),
        )

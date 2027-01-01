"""The attention kernels of package ``nvidia-h200``, by op and dispatch key."""

from tileops_nvidia_h200.attention.block_index_prepare import BlockIndexPrepareKernel
from tileops_nvidia_h200.attention.dsa.decode import DSADecodeBasicKernel, DSADecodeKernel
from tileops_nvidia_h200.attention.dsa.decode_ws import DSADecodeWSKernel
from tileops_nvidia_h200.attention.dsa.paged import DSAPagedClusterKernel, DSAPagedWSKernel
from tileops_nvidia_h200.attention.dsa.paged_mma import DSAPagedMMAKernel
from tileops_nvidia_h200.attention.fp8_lightning_index_query import FP8LightningIndexQueryKernel
from tileops_nvidia_h200.attention.fp8_lightning_indexer import (
    FP8LightningIndexerKernel,
    FP8LightningIndexerWSKernel,
)
from tileops_nvidia_h200.attention.gated_pool_compress import GatedPoolCompressKernel
from tileops_nvidia_h200.attention.gqa.bwd import (
    GQABwdMMAKernel,
    GQABwdPreprocessKernel,
    GQABwdWGMMAPipelinedKernel,
)
from tileops_nvidia_h200.attention.gqa.bwd_ws import GQABwdWSKernel
from tileops_nvidia_h200.attention.gqa.decode import (
    GQADecodeKernel,
    GQADecodeNarrowGroupKernel,
    GQADecodeSplitKernel,
)
from tileops_nvidia_h200.attention.gqa.decode_bs1 import GQADecodeBs1Kernel
from tileops_nvidia_h200.attention.gqa.decode_fp8 import GQADenseFP8DecodeKernel
from tileops_nvidia_h200.attention.gqa.decode_ws import GQADecodeWSKernel
from tileops_nvidia_h200.attention.gqa.dense import GQADenseWSKernel
from tileops_nvidia_h200.attention.gqa.dense_fp8 import GQADenseFP8Kernel
from tileops_nvidia_h200.attention.gqa.dense_persistent import GQADensePersistentWSKernel
from tileops_nvidia_h200.attention.gqa.dense_prefill import GQADensePrefillFwdKernel
from tileops_nvidia_h200.attention.gqa.dense_sliding_window import (
    GQADenseSlidingWindowBandKernel,
    GQADenseSlidingWindowKernel,
)
from tileops_nvidia_h200.attention.gqa.paged import GQAPagedFwdKernel
from tileops_nvidia_h200.attention.gqa.paged_decode_bs1 import GQADecodePagedBs1Kernel
from tileops_nvidia_h200.attention.gqa.paged_fp8_decode import GQAPagedFP8DecodeKernel
from tileops_nvidia_h200.attention.gqa.paged_fp8_ws import GQAPagedFP8WSKernel
from tileops_nvidia_h200.attention.gqa.paged_ws import GQAPagedFwdWSKernel
from tileops_nvidia_h200.attention.gqa.prefill_varlen import GQAPrefillVarlenFwdKernel
from tileops_nvidia_h200.attention.gqa.prefill_varlen_ws import (
    GQAPrefillVarlenWSFwdKernel,
    GQAVarlenPackedWSFwdKernel,
)
from tileops_nvidia_h200.attention.gqa.sliding_window_varlen import (
    GQASlidingWindowVarlenFwdWGMMAPipelinedKernel,
)
from tileops_nvidia_h200.attention.gqa.varlen_fp8 import (
    GQAVarlenFP8FwdKernel,
    GQAVarlenFP8WSFwdKernel,
)
from tileops_nvidia_h200.attention.merge_states import MergeAttentionStatesKernel
from tileops_nvidia_h200.attention.mha.decode_paged import MHADecodePagedKernel
from tileops_nvidia_h200.attention.mha.decode_paged_ws import MHADecodePagedWSKernel
from tileops_nvidia_h200.attention.mla.bwd import MLADenseBwdKernel, MLAVarlenBwdKernel
from tileops_nvidia_h200.attention.mla.bwd_ws import MLADenseBwdWSKernel, MLAVarlenBwdWSKernel
from tileops_nvidia_h200.attention.mla.decode import (
    MLADecodeMMAKernel,
    MLADecodeSeesawKernel,
    MLADecodeWSKernel,
)
from tileops_nvidia_h200.attention.mla.paged import MLAPagedFwdKernel, MLAPagedSeesawKernel
from tileops_nvidia_h200.attention.mla.prefill_varlen import MLAVarlenPrefillFwdKernel
from tileops_nvidia_h200.attention.mla.prefill_varlen_ws import MLAVarlenPrefillWSFwdKernel
from tileops_nvidia_h200.attention.mla_cache_write import MLAKVCacheWriteKernel
from tileops_nvidia_h200.attention.nsa.compressed_varlen import (
    NSACompressedFwdVarlenKernel,
    NSACompressedFwdVarlenTMAKernel,
)
from tileops_nvidia_h200.attention.nsa.tiled import NSAFwdVarlenTiledKernel
from tileops_nvidia_h200.attention.nsa.topk_varlen import NSATopKVarlenKernel
from tileops_nvidia_h200.attention.nsa.varlen import (
    NSAFwdVarlenGatherKernel,
    NSAFwdVarlenKernel,
    NSAFwdVarlenTMAKernel,
)
from tileops_nvidia_h200.attention.paged_cache_gather import (
    PagedKVCacheGatherKernel,
    PagedKVCacheGatherRowsKernel,
    PagedKVCacheGatherShortKernel,
)
from tileops_nvidia_h200.attention.paged_cache_write import PagedKVCacheWriteKernel
from tileops_nvidia_h200.attention.relu_index_scores import ReLUIndexScoresKernel
from tileops_nvidia_h200.attention.topk_select import TopKSelectKernel

__all__ = ["KERNELS"]

GQA_DENSE = {
    "gqa_dense_prefill": GQADensePrefillFwdKernel,
    "gqa_dense": GQADenseWSKernel,
    "gqa_dense_persistent": GQADensePersistentWSKernel,
    "gqa_dense_decode": GQADecodeKernel,
    "gqa_dense_decode_bs1": GQADecodeBs1Kernel,
    "gqa_dense_fp8": GQADenseFP8Kernel,
    "gqa_dense_fp8_decode": GQADenseFP8DecodeKernel,
    "gqa_dense_decode_split": GQADecodeSplitKernel,
    "gqa_dense_decode_narrow_group": GQADecodeNarrowGroupKernel,
    "gqa_dense_decode_ws": GQADecodeWSKernel,
    "gqa_dense_sliding_window": GQADenseSlidingWindowKernel,
    "gqa_dense_sliding_window_band": GQADenseSlidingWindowBandKernel,
}

KERNELS = {
    "BlockIndexPrepareFwdOp": {"prepare": BlockIndexPrepareKernel},
    # On SM90 DSADecodeWSKernel serves value dim 512 and DSADecodeKernel the other widths it
    # covers; DSADecodeBasicKernel serves every other architecture. Selection reads the
    # device when a call arrives.
    "DSADenseFwdOp": {
        "dsa_decode_ws_kernel": DSADecodeWSKernel,
        "dsa_decode_kernel": DSADecodeKernel,
        "dsa_decode_basic_kernel": DSADecodeBasicKernel,
    },
    "DSAPagedFwdOp": {
        "dsa_paged_mma_kernel": DSAPagedMMAKernel,
        "dsa_paged_cluster_kernel": DSAPagedClusterKernel,
        "dsa_paged_ws_kernel": DSAPagedWSKernel,
    },
    "FP8LightningIndexQueryFwdOp": {"fp8_lightning_index_query": FP8LightningIndexQueryKernel},
    "FP8LightningIndexerFwdOp": {
        "fp8_lightning_indexer_kernel": FP8LightningIndexerKernel,
        "fp8_lightning_indexer_ws_kernel": FP8LightningIndexerWSKernel,
    },
    "GQADenseBwdOp": {
        "gqa_bwd_preprocess_kernel": GQABwdPreprocessKernel,
        "gqa_bwd_kernel": GQABwdWGMMAPipelinedKernel,
        "gqa_bwd_ws_kernel": GQABwdWSKernel,
        "gqa_bwd_mma_kernel": GQABwdMMAKernel,
    },
    "GQADenseFwdOp": GQA_DENSE,
    "GQADenseWithLSEFwdOp": GQA_DENSE,
    "GQAPagedFwdOp": {
        "gqa_decode_paged_bs1_kernel": GQADecodePagedBs1Kernel,
        "gqa_paged_varlen_kernel": GQAPagedFwdKernel,
        "gqa_paged_ws_kernel": GQAPagedFwdWSKernel,
        "gqa_paged_fp8_decode_kernel": GQAPagedFP8DecodeKernel,
        "gqa_paged_fp8_ws_kernel": GQAPagedFP8WSKernel,
    },
    "GQAVarlenFwdOp": {
        "gqa_varlen": GQAPrefillVarlenFwdKernel,
        "gqa_varlen_ws": GQAPrefillVarlenWSFwdKernel,
        "gqa_varlen_packed_ws": GQAVarlenPackedWSFwdKernel,
        "gqa_varlen_sliding_window": GQASlidingWindowVarlenFwdWGMMAPipelinedKernel,
        "gqa_varlen_fp8": GQAVarlenFP8FwdKernel,
        "gqa_varlen_fp8_ws": GQAVarlenFP8WSFwdKernel,
    },
    "GatedPoolCompressFwdOp": {"gated_pool_compress": GatedPoolCompressKernel},
    "MHAPagedFwdOp": {
        "mha_decode_paged_kernel": MHADecodePagedKernel,
        "mha_decode_paged_ws_kernel": MHADecodePagedWSKernel,
    },
    "MLADenseBwdOp": {
        "mla_dense_bwd": MLADenseBwdKernel,
        "mla_dense_bwd_ws": MLADenseBwdWSKernel,
    },
    "MLADenseDecodeFwdOp": {
        "mla_decode_kernel": MLADecodeWSKernel,
        "mla_decode_mma_kernel": MLADecodeMMAKernel,
        "mla_decode_seesaw_kernel": MLADecodeSeesawKernel,
    },
    "MLAKVCacheWriteFwdOp": {"mla_cache_write_kernel": MLAKVCacheWriteKernel},
    "MLAPagedFwdOp": {
        "mla_paged": MLAPagedFwdKernel,
        "mla_paged_seesaw": MLAPagedSeesawKernel,
    },
    "MLAVarlenBwdOp": {
        "mla_varlen_bwd": MLAVarlenBwdKernel,
        "mla_varlen_bwd_ws": MLAVarlenBwdWSKernel,
    },
    "MLAVarlenFwdOp": {
        "mla_varlen_fwd": MLAVarlenPrefillFwdKernel,
        "mla_varlen_fwd_ws": MLAVarlenPrefillWSFwdKernel,
    },
    "MergeAttentionStatesFwdOp": {"merge_attention_states_kernel": MergeAttentionStatesKernel},
    "NSACompressedVarlenFwdOp": {
        "nsa_compressed_fwd_varlen_kernel": NSACompressedFwdVarlenKernel,
        "nsa_compressed_fwd_varlen_tma_kernel": NSACompressedFwdVarlenTMAKernel,
    },
    "NSATopKVarlenFwdOp": {"nsa_topk_varlen_kernel": NSATopKVarlenKernel},
    "NSAVarlenFwdOp": {
        "nsa_fwd_varlen_kernel": NSAFwdVarlenKernel,
        "nsa_fwd_varlen_tma_kernel": NSAFwdVarlenTMAKernel,
        "nsa_fwd_varlen_gather_kernel": NSAFwdVarlenGatherKernel,
        "nsa_fwd_varlen_tiled_kernel": NSAFwdVarlenTiledKernel,
    },
    "PagedKVCacheGatherFwdOp": {
        "paged_cache_gather_kernel": PagedKVCacheGatherKernel,
        "paged_cache_gather_rows_kernel": PagedKVCacheGatherRowsKernel,
        "paged_cache_gather_short_kernel": PagedKVCacheGatherShortKernel,
    },
    "PagedKVCacheWriteFwdOp": {"paged_cache_write_kernel": PagedKVCacheWriteKernel},
    "ReLUIndexScoresFwdOp": {"relu_index_scores": ReLUIndexScoresKernel},
    "TopKSelectFwdOp": {"topk_select_kernel": TopKSelectKernel},
}

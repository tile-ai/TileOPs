"""The attention kernels of package ``nvidia-h200``, by op and dispatch key."""

from tileops._kernels.attention.block_index_prepare import BlockIndexPrepareKernel
from tileops._kernels.attention.dsa.decode import DSADecodeBasicKernel, DSADecodeKernel
from tileops._kernels.attention.dsa.decode_ws import DSADecodeWSKernel
from tileops._kernels.attention.dsa.paged import DSAPagedClusterKernel, DSAPagedWSKernel
from tileops._kernels.attention.dsa.paged_mma import DSAPagedMMAKernel
from tileops._kernels.attention.fp8_lightning_index_query import FP8LightningIndexQueryKernel
from tileops._kernels.attention.fp8_lightning_indexer import (
    FP8LightningIndexerKernel,
    FP8LightningIndexerWSKernel,
)
from tileops._kernels.attention.gated_pool_compress import GatedPoolCompressKernel
from tileops._kernels.attention.gqa.bwd import (
    GQABwdMMAKernel,
    GQABwdPreprocessKernel,
    GQABwdWGMMAPipelinedKernel,
)
from tileops._kernels.attention.gqa.bwd_ws import GQABwdWSKernel
from tileops._kernels.attention.gqa.decode import (
    GQADecodeKernel,
    GQADecodeNarrowGroupKernel,
    GQADecodeSplitKernel,
)
from tileops._kernels.attention.gqa.decode_bs1 import GQADecodeBs1Kernel
from tileops._kernels.attention.gqa.decode_fp8 import GQADenseFP8DecodeKernel
from tileops._kernels.attention.gqa.decode_ws import GQADecodeWSKernel
from tileops._kernels.attention.gqa.dense import GQADenseWSKernel
from tileops._kernels.attention.gqa.dense_fp8 import GQADenseFP8Kernel
from tileops._kernels.attention.gqa.dense_persistent import GQADensePersistentWSKernel
from tileops._kernels.attention.gqa.dense_prefill import GQADensePrefillFwdKernel
from tileops._kernels.attention.gqa.dense_sliding_window import (
    GQADenseSlidingWindowBandKernel,
    GQADenseSlidingWindowKernel,
)
from tileops._kernels.attention.gqa.paged import GQAPagedFwdKernel
from tileops._kernels.attention.gqa.paged_decode_bs1 import GQADecodePagedBs1Kernel
from tileops._kernels.attention.gqa.paged_fp8_decode import GQAPagedFP8DecodeKernel
from tileops._kernels.attention.gqa.paged_fp8_ws import GQAPagedFP8WSKernel
from tileops._kernels.attention.gqa.paged_ws import GQAPagedFwdWSKernel
from tileops._kernels.attention.gqa.prefill_varlen import GQAPrefillVarlenFwdKernel
from tileops._kernels.attention.gqa.prefill_varlen_ws import (
    GQAPrefillVarlenWSFwdKernel,
    GQAVarlenPackedWSFwdKernel,
)
from tileops._kernels.attention.gqa.sliding_window_varlen import (
    GQASlidingWindowVarlenFwdWGMMAPipelinedKernel,
)
from tileops._kernels.attention.gqa.varlen_fp8 import GQAVarlenFP8FwdKernel, GQAVarlenFP8WSFwdKernel
from tileops._kernels.attention.merge_states import MergeAttentionStatesKernel
from tileops._kernels.attention.mha.decode_paged import MHADecodePagedKernel
from tileops._kernels.attention.mha.decode_paged_ws import MHADecodePagedWSKernel
from tileops._kernels.attention.mla.bwd import MLADenseBwdKernel, MLAVarlenBwdKernel
from tileops._kernels.attention.mla.bwd_ws import MLADenseBwdWSKernel, MLAVarlenBwdWSKernel
from tileops._kernels.attention.mla.decode import (
    MLADecodeMMAKernel,
    MLADecodeSeesawKernel,
    MLADecodeWSKernel,
)
from tileops._kernels.attention.mla.paged import MLAPagedFwdKernel, MLAPagedSeesawKernel
from tileops._kernels.attention.mla.prefill_varlen import MLAVarlenPrefillFwdKernel
from tileops._kernels.attention.mla.prefill_varlen_ws import MLAVarlenPrefillWSFwdKernel
from tileops._kernels.attention.mla_cache_write import MLAKVCacheWriteKernel
from tileops._kernels.attention.nsa.compressed_varlen import (
    NSACompressedFwdVarlenKernel,
    NSACompressedFwdVarlenTMAKernel,
)
from tileops._kernels.attention.nsa.tiled import NSAFwdVarlenTiledKernel
from tileops._kernels.attention.nsa.topk_varlen import NSATopKVarlenKernel
from tileops._kernels.attention.nsa.varlen import (
    NSAFwdVarlenGatherKernel,
    NSAFwdVarlenKernel,
    NSAFwdVarlenTMAKernel,
)
from tileops._kernels.attention.paged_cache_gather import (
    PagedKVCacheGatherKernel,
    PagedKVCacheGatherRowsKernel,
    PagedKVCacheGatherShortKernel,
)
from tileops._kernels.attention.paged_cache_write import PagedKVCacheWriteKernel
from tileops._kernels.attention.relu_index_scores import ReLUIndexScoresKernel
from tileops._kernels.attention.topk_select import TopKSelectKernel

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

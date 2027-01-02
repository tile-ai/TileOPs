"""Linear-attention kernels: DeltaNet, Gated DeltaNet (GDN) and Gated Linear Attention (GLA).

Kimi Delta Attention (KDA) lives in the ``kda`` subpackage: the gated delta rule whose
decay is one log-space value per key channel.

The DeltaNet and GLA chunked kernels share the V-tile width rule (``value_tile``); the
DeltaNet forward also tunes through ``deltanet.autotune``. Each algorithm's chunk,
recurrent and inference implementations live together in its subpackage. The
gated and ungated DeltaNet inference kernels share ``delta_decode``."""

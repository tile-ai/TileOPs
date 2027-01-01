import torch

from tileops_nvidia_h200.tiling import align_up

# The chunk length the chunked prefill programs are built with. The shared-memory plan
# below sizes their tiles from it, so the plan and every program it sizes must agree.
CHUNK_SIZE = 64


def fp32_exponent_range(dtype):
    """Whether *dtype*, a torch dtype or its name, keeps FP32's exponent range, so a factor in it
    overflows and flushes where an FP32 factor would."""
    dtype = dtype if isinstance(dtype, torch.dtype) else getattr(torch, dtype)
    return torch.finfo(dtype).tiny <= torch.finfo(torch.float32).tiny


def packed_offsets(batch, seq_len, cu_seqlens, device):
    if cu_seqlens is not None:
        return cu_seqlens
    return torch.arange(0, (batch + 1) * seq_len, seq_len, dtype=torch.int64, device=device)


def scan_value_tile(value_tile, arch, *, total, num_seqs, value_heads, dim):
    minimum_tokens = 4096
    sparse_heads = 8
    medium_heads = 16
    medium_tokens = 16384
    narrow_value_tile = 16
    long_tokens = 65536
    long_value_tile = 32
    if (
        num_seqs == 1
        and total >= minimum_tokens
        and (
            value_heads <= sparse_heads or (value_heads <= medium_heads and total <= medium_tokens)
        )
        and dim == 128
        and arch == 89
    ):
        return min(value_tile, narrow_value_tile)
    if (
        arch == 89
        and dim == 128
        and num_seqs == 1
        and value_heads == medium_heads
        and medium_tokens < total <= long_tokens
    ):
        return min(value_tile, long_value_tile)
    return value_tile


def _prepare_bytes(dim, element, sequences, lean, staged_bytes):
    tiles = 4 * CHUNK_SIZE * dim * element + 4 * CHUNK_SIZE * dim + 4 * CHUNK_SIZE + staged_bytes
    inverse = 2 * CHUNK_SIZE * CHUNK_SIZE * element
    if lean:
        inverse = max(0, inverse - CHUNK_SIZE * dim * element)
    return tiles + inverse + align_up(4 * (sequences + 1), 16)


def _scan_bytes(dim, value_tile, element, sequences):
    tiles = dim * value_tile + 3 * CHUNK_SIZE * dim + CHUNK_SIZE * (CHUNK_SIZE + value_tile)
    return tiles * element + align_up(4 * (sequences + 1), 16)


def _walk_bytes(dim, element, sequences, arch):
    """The state walk's shared memory at its widest value tile, which it takes once its CTAs
    outnumber the SMs: the state, the chunk's ``w``, ``kg``, ``u`` and new values, on SM90 the
    gated query and attention its outputs read, the decay and the sequences' offsets. On SM90,
    where TileLang rounds the dynamic pool up to 1 KB, 1 KB more holds the static words the
    device's opt-in limit counts beside it."""
    tiles = dim * dim + 4 * CHUNK_SIZE * dim
    static = 0
    if arch == 90:
        tiles += CHUNK_SIZE * dim + CHUNK_SIZE * CHUNK_SIZE
        static = 1024
    return tiles * element + 4 * dim + align_up(4 * (sequences + 1), 16) + static


def launch_plan(dim, element, sequences, budget, arch, *, staged_bytes=0, walk=False):
    """The chunk programs' (lean, value tile), or ``None`` past *budget*; *staged_bytes* counts
    what the referenced SM90 preparation stages in shared memory beside its tiles, and *walk*
    that the scan is the state walk, whose tiles the plan must also fit."""

    def fits(size):
        return (align_up(size, 1024) if arch == 90 else size) <= budget

    if walk and not fits(_walk_bytes(dim, element, sequences, arch)):
        return None
    lean = not fits(_prepare_bytes(dim, element, sequences, False, staged_bytes))
    if lean and not fits(_prepare_bytes(dim, element, sequences, True, staged_bytes)):
        return None
    for value_tile in (dim, dim // 2):
        if fits(_scan_bytes(dim, value_tile, element, sequences)):
            return lean, value_tile
    return None


def host_lengths(batch, seq_len, cu_seqlens, cu_seqlens_cpu):
    """Each sequence's length as the host knows it, or ``None`` for packed offsets that live on
    the device only."""
    if cu_seqlens is None:
        return (seq_len,) * batch
    if cu_seqlens_cpu is None:
        return None
    return tuple(int(length) for length in (cu_seqlens_cpu[1:] - cu_seqlens_cpu[:-1]))


def partitions_fit_heads(heads, num_chunks):
    """Whether a call over *heads* heads and *num_chunks* chunks has few enough heads for its
    split sequences to fill idle SMs."""
    return heads <= 40 or (heads <= 64 and num_chunks >= 128)


def split_sequences(sequence_lengths, width):
    """Where sequences of *sequence_lengths* split into partitions of *width* chunks.

    Every split lands on a chunk boundary, so only a sequence's last partition is short.

    Returns:
        ``(raw_offsets, offsets, sequence_of, first_of, last)`` lists: the sequences' packed
        offsets, the partitions' packed offsets, each partition's sequence, each sequence's
        first partition followed by the partition count, and whether each partition is its
        sequence's last.
    """
    raw_offsets = [0]
    for length in sequence_lengths:
        raw_offsets.append(raw_offsets[-1] + length)
    offsets, sequence_of, first_of, last = [], [], [0], []
    for sequence, (start, end) in enumerate(zip(raw_offsets, raw_offsets[1:], strict=False)):
        for offset in range(start, end, width * CHUNK_SIZE):
            offsets.append(offset)
            sequence_of.append(sequence)
            last.append(False)
        last[-1] = True
        first_of.append(len(offsets))
    offsets.append(raw_offsets[-1])
    return raw_offsets, offsets, sequence_of, first_of, last

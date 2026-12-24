"""Ascend NPU hardware profiling via CANN FFTS and STARS binary traces.

Mirrors the CUPTI collector in ``tileops._utils.cupti`` for ``npu`` devices:

- Each iteration flushes the device cache with a 1 GiB ``int32`` kernel before launching
  the timed callable.
- By default, all repeats run inside one ``torch_npu.profiler`` session bracketed by
  flush-kernel markers, and :func:`partition_session` slices the captured FFTS trace into
  one :class:`~tileops._utils.cupti.Sample` per iteration.
- When the captured topology cannot be partitioned cleanly inside a single session
  (multiple streams, named AICPU tasks, or STARS DMA copies), :func:`collect_msprof`
  falls back to isolated per-iteration profiler captures parsed by
  :func:`parse_isolated_window`, combining FFTS kernel records with STARS records absent
  from FFTS.
- Device-to-device copy tasks (FFTS copy kernels and STARS DMA copies) follow the same
  ``count_copies`` / ``uncounted_copy_ms`` contract as CUPTI.

Every reading fails closed on truncated records, invalid timestamps, unresolved flush
markers, or uncovered named tasks so attribution defects never surface as silent timings.
"""

from __future__ import annotations

import collections
import json
import math
import struct
import tempfile
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import torch

from tileops._utils.cupti import Sample

__all__ = [
    "L2_FLUSH_ISOLATED",
    "L2_FLUSH_SESSION",
    "MsprofAttributionError",
    "MsprofError",
    "UnsupportedTopologyError",
    "collect_msprof",
    "decode_stars",
    "parse_ffts_tasks",
    "parse_isolated_window",
    "partition_session",
    "resolve_kernel_names",
]

# Cache preparation identifiers matching the ``_L2_FLUSH_*`` contract in ``benchmarks.timing``.
L2_FLUSH_SESSION = "msprof-flush-1gib-session"
L2_FLUSH_ISOLATED = "msprof-flush-1gib-isolated"

# Substring resolved from ``tilelang.profiler.msprof.get_msprof_cache_flush_kernel``.
_FLUSH_KERNEL_NAME_MARKER = "_tilelang_profiler_cache_flush"
# CANN STARS SQE types for AICPU tasks absent from FFTS records.
_STARS_AICPU_TYPES = frozenset({4, 5})
# CANN STARS SQE types for hardware DMA memory copies absent from FFTS records
# (ChipV6SqeType: UBDMA=9, ASYNCDMA=10, SDMA_SQE=11).
_STARS_DMA_TYPES = frozenset({9, 10, 11})

# Per-device caches: flush kernel + 1 GiB buffer, small end-marker pair, and self-test state.
_FLUSH_CACHE: dict[int, tuple[Any, torch.Tensor]] = {}
_MARKER_CACHE: dict[int, tuple[Any, torch.Tensor]] = {}
_MARKER_VERIFIED: set[int] = set()


class MsprofError(RuntimeError):
    """The Ascend profiler runtime is unavailable or could not be operated."""


class MsprofAttributionError(Exception):
    """A CANN FFTS/STARS trace could not be attributed to logical benchmark calls."""


class UnsupportedTopologyError(MsprofAttributionError):
    """A single-session trace uses a topology that requires isolated per-repeat capture."""


def _union_ticks(intervals: list[tuple[int, int]]) -> int:
    """Measure of the union of closed ``[start, end]`` HWTS tick intervals."""
    if not intervals:
        return 0
    ordered = sorted(intervals)
    total = 0
    start, end = ordered[0]
    for s, e in ordered[1:]:
        if s > end:
            total += end - start
            start, end = s, e
        elif e > end:
            end = e
    return total + (end - start)


def _span_ticks(intervals: list[tuple[int, int]]) -> int:
    """Earliest start to latest end across *intervals* in HWTS ticks."""
    if not intervals:
        return 0
    return max(e for _, e in intervals) - min(s for s, _ in intervals)


def _ticks_to_ms(ticks: int, hwts_mhz: float) -> float:
    """Convert an HWTS tick delta to milliseconds using *hwts_mhz* (ticks per microsecond)."""
    return ticks / (hwts_mhz * 1000.0)


def _slice_sort_key(path: Path) -> tuple[str, str, int, int, str]:
    """Sort CANN ``*.slice_<N>`` files numerically by slice index within each stream."""
    stem, sep, suffix = path.name.rpartition(".slice_")
    if sep and suffix.isascii() and suffix.isdigit():
        return (str(path.parent), stem, 0, int(suffix), path.name)
    return (str(path.parent), stem if sep else path.name, 1, 0, path.name)


def _iter_slice_files(prof_path: Path, pattern: str) -> list[Path]:
    """Return non-marker CANN slice files matching *pattern* in numeric slice order."""
    paths: list[Path] = []
    for path in prof_path.rglob(pattern):
        if not path.is_file() or path.name.endswith((".done", ".complete")):
            continue
        _stem, sep, suffix = path.name.rpartition(".slice_")
        if not (sep and suffix.isascii() and suffix.isdigit()):
            raise MsprofAttributionError(f"Unexpected CANN slice filename: {path}")
        paths.append(path)
    return sorted(paths, key=_slice_sort_key)


def _device_info_path(device_dir: Path) -> Path:
    """Resolve CANN's ``info.json.<device_id>`` metadata file inside *device_dir*."""
    if device_dir.name.startswith("device_"):
        dev_id = device_dir.name.removeprefix("device_")
        if not (dev_id.isascii() and dev_id.isdigit()):
            raise MsprofAttributionError(f"Invalid Ascend device directory name: {device_dir}")
        expected = device_dir / f"info.json.{dev_id}"
        if expected.is_file():
            return expected
        raise MsprofAttributionError(f"Missing device clock metadata: {expected}")
    candidates = [
        path
        for path in sorted(device_dir.glob("info.json.*"))
        if path.is_file()
        and (suffix := path.name.removeprefix("info.json.")).isascii()
        and suffix.isdigit()
    ]
    if len(candidates) == 1:
        return candidates[0]
    if not candidates:
        raise MsprofAttributionError(f"Missing device clock metadata in {device_dir}")
    names = [path.name for path in candidates]
    raise MsprofAttributionError(f"Ambiguous device clock metadata in {device_dir}: {names}")


def _read_hwts_mhz(info_path: Path, *, check_platform: bool = False) -> float:
    """Read and validate ``hwts_frequency`` (MHz) from CANN's ``info.json.<id>``."""
    if not info_path.is_file():
        raise MsprofAttributionError(f"Missing device clock metadata: {info_path}")
    try:
        info = json.loads(info_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, ValueError) as exc:
        raise MsprofAttributionError(
            f"Malformed device clock metadata in {info_path}: {exc}"
        ) from exc
    if not isinstance(info, dict):
        raise MsprofAttributionError(f"Invalid device clock metadata in {info_path}")
    # Ascend V6 (AcsqTaskV6) is the only STARS layout decoded here.
    if check_platform and str(info.get("platform_version")) != "15":
        raise MsprofAttributionError(
            f"Unsupported Ascend STARS platform_version: {info.get('platform_version')!r}"
        )
    device_info = info.get("DeviceInfo")
    if (
        not isinstance(device_info, list)
        or not device_info
        or not isinstance(device_info[0], dict)
        or "hwts_frequency" not in device_info[0]
    ):
        raise MsprofAttributionError(f"Missing DeviceInfo hwts_frequency in {info_path}")
    raw_freq = device_info[0]["hwts_frequency"]
    if isinstance(raw_freq, bool):
        raise MsprofAttributionError(f"Invalid HWTS frequency in {info_path}: {raw_freq!r}")
    try:
        hwts_mhz = float(raw_freq)
    except (TypeError, ValueError, OverflowError) as exc:
        raise MsprofAttributionError(
            f"Invalid HWTS frequency in {info_path}: {raw_freq!r}"
        ) from exc
    if not math.isfinite(hwts_mhz) or hwts_mhz <= 0:
        raise MsprofAttributionError(f"Invalid HWTS frequency: {hwts_mhz}")
    return hwts_mhz


def _is_copy_task_name(name: str) -> bool:
    """Return True when *name* identifies a CANN device-to-device copy kernel."""
    # Plain contiguous copies, the Ascend ``cudaMemcpyAsync``; strided copies such as
    # ``ViewCopy`` and ``CopyWithStride`` count as compute, matching CUPTI.
    return name.startswith(("TensorMove", "Memcpy", "MemCpy"))


def _build_sample(
    tasks: list[dict[str, Any]],
    hwts_mhz: float,
    *,
    count_copies: bool,
    empty_error: str,
    non_positive_error: str,
) -> Sample:
    """Aggregate attributed tasks (in raw HWTS ticks) into one ``Sample``."""
    uncounted_copy_ms = 0.0
    if not count_copies:
        copies = [t for t in tasks if t["is_copy"]]
        if copies:
            copy_ticks = _union_ticks([(t["start_ticks"], t["end_ticks"]) for t in copies])
            uncounted_copy_ms = _ticks_to_ms(copy_ticks, hwts_mhz)
        kept = [t for t in tasks if not t["is_copy"]]
    else:
        kept = tasks
    if not kept:
        raise MsprofAttributionError(empty_error)
    intervals = [(t["start_ticks"], t["end_ticks"]) for t in kept]
    busy_ms = _ticks_to_ms(_union_ticks(intervals), hwts_mhz)
    if busy_ms <= 0:
        raise MsprofAttributionError(non_positive_error)
    return Sample(
        device_busy_ms=busy_ms,
        latency_ms=_ticks_to_ms(_span_ticks(intervals), hwts_mhz),
        n_kernels=len(kept),
        uncounted_copy_ms=uncounted_copy_ms,
    )


def _load_torch_npu():
    """Import ``torch_npu`` lazily, raising :class:`MsprofError` when unavailable."""
    try:
        import torch_npu
    except Exception as exc:
        raise MsprofError("torch_npu is unavailable in this environment.") from exc
    if not hasattr(torch_npu, "profiler"):
        raise MsprofError("torch_npu.profiler is unavailable in this torch_npu build.")
    return torch_npu


def _load_flush_builder():
    """Import TileLang's Ascend cache-flush kernel builder lazily."""
    try:
        from tilelang.profiler.msprof import get_msprof_cache_flush_kernel
    except Exception as exc:
        raise MsprofError(
            "tilelang.profiler.msprof.get_msprof_cache_flush_kernel is unavailable."
        ) from exc
    return get_msprof_cache_flush_kernel


def get_flush_kernel(device: torch.device) -> tuple[Any, torch.Tensor]:
    """Return the cached 1 GiB ``int32`` flush kernel and buffer for *device*.

    Args:
        device: Target NPU device (with index populated).

    Returns:
        ``(kernel, buffer)`` cached once per NPU device index.
    """
    index = device.index or 0
    cached = _FLUSH_CACHE.get(index)
    if cached is not None:
        return cached
    builder = _load_flush_builder()
    # 1 GiB of int32 saturates Ascend 950 L2 eviction; a larger buffer changes nothing.
    numel = (1 << 30) // 4
    buf = torch.empty(numel, dtype=torch.int32, device=torch.device("npu", index))
    kernel = builder(numel, "int32")
    _FLUSH_CACHE[index] = (kernel, buf)
    return kernel, buf


def _get_end_marker(device: torch.device) -> tuple[Any, torch.Tensor]:
    """Return the cached small flush-marker kernel and buffer for *device*."""
    index = device.index or 0
    cached = _MARKER_CACHE.get(index)
    if cached is not None:
        return cached
    builder = _load_flush_builder()
    # The smallest size giving the int32 flush kernel any work: it runs
    # ``numel // 8192 // 64`` tiles per core, which is zero below 64 x 8192 elements.
    numel = 64 * 8192
    buf = torch.empty(numel, dtype=torch.int32, device=torch.device("npu", index))
    kernel = builder(numel, "int32")
    _MARKER_CACHE[index] = (kernel, buf)
    return kernel, buf


def flush_cache(device: torch.device) -> None:
    """Launch the 1 GiB Ascend L2 cache-flush kernel on *device*."""
    kernel, buf = get_flush_kernel(device)
    kernel(buf)


def resolve_kernel_names(prof_path: Path) -> dict[int, str]:
    """Map each raw device task sequence ID in *prof_path* to its kernel name.

    Reads CANN's ``*hash_dic.slice_*`` and ``*task_track.slice_*`` binary files.

    Args:
        prof_path: Directory holding one ``torch_npu.profiler`` capture.

    Returns:
        Mapping from task sequence ID to resolved kernel name.

    Raises:
        MsprofAttributionError: A task-track file is truncated or assigns conflicting names
            to the same task sequence ID.
    """
    prof_path = Path(prof_path)
    hash_to_name: dict[int, str] = {}
    for path in _iter_slice_files(prof_path, "*hash_dic.slice_*"):
        text = path.read_bytes().decode("utf-8", errors="replace")
        for line in text.strip().split("\n"):
            parts = line.split(":", 1)
            if len(parts) != 2:
                continue
            try:
                digest = int(parts[0])
            except ValueError:
                continue
            if digest >= 2**63:
                digest -= 2**64
            hash_to_name[digest] = parts[1]

    seq_to_name: dict[int, str] = {}
    for values in _task_records(prof_path):
        seq = (values[3] >> 32) & 0xFFFFFFFF
        name_hash = values[5]
        if name_hash != 0:
            name = hash_to_name.get(name_hash, f"<unknown {name_hash}>")
            if seq in seq_to_name and seq_to_name[seq] != name:
                raise MsprofAttributionError(f"Conflicting kernel names for device task {seq}")
            seq_to_name[seq] = name
    return seq_to_name


def _task_records(prof_path: Path) -> Iterator[tuple[int, ...]]:
    """The eight int64 fields of each 64-byte record of the task-track files in *prof_path*."""
    for path in _iter_slice_files(prof_path, "*task_track.slice_*"):
        raw = path.read_bytes()
        if len(raw) % 64:
            raise MsprofAttributionError(f"Truncated task track file: {path}")
        for offset in range(0, len(raw), 64):
            yield struct.unpack_from("<8q", raw, offset)


def _task_streams(prof_path: Path) -> dict[int, set[int]]:
    """Map each task sequence ID in *prof_path* to the set of stream IDs that launched it."""
    streams: dict[int, set[int]] = collections.defaultdict(set)
    for values in _task_records(prof_path):
        streams[(values[3] >> 32) & 0xFFFFFFFF].add((values[3] >> 16) & 0xFFFF)
    return streams


def parse_ffts_tasks(
    prof_path: Path,
    names: dict[int, str],
    *,
    exclude_name_marker: str | None = None,
    require_marker_seen: bool = False,
) -> tuple[list[dict[str, Any]], set[int]]:
    """Decode distinct FFTS kernel tasks from *prof_path*.

    AIC and AIV sub-records belonging to the same ``(task_id, context_id)`` are merged into
    one task span covering ``[min(start_ticks), max(end_ticks)]``.

    Args:
        prof_path: Directory holding one ``torch_npu.profiler`` capture.
        names: Sequence-ID-to-name mapping from :func:`resolve_kernel_names`.
        exclude_name_marker: Optional substring identifying flush/marker tasks to exclude.
        require_marker_seen: When true with *exclude_name_marker*, raise if no matching
            marker task appears in the trace.

    Returns:
        ``(tasks, all_ffts_seqs)`` where *tasks* excludes filtered markers and
        *all_ffts_seqs* contains every sequence ID observed in FFTS records.

    Raises:
        MsprofAttributionError: Records are truncated, malformed, ambiguous across streams,
            missing an expected marker, or empty.
    """
    prof_path = Path(prof_path)
    streams = _task_streams(prof_path)
    groups: dict[tuple[int, int], list[tuple[str, int, int]]] = collections.defaultdict(list)
    all_seqs: set[int] = set()
    hwts_mhz: float | None = None

    for path in _iter_slice_files(prof_path, "ffts_profile*.slice_*"):
        file_mhz = _read_hwts_mhz(_device_info_path(path.parent.parent))
        if hwts_mhz is not None and file_mhz != hwts_mhz:
            raise MsprofAttributionError(
                f"Inconsistent HWTS frequency across FFTS slices: {hwts_mhz} vs {file_mhz}"
            )
        hwts_mhz = file_mhz
        raw = path.read_bytes()
        if len(raw) % 128:
            raise MsprofAttributionError(f"Truncated FFTS profile file: {path}")
        for offset in range(0, len(raw), 128):
            values = struct.unpack_from("<16q", raw, offset)
            if values[1] == 0:
                continue
            func = values[0] & 63
            # 0x2A: the AIC/AIV kernel execution packet.
            if func != 0x2A:
                raise MsprofAttributionError(f"Unsupported FFTS record function: {hex(func)}")
            if values[15] < values[14] or values[14] <= 0:
                raise MsprofAttributionError("Invalid FFTS kernel timestamp")
            role = "AIV" if values[2] >= (1 << 31) else "AIC"
            task_id = (values[0] >> 32) & 0xFFFFFFFF
            context_id = (values[2] >> 16) & 0xFFFF
            all_seqs.add(task_id)
            groups[(task_id, context_id)].append((role, values[14], values[15]))

    tasks: list[dict[str, Any]] = []
    marker_seen = False
    for (task_id, context_id), records in sorted(groups.items()):
        task_streams = streams[task_id]
        if len(task_streams) > 1:
            raise MsprofAttributionError(f"Ambiguous multi-stream FFTS task ID: {task_id}")
        for role in {r[0] for r in records}:
            intervals = {(s, e) for r, s, e in records if r == role}
            if len(intervals) > 1:
                raise MsprofAttributionError(
                    f"Repeated FFTS (task_id={task_id}, context={context_id}) identity for {role}"
                )
        start_ticks = min(r[1] for r in records)
        end_ticks = max(r[2] for r in records)
        name = names.get(task_id, "")
        is_marker = bool(exclude_name_marker) and exclude_name_marker in name
        marker_seen = marker_seen or is_marker
        if is_marker:
            continue
        tasks.append(
            {
                "task_id": task_id,
                "context_id": context_id,
                "stream_ids": sorted(task_streams),
                "name": name,
                "start_ticks": start_ticks,
                "end_ticks": end_ticks,
                "hwts_mhz": hwts_mhz,
            }
        )

    if require_marker_seen and exclude_name_marker and not marker_seen:
        raise MsprofAttributionError(
            f"Flush marker {exclude_name_marker!r} did not resolve in the FFTS trace"
        )
    return tasks, all_seqs


def decode_stars(
    prof_path: Path,
    names: dict[int, str],
    ffts_seqs: set[int],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Decode Ascend V6 STARS records and identify named AICPU tasks absent from FFTS.

    Args:
        prof_path: Directory holding one ``torch_npu.profiler`` capture.
        names: Sequence-ID-to-name mapping from :func:`resolve_kernel_names`.
        ffts_seqs: Sequence IDs already present in FFTS records.

    Returns:
        ``(all_tasks, added_aicpu)`` where *added_aicpu* holds named AICPU tasks absent
        from *ffts_seqs*, with raw HWTS tick spans and ``hwts_mhz``.

    Raises:
        MsprofAttributionError: Platform version is unsupported, records are truncated or
            unmatched, a named task is uncovered, or a non-AICPU named task is absent from
            FFTS.
    """
    prof_path = Path(prof_path)
    tasks: list[dict[str, Any]] = []
    streams_by_key: dict[tuple[Path, str], list[Path]] = collections.defaultdict(list)
    for path in _iter_slice_files(prof_path, "stars_soc.data.*.slice_*"):
        stem = path.name.rpartition(".slice_")[0]
        streams_by_key[(path.parent, stem)].append(path)

    overall_mhz: float | None = None
    for (data_dir, _stem), paths in streams_by_key.items():
        hwts_mhz = _read_hwts_mhz(_device_info_path(data_dir.parent), check_platform=True)
        if overall_mhz is not None and hwts_mhz != overall_mhz:
            raise MsprofAttributionError(
                f"Inconsistent HWTS frequency across STARS slices: {overall_mhz} vs {hwts_mhz}"
            )
        overall_mhz = hwts_mhz
        pending: dict[tuple[int, int], int] = {}
        for path in paths:
            raw = path.read_bytes()
            if len(raw) % 32:
                raise MsprofAttributionError(f"Truncated STARS record file: {path}")
            for values in struct.iter_unpack("<4HQHH3L", raw):
                if values[1] != 0x6BD3:
                    raise MsprofAttributionError(f"Unexpected STARS record magic: {hex(values[1])}")
                func = values[0] & 63
                if func not in (0, 1):
                    continue
                seq = values[2] + (values[3] << 16)
                kind = values[0] >> 10
                key = (seq, kind)
                if func == 0:
                    if key in pending:
                        raise MsprofAttributionError(f"Duplicate STARS start record for {key}")
                    pending[key] = values[4]
                else:
                    if key not in pending:
                        raise MsprofAttributionError(f"Unmatched STARS end record for {key}")
                    start_ticks = pending.pop(key)
                    end_ticks = values[4]
                    if end_ticks < start_ticks:
                        raise MsprofAttributionError(f"Negative STARS duration for {key}")
                    tasks.append(
                        {
                            "seq": seq,
                            "type": kind,
                            "name": names.get(seq),
                            "start_ticks": start_ticks,
                            "end_ticks": end_ticks,
                            "hwts_mhz": hwts_mhz,
                            "ffts_counted": seq in ffts_seqs,
                        }
                    )
        if pending:
            raise MsprofAttributionError(f"Unmatched STARS start records: {sorted(pending)}")

    non_ffts_types = _STARS_AICPU_TYPES | _STARS_DMA_TYPES
    covered = ffts_seqs | {t["seq"] for t in tasks if t["type"] in non_ffts_types}
    missing = {seq: name for seq, name in names.items() if seq not in covered}
    if missing:
        raise MsprofAttributionError(f"Uncovered tracked kernels in trace: {missing}")

    added_aicpu = [
        t for t in tasks if t["name"] and not t["ffts_counted"] and t["type"] in _STARS_AICPU_TYPES
    ]
    non_covered = [
        t for t in tasks if t["name"] and not t["ffts_counted"] and t["type"] not in non_ffts_types
    ]
    if non_covered:
        raise MsprofAttributionError(f"Non-AICPU named tasks missing from FFTS: {non_covered}")
    return tasks, added_aicpu


def partition_session(
    prof_path: Path,
    n_repeat: int,
    *,
    count_copies: bool = False,
) -> list[Sample]:
    """Partition one marker-bracketed ``torch_npu.profiler`` session into *n_repeat* samples.

    Every repeat is bracketed by two flush-kernel marker launches (the 1 GiB cache flush
    before the call and the small marker after it). Multi-stream captures, named AICPU
    tasks, and STARS DMA copy tasks raise :class:`UnsupportedTopologyError` so the caller
    can fall back to isolated per-iteration capture.

    Args:
        prof_path: Directory holding one single-session ``torch_npu.profiler`` capture.
        n_repeat: Expected number of timed iterations.
        count_copies: When false, device-to-device copy kernels are excluded from
            ``device_busy_ms`` and reported in ``uncounted_copy_ms``.

    Returns:
        List of *n_repeat* :class:`~tileops._utils.cupti.Sample` entries.

    Raises:
        UnsupportedTopologyError: Trace spans multiple streams, contains named AICPU work,
            or contains STARS DMA copy tasks.
        MsprofAttributionError: Marker counts, sequence order, timestamps, or windows fail
            validation.
    """
    if n_repeat <= 0:
        raise ValueError("n_repeat must be positive")
    prof_path = Path(prof_path)
    names = resolve_kernel_names(prof_path)
    tasks, ffts_seqs = parse_ffts_tasks(prof_path, names)
    if not tasks:
        raise MsprofAttributionError("No FFTS kernel activity captured in session")
    stars_tasks, _ = decode_stars(prof_path, names, ffts_seqs)

    if any(t.get("name") and t["type"] in _STARS_AICPU_TYPES for t in stars_tasks):
        raise UnsupportedTopologyError(
            "Named AICPU tasks require isolated per-iteration Ascend profiling"
        )
    if any(t["type"] in _STARS_DMA_TYPES and not t["ffts_counted"] for t in stars_tasks):
        raise UnsupportedTopologyError(
            "STARS DMA copy tasks require isolated per-iteration Ascend profiling"
        )

    for task in tasks:
        if len(task["stream_ids"]) != 1 or not task["name"] or task["name"].startswith("<unknown"):
            raise MsprofAttributionError(f"Unresolved or multi-stream task in session: {task}")

    streams = {s for task in tasks for s in task["stream_ids"]}
    if len(streams) != 1:
        raise UnsupportedTopologyError(
            f"Multi-stream session ({len(streams)} streams) requires isolated Ascend profiling"
        )

    markers = sorted(
        (t for t in tasks if _FLUSH_KERNEL_NAME_MARKER in t["name"]),
        key=lambda t: t["start_ticks"],
    )
    if len(markers) != n_repeat * 2:
        raise MsprofAttributionError(
            f"Expected {n_repeat * 2} flush markers for {n_repeat} repeats, found {len(markers)}"
        )
    marker_seqs = [t["task_id"] for t in markers]
    if marker_seqs != sorted(set(marker_seqs)):
        raise MsprofAttributionError("Non-monotonic or wrapped marker task IDs in session")

    hwts_mhz = tasks[0]["hwts_mhz"]
    stars_freqs = {t["hwts_mhz"] for t in stars_tasks if t["hwts_mhz"] is not None}
    if stars_freqs and stars_freqs != {hwts_mhz}:
        raise MsprofAttributionError(
            f"Inconsistent HWTS frequency between FFTS and STARS traces: "
            f"{hwts_mhz} vs {sorted(stars_freqs)}"
        )
    samples: list[Sample] = []
    assigned: set[int] = set()
    for i in range(n_repeat):
        left, right = markers[2 * i : 2 * i + 2]
        lo, hi = marker_seqs[2 * i : 2 * i + 2]
        body = [t for t in tasks if lo < t["task_id"] < hi]
        if not body:
            raise MsprofAttributionError(f"Empty measurement window for iteration {i}")
        if not all(
            left["end_ticks"] <= t["start_ticks"] <= t["end_ticks"] <= right["start_ticks"]
            for t in body
        ):
            raise MsprofAttributionError(
                f"Timestamp/sequence disagreement in session window for iteration {i}"
            )
        ids = {t["task_id"] for t in body}
        if assigned & ids:
            raise MsprofAttributionError(f"Overlapping task assignment in iteration {i}")
        assigned |= ids
        tagged = [
            {
                "start_ticks": t["start_ticks"],
                "end_ticks": t["end_ticks"],
                "is_copy": _is_copy_task_name(t["name"]),
            }
            for t in body
        ]
        samples.append(
            _build_sample(
                tagged,
                hwts_mhz,
                count_copies=count_copies,
                empty_error=f"No non-copy device kernels attributed for iteration {i}",
                non_positive_error=f"Non-positive device duration for iteration {i}",
            )
        )
    return samples


def parse_isolated_window(
    prof_path: Path,
    *,
    count_copies: bool = False,
) -> Sample:
    """Decode one isolated per-iteration ``torch_npu.profiler`` capture into a ``Sample``.

    Combines FFTS AIC/AIV tasks with any named AICPU tasks and STARS DMA copy tasks
    observed only in STARS records.

    Args:
        prof_path: Directory holding one single-iteration capture.
        count_copies: When false, device-to-device copy kernels and STARS DMA copies are
            excluded from ``device_busy_ms`` and reported in ``uncounted_copy_ms``.

    Returns:
        One :class:`~tileops._utils.cupti.Sample` for the iteration.

    Raises:
        MsprofAttributionError: Capture has no attributed device work or fails validation.
    """
    prof_path = Path(prof_path)
    names = resolve_kernel_names(prof_path)
    ffts_tasks, ffts_seqs = parse_ffts_tasks(
        prof_path,
        names,
        exclude_name_marker=_FLUSH_KERNEL_NAME_MARKER,
    )
    stars_tasks, added_aicpu = decode_stars(prof_path, names, ffts_seqs)
    kept_aicpu = [t for t in added_aicpu if _FLUSH_KERNEL_NAME_MARKER not in (t["name"] or "")]
    dma_tasks = [t for t in stars_tasks if t["type"] in _STARS_DMA_TYPES and not t["ffts_counted"]]
    tagged = (
        [
            {
                "start_ticks": t["start_ticks"],
                "end_ticks": t["end_ticks"],
                "is_copy": _is_copy_task_name(t["name"]),
                "hwts_mhz": t["hwts_mhz"],
            }
            for t in ffts_tasks
        ]
        + [
            {
                "start_ticks": t["start_ticks"],
                "end_ticks": t["end_ticks"],
                "is_copy": _is_copy_task_name(t["name"] or ""),
                "hwts_mhz": t["hwts_mhz"],
            }
            for t in kept_aicpu
        ]
        + [
            {
                "start_ticks": t["start_ticks"],
                "end_ticks": t["end_ticks"],
                "is_copy": True,
                "hwts_mhz": t["hwts_mhz"],
            }
            for t in dma_tasks
        ]
    )
    freqs = {t["hwts_mhz"] for t in tagged if t["hwts_mhz"] is not None} | {
        t["hwts_mhz"] for t in stars_tasks if t["hwts_mhz"] is not None
    }
    if len(freqs) > 1:
        raise MsprofAttributionError(f"Inconsistent HWTS frequency in isolated trace: {freqs}")
    hwts_mhz = next(iter(freqs), 1000.0)
    return _build_sample(
        tagged,
        hwts_mhz,
        count_copies=count_copies,
        empty_error="Isolated Ascend capture contained no attributed device tasks",
        non_positive_error="Isolated Ascend capture reported non-positive duration",
    )


def _make_profiler(torch_npu, work_dir: Path):
    """Build the Level1 ``torch_npu.profiler.profile`` context manager writing into *work_dir*."""
    return torch_npu.profiler.profile(
        activities=[torch_npu.profiler.ProfilerActivity.NPU],
        schedule=torch_npu.profiler.schedule(wait=0, warmup=0, active=1, repeat=1, skip_first=0),
        on_trace_ready=torch_npu.profiler.tensorboard_trace_handler(
            dir_name=str(work_dir), analyse_flag=False
        ),
        experimental_config=torch_npu.profiler._ExperimentalConfig(
            profiler_level=torch_npu.profiler.ProfilerLevel.Level1,
            aic_metrics=torch_npu.profiler.AiCMetrics.PipeUtilization,
            l2_cache=False,
            data_simplification=False,
        ),
    )


def _verify_marker_resolvable(torch_npu, device: torch.device) -> None:
    """Verify once per device that CANN's ``hash_dic``/``task_track`` resolves the flush marker."""
    index = device.index or 0
    if index in _MARKER_VERIFIED:
        return
    marker_kernel, marker_buf = _get_end_marker(device)
    marker_kernel(marker_buf)
    torch.accelerator.synchronize()
    with tempfile.TemporaryDirectory(prefix="tileops_msprof_selftest_") as tmp:
        with _make_profiler(torch_npu, Path(tmp)) as prof:
            marker_kernel(marker_buf)
            torch.accelerator.synchronize()
            prof.step()
        prof_path = Path(prof.prof_if.prof_path)
        names = resolve_kernel_names(prof_path)
        parse_ffts_tasks(
            prof_path,
            names,
            exclude_name_marker=_FLUSH_KERNEL_NAME_MARKER,
            require_marker_seen=True,
        )
    _MARKER_VERIFIED.add(index)


def _collect_session(
    torch_npu,
    run_one: Callable[[int], Any],
    n_repeat: int,
    reset: Callable[[], None] | None,
    device: torch.device,
    *,
    count_copies: bool = False,
) -> list[Sample]:
    """Capture all *n_repeat* iterations inside one marker-bracketed profiler session."""
    flush_kernel, flush_buf = get_flush_kernel(device)
    end_kernel, end_buf = _get_end_marker(device)
    end_kernel(end_buf)
    torch.accelerator.synchronize()
    with tempfile.TemporaryDirectory(prefix="tileops_msprof_session_") as tmp:
        with _make_profiler(torch_npu, Path(tmp)) as prof:
            for i in range(n_repeat):
                if reset is not None:
                    reset()
                flush_kernel(flush_buf)
                torch.accelerator.synchronize()
                out = run_one(i)
                torch.accelerator.synchronize()
                end_kernel(end_buf)
                torch.accelerator.synchronize()
                del out
            prof.step()
        return partition_session(Path(prof.prof_if.prof_path), n_repeat, count_copies=count_copies)


def _collect_isolated(
    torch_npu,
    run_one: Callable[[int], Any],
    n_repeat: int,
    reset: Callable[[], None] | None,
    device: torch.device,
    *,
    count_copies: bool = False,
) -> list[Sample]:
    """Capture each of *n_repeat* iterations in its own profiler session after a 1 GiB flush."""
    flush_kernel, flush_buf = get_flush_kernel(device)
    samples: list[Sample] = []
    with tempfile.TemporaryDirectory(prefix="tileops_msprof_isolated_") as tmp:
        root = Path(tmp)
        for i in range(n_repeat):
            if reset is not None:
                reset()
            flush_kernel(flush_buf)
            torch.accelerator.synchronize()
            iter_dir = root / f"iter-{i:04d}"
            iter_dir.mkdir()
            with _make_profiler(torch_npu, iter_dir) as prof:
                out = run_one(i)
                torch.accelerator.synchronize()
                del out
                prof.step()
            samples.append(
                parse_isolated_window(Path(prof.prof_if.prof_path), count_copies=count_copies)
            )
    return samples


def collect_msprof(
    run_one: Callable[[int], Any],
    n_repeat: int,
    reset: Callable[[], None] | None,
    device: torch.device,
    *,
    count_copies: bool = False,
) -> tuple[list[Sample], str, str]:
    """Time *n_repeat* iterations of *run_one* on an Ascend NPU using FFTS/STARS traces.

    Uses the fast marker-bracketed single session when the trace is single-stream and
    FFTS-only, and falls back to isolated per-iteration captures when the topology spans
    multiple streams, named AICPU tasks, or STARS DMA copies.

    Args:
        run_one: Callable taking the iteration index and launching the timed work.
        n_repeat: Number of iterations to measure.
        reset: Optional callable restoring mutable state before each cache flush.
        device: Target NPU device (with index populated).
        count_copies: When false, device-to-device copy kernels and STARS DMA copies are
            excluded from ``device_busy_ms`` and reported in ``uncounted_copy_ms``.

    Returns:
        ``(samples, timing_label, l2_flush_label)`` where *timing_label* is ``"msprof"`` or
        ``"msprof-isolated"``.

    Raises:
        MsprofError: ``torch_npu`` or TileLang's Ascend flush kernel is unavailable.
        MsprofAttributionError: The captured FFTS/STARS trace fails attribution checks.
    """
    torch_npu = _load_torch_npu()
    _verify_marker_resolvable(torch_npu, device)
    try:
        samples = _collect_session(
            torch_npu, run_one, n_repeat, reset, device, count_copies=count_copies
        )
        return samples, "msprof", L2_FLUSH_SESSION
    except UnsupportedTopologyError:
        samples = _collect_isolated(
            torch_npu, run_one, n_repeat, reset, device, count_copies=count_copies
        )
        return samples, "msprof-isolated", L2_FLUSH_ISOLATED

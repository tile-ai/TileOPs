"""Ascend NPU hardware profiling via CANN FFTS and STARS binary traces.

Mirrors the CUPTI collector in ``tileops._utils.cupti`` for ``npu`` devices:

- Each iteration flushes the device cache with a 1 GiB ``int32`` kernel before launching
  the timed callable.
- By default, all repeats run inside one ``torch_npu.profiler`` session bracketed by
  flush-kernel markers, and :func:`partition_session` slices the captured FFTS trace into
  one :class:`~tileops._utils.cupti.Sample` per iteration.
- When the captured topology cannot be partitioned cleanly inside a single session
  (multiple streams or named AICPU tasks), :func:`collect_msprof` falls back to isolated
  per-iteration profiler captures parsed by :func:`parse_isolated_window`, combining FFTS
  kernel records with STARS records for AICPU tasks absent from FFTS.

Every reading fails closed on truncated records, invalid timestamps, unresolved flush
markers, or uncovered named tasks so attribution defects never surface as silent timings.
"""

from __future__ import annotations

import collections
import json
import struct
import tempfile
from collections.abc import Callable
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
# 1 GiB int32 buffer saturates Ascend 950 L2 eviction; larger buffers yield no further change.
_FLUSH_BUFFER_BYTES = 1 << 30
# Small flush launch used as the closing bracket after each repeat in a single session.
_END_MARKER_NUMEL = 524_288
# CANN FFTS record function code for AIC/AIV kernel execution packets.
_FFTS_KERNEL_FUNC = 0x2A
# CANN STARS SQE types for AICPU tasks absent from FFTS records.
_STARS_AICPU_TYPES = frozenset({4, 5})
# Verified Ascend V6 hardware platform version for AcsqTaskV6 STARS decoding.
_STARS_PLATFORM_VERSION = "15"
_STARS_MAGIC = 0x6BD3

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


def _union_ms(intervals_ns: list[tuple[float, float]]) -> float:
    """Measure of the union of closed ``[start, end]`` nanosecond intervals, in milliseconds."""
    if not intervals_ns:
        return 0.0
    ordered = sorted(intervals_ns)
    total = 0.0
    start, end = ordered[0]
    for s, e in ordered[1:]:
        if s > end:
            total += end - start
            start, end = s, e
        elif e > end:
            end = e
    return (total + (end - start)) / 1e6


def _span_ms(intervals_ns: list[tuple[float, float]]) -> float:
    """Earliest start to latest end across *intervals_ns*, in milliseconds."""
    if not intervals_ns:
        return 0.0
    return (max(e for _, e in intervals_ns) - min(s for s, _ in intervals_ns)) / 1e6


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
    numel = _FLUSH_BUFFER_BYTES // 4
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
    buf = torch.empty(_END_MARKER_NUMEL, dtype=torch.int32, device=torch.device("npu", index))
    kernel = builder(_END_MARKER_NUMEL, "int32")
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
    for path in sorted(prof_path.rglob("*hash_dic.slice_*")):
        if path.name.endswith((".done", ".complete")):
            continue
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
    for path in sorted(prof_path.rglob("*task_track.slice_*")):
        if path.name.endswith((".done", ".complete")):
            continue
        raw = path.read_bytes()
        if len(raw) % 64:
            raise MsprofAttributionError(f"Truncated task track file: {path}")
        for offset in range(0, len(raw), 64):
            values = struct.unpack_from("<8q", raw, offset)
            seq = (values[3] >> 32) & 0xFFFFFFFF
            name_hash = values[5]
            if name_hash != 0:
                name = hash_to_name.get(name_hash, f"<unknown {name_hash}>")
                if seq in seq_to_name and seq_to_name[seq] != name:
                    raise MsprofAttributionError(f"Conflicting kernel names for device task {seq}")
                seq_to_name[seq] = name
    return seq_to_name


def _task_streams(prof_path: Path) -> dict[int, set[int]]:
    """Map each task sequence ID in *prof_path* to the set of stream IDs that launched it."""
    streams: dict[int, set[int]] = collections.defaultdict(set)
    for path in sorted(prof_path.rglob("*task_track.slice_*")):
        if path.name.endswith((".done", ".complete")):
            continue
        raw = path.read_bytes()
        if len(raw) % 64:
            raise MsprofAttributionError(f"Truncated task track file: {path}")
        for offset in range(0, len(raw), 64):
            values = struct.unpack_from("<8q", raw, offset)
            streams[(values[3] >> 32) & 0xFFFFFFFF].add((values[3] >> 16) & 0xFFFF)
    return streams


def parse_ffts_tasks(
    prof_path: Path,
    names: dict[int, str],
    *,
    exclude_name_marker: str | None = None,
    exclude_names: frozenset[str] = frozenset(),
    require_marker_seen: bool = False,
) -> tuple[list[dict[str, Any]], set[int]]:
    """Decode distinct FFTS kernel tasks from *prof_path*.

    AIC and AIV sub-records belonging to the same ``(task_id, context_id)`` are merged into
    one task span covering ``[min(start_ns), max(end_ns)]``.

    Args:
        prof_path: Directory holding one ``torch_npu.profiler`` capture.
        names: Sequence-ID-to-name mapping from :func:`resolve_kernel_names`.
        exclude_name_marker: Optional substring identifying flush/marker tasks to exclude.
        exclude_names: Exact kernel names (e.g. from ``reset()``) to exclude.
        require_marker_seen: When true with *exclude_name_marker*, raise if no matching
            marker task appears in the trace.

    Returns:
        ``(tasks, all_ffts_seqs)`` where *tasks* excludes filtered kernels and
        *all_ffts_seqs* contains every sequence ID observed in FFTS records.

    Raises:
        MsprofAttributionError: Records are truncated, malformed, ambiguous across streams,
            missing an expected marker, or empty.
    """
    prof_path = Path(prof_path)
    streams = _task_streams(prof_path)
    groups: dict[tuple[int, int], list[tuple[str, int, int]]] = collections.defaultdict(list)
    all_seqs: set[int] = set()

    for path in sorted(prof_path.rglob("ffts_profile*.slice_*")):
        if path.name.endswith((".done", ".complete")):
            continue
        raw = path.read_bytes()
        if len(raw) % 128:
            raise MsprofAttributionError(f"Truncated FFTS profile file: {path}")
        for offset in range(0, len(raw), 128):
            values = struct.unpack_from("<16q", raw, offset)
            if values[1] == 0:
                continue
            func = values[0] & 63
            if func != _FFTS_KERNEL_FUNC:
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
        start_ns = min(r[1] for r in records)
        end_ns = max(r[2] for r in records)
        name = names.get(task_id, "")
        is_marker = bool(exclude_name_marker) and exclude_name_marker in name
        marker_seen = marker_seen or is_marker
        if is_marker or name in exclude_names:
            continue
        tasks.append(
            {
                "task_id": task_id,
                "context_id": context_id,
                "stream_ids": sorted(task_streams),
                "name": name,
                "start_ns": start_ns,
                "end_ns": end_ns,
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
        from *ffts_seqs*, with timestamps converted to nanoseconds via ``hwts_frequency``.

    Raises:
        MsprofAttributionError: Platform version is unsupported, records are truncated or
            unmatched, a named task is uncovered, or a non-AICPU named task is absent from
            FFTS.
    """
    prof_path = Path(prof_path)
    tasks: list[dict[str, Any]] = []
    for path in sorted(prof_path.rglob("stars_soc.data.*.slice_*")):
        if path.name.endswith((".done", ".complete")):
            continue
        info_path = path.parent.parent / "info.json.0"
        if not info_path.is_file():
            raise MsprofAttributionError(f"Missing device clock metadata: {info_path}")
        info = json.loads(info_path.read_text(encoding="utf-8"))
        if str(info.get("platform_version")) != _STARS_PLATFORM_VERSION:
            raise MsprofAttributionError(
                f"Unsupported Ascend STARS platform_version: {info.get('platform_version')!r}"
            )
        hwts_mhz = float(info["DeviceInfo"][0]["hwts_frequency"])
        if hwts_mhz <= 0:
            raise MsprofAttributionError(f"Invalid HWTS frequency: {hwts_mhz}")
        raw = path.read_bytes()
        if len(raw) % 32:
            raise MsprofAttributionError(f"Truncated STARS record file: {path}")
        pending: dict[tuple[int, int], int] = {}
        for values in struct.iter_unpack("<4HQHH3L", raw):
            if values[1] != _STARS_MAGIC:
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
                # HWTS ticks convert to nanoseconds via 1000.0 / hwts_mhz (MHz = ticks / us).
                scale = 1000.0 / hwts_mhz
                tasks.append(
                    {
                        "seq": seq,
                        "type": kind,
                        "name": names.get(seq),
                        "start_ticks": start_ticks,
                        "end_ticks": end_ticks,
                        "start_ns": start_ticks * scale,
                        "end_ns": end_ticks * scale,
                        "ffts_counted": seq in ffts_seqs,
                    }
                )
        if pending:
            raise MsprofAttributionError(f"Unmatched STARS start records: {sorted(pending)}")

    covered = ffts_seqs | {t["seq"] for t in tasks if t["type"] in _STARS_AICPU_TYPES}
    missing = {seq: name for seq, name in names.items() if seq not in covered}
    if missing:
        raise MsprofAttributionError(f"Uncovered tracked kernels in trace: {missing}")

    added_aicpu = [t for t in tasks if t["name"] and not t["ffts_counted"]]
    non_aicpu = [t for t in added_aicpu if t["type"] not in _STARS_AICPU_TYPES]
    if non_aicpu:
        raise MsprofAttributionError(f"Non-AICPU named tasks missing from FFTS: {non_aicpu}")
    return tasks, added_aicpu


def partition_session(prof_path: Path, n_repeat: int) -> list[Sample]:
    """Partition one marker-bracketed ``torch_npu.profiler`` session into *n_repeat* samples.

    Every repeat is bracketed by two flush-kernel marker launches (the 1 GiB cache flush
    before the call and the small marker after it). Multi-stream captures and captures with
    named AICPU tasks raise :class:`UnsupportedTopologyError` so the caller can fall back to
    isolated per-iteration capture.

    Args:
        prof_path: Directory holding one single-session ``torch_npu.profiler`` capture.
        n_repeat: Expected number of timed iterations.

    Returns:
        List of *n_repeat* :class:`~tileops._utils.cupti.Sample` entries.

    Raises:
        UnsupportedTopologyError: Trace spans multiple streams or contains named AICPU work.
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
        key=lambda t: t["start_ns"],
    )
    if len(markers) != n_repeat * 2:
        raise MsprofAttributionError(
            f"Expected {n_repeat * 2} flush markers for {n_repeat} repeats, found {len(markers)}"
        )
    marker_seqs = [t["task_id"] for t in markers]
    if marker_seqs != sorted(set(marker_seqs)):
        raise MsprofAttributionError("Non-monotonic or wrapped marker task IDs in session")

    samples: list[Sample] = []
    assigned: set[int] = set()
    for i in range(n_repeat):
        left, right = markers[2 * i : 2 * i + 2]
        lo, hi = marker_seqs[2 * i : 2 * i + 2]
        body = [t for t in tasks if lo < t["task_id"] < hi]
        if not body:
            raise MsprofAttributionError(f"Empty measurement window for iteration {i}")
        if not all(
            left["end_ns"] <= t["start_ns"] <= t["end_ns"] <= right["start_ns"] for t in body
        ):
            raise MsprofAttributionError(
                f"Timestamp/sequence disagreement in session window for iteration {i}"
            )
        ids = {t["task_id"] for t in body}
        if assigned & ids:
            raise MsprofAttributionError(f"Overlapping task assignment in iteration {i}")
        assigned |= ids
        intervals = [(float(t["start_ns"]), float(t["end_ns"])) for t in body]
        busy_ms = _union_ms(intervals)
        if busy_ms <= 0:
            raise MsprofAttributionError(f"Non-positive device duration for iteration {i}")
        samples.append(
            Sample(
                device_busy_ms=busy_ms,
                latency_ms=_span_ms(intervals),
                n_kernels=len(body),
            )
        )
    return samples


def parse_isolated_window(
    prof_path: Path,
    *,
    exclude_names: frozenset[str] = frozenset(),
) -> Sample:
    """Decode one isolated per-iteration ``torch_npu.profiler`` capture into a ``Sample``.

    Combines FFTS AIC/AIV tasks with any named AICPU tasks observed only in STARS records.

    Args:
        prof_path: Directory holding one single-iteration capture.
        exclude_names: Exact kernel names (e.g. from ``reset()``) to exclude.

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
        exclude_names=exclude_names,
    )
    _, added_aicpu = decode_stars(prof_path, names, ffts_seqs)
    kept_aicpu = [
        t
        for t in added_aicpu
        if t["name"] not in exclude_names and _FLUSH_KERNEL_NAME_MARKER not in (t["name"] or "")
    ]
    intervals = [(float(t["start_ns"]), float(t["end_ns"])) for t in ffts_tasks] + [
        (float(t["start_ns"]), float(t["end_ns"])) for t in kept_aicpu
    ]
    if not intervals:
        raise MsprofAttributionError("Isolated Ascend capture contained no attributed device tasks")
    busy_ms = _union_ms(intervals)
    if busy_ms <= 0:
        raise MsprofAttributionError("Isolated Ascend capture reported non-positive duration")
    return Sample(
        device_busy_ms=busy_ms,
        latency_ms=_span_ms(intervals),
        n_kernels=len(ffts_tasks) + len(kept_aicpu),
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


def _probe_reset_kernel_names(
    torch_npu,
    reset: Callable[[], None],
) -> frozenset[str]:
    """Run *reset* in a probe capture to learn any device kernel names it launches."""
    with tempfile.TemporaryDirectory(prefix="tileops_msprof_reset_") as tmp:
        with _make_profiler(torch_npu, Path(tmp)) as prof:
            for _ in range(2):
                reset()
            torch.accelerator.synchronize()
            prof.step()
        return frozenset(resolve_kernel_names(Path(prof.prof_if.prof_path)).values())


def _collect_session(
    torch_npu,
    run_one: Callable[[int], Any],
    n_repeat: int,
    reset: Callable[[], None] | None,
    device: torch.device,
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
        return partition_session(Path(prof.prof_if.prof_path), n_repeat)


def _collect_isolated(
    torch_npu,
    run_one: Callable[[int], Any],
    n_repeat: int,
    reset: Callable[[], None] | None,
    device: torch.device,
) -> list[Sample]:
    """Capture each of *n_repeat* iterations in its own profiler session after a 1 GiB flush."""
    flush_kernel, flush_buf = get_flush_kernel(device)
    exclude_names = (
        _probe_reset_kernel_names(torch_npu, reset) if reset is not None else frozenset()
    )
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
                parse_isolated_window(Path(prof.prof_if.prof_path), exclude_names=exclude_names)
            )
    return samples


def collect_msprof(
    run_one: Callable[[int], Any],
    n_repeat: int,
    reset: Callable[[], None] | None,
    device: torch.device,
) -> tuple[list[Sample], str, str]:
    """Time *n_repeat* iterations of *run_one* on an Ascend NPU using FFTS/STARS traces.

    Uses the fast marker-bracketed single session when the trace is single-stream and
    FFTS-only, and falls back to isolated per-iteration captures when the topology spans
    multiple streams or named AICPU tasks.

    Args:
        run_one: Callable taking the iteration index and launching the timed work.
        n_repeat: Number of iterations to measure.
        reset: Optional callable restoring mutable state before each cache flush.
        device: Target NPU device (with index populated).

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
        samples = _collect_session(torch_npu, run_one, n_repeat, reset, device)
        return samples, "msprof", L2_FLUSH_SESSION
    except UnsupportedTopologyError:
        samples = _collect_isolated(torch_npu, run_one, n_repeat, reset, device)
        return samples, "msprof-isolated", L2_FLUSH_ISOLATED

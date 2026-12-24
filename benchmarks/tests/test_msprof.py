"""Tests for Ascend NPU CANN FFTS/STARS timing and its integration in ``benchmarks.timing``."""

from __future__ import annotations

import json
import struct
from pathlib import Path

import pytest
import torch

from benchmarks import msprof, timing
from benchmarks.msprof import (
    L2_FLUSH_ISOLATED,
    L2_FLUSH_SESSION,
    MsprofAttributionError,
    MsprofError,
    UnsupportedTopologyError,
    decode_stars,
    parse_ffts_tasks,
    parse_isolated_window,
    partition_session,
    resolve_kernel_names,
)
from tileops._utils.cupti import Sample

_MARKER_NAME = "_tilelang_profiler_cache_flush_int32"


def _write_trace(
    root: Path,
    *,
    names: dict[int, tuple[int, str]],
    ffts_records: list[tuple[int, int, str, int, int, int]],
    stars_records: list[tuple[int, int, int, int]] | None = None,
    platform_version: str = "15",
    hwts_mhz: float = 1000.0,
    device_id: int = 0,
) -> Path:
    """Write a synthetic CANN FFTS/STARS profiler directory under *root*.

    Args:
        root: Output directory for the synthetic trace.
        names: Mapping ``task_id -> (stream_id, kernel_name)``.
        ffts_records: List of ``(task_id, context_id, role, cycles, start_ns, end_ns)``.
        stars_records: Optional list of ``(seq, sqe_type, start_ticks, end_ticks)``.
        platform_version: Value written to ``device_<device_id>/info.json.<device_id>``.
        hwts_mhz: Hardware timestamp frequency in MHz written to
            ``device_<device_id>/info.json.<device_id>``.
        device_id: NPU device index for the ``device_<device_id>`` subtree.
    """
    host_dir = root / "PROF_0" / "host" / "data"
    dev_dir = root / "PROF_0" / f"device_{device_id}" / "data"
    host_dir.mkdir(parents=True, exist_ok=True)
    dev_dir.mkdir(parents=True, exist_ok=True)

    # hash_dic.slice_0 and task_track.slice_0
    hash_lines = []
    track_buf = bytearray()
    for idx, (seq, (stream_id, name)) in enumerate(sorted(names.items()), start=1):
        name_hash = 10_000 + idx
        hash_lines.append(f"{name_hash}:{name}")
        word3 = ((seq & 0xFFFFFFFF) << 32) | ((stream_id & 0xFFFF) << 16)
        track_buf += struct.pack("<8q", 0, 0, 0, word3, 0, name_hash, 0, 0)
    (host_dir / "unaging.additional.hash_dic.slice_0").write_text(
        "\n".join(hash_lines) + ("\n" if hash_lines else ""), encoding="utf-8"
    )
    (host_dir / "aging.compact.task_track.slice_0").write_bytes(bytes(track_buf))

    # ffts_profile.data.<device_id>.slice_0
    ffts_buf = bytearray()
    for task_id, context_id, role, cycles, start_ns, end_ns in ffts_records:
        word0 = ((task_id & 0xFFFFFFFF) << 32) | 0x2A
        word2 = ((1 << 32) if role == "AIV" else 0) | ((context_id & 0xFFFF) << 16)
        ffts_buf += struct.pack(
            "<16q",
            word0,
            cycles,
            word2,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            start_ns,
            end_ns,
        )
    if ffts_buf:
        (dev_dir / f"ffts_profile.data.{device_id}.slice_0").write_bytes(bytes(ffts_buf))

    # device_<device_id>/info.json.<device_id> and stars_soc.data.<device_id>.slice_0
    (dev_dir.parent / f"info.json.{device_id}").write_text(
        json.dumps(
            {
                "platform_version": platform_version,
                "DeviceInfo": [{"hwts_frequency": hwts_mhz}],
            }
        ),
        encoding="utf-8",
    )
    stars_buf = bytearray()
    for seq, sqe_type, start_ticks, end_ticks in stars_records or []:
        seq_lo = seq & 0xFFFF
        seq_hi = (seq >> 16) & 0xFFFF
        header_start = (sqe_type << 10) | 0
        header_end = (sqe_type << 10) | 1
        stars_buf += struct.pack(
            "<4HQHH3L", header_start, 0x6BD3, seq_lo, seq_hi, start_ticks, 0, 0, 0, 0, 0
        )
        stars_buf += struct.pack(
            "<4HQHH3L", header_end, 0x6BD3, seq_lo, seq_hi, end_ticks, 0, 0, 0, 0, 0
        )
    if stars_buf:
        (dev_dir / f"stars_soc.data.{device_id}.slice_0").write_bytes(bytes(stars_buf))

    return root


def test_resolve_kernel_names_maps_hashes_and_rejects_conflicts(tmp_path):
    """Task-track hashes resolve to names; conflicting names for one sequence ID fail closed."""
    trace = _write_trace(
        tmp_path / "ok",
        names={10: (1, "argmax_kernel"), 11: (1, _MARKER_NAME)},
        ffts_records=[],
    )
    assert resolve_kernel_names(trace) == {10: "argmax_kernel", 11: _MARKER_NAME}

    # Append a conflicting task_track entry for sequence ID 10.
    host_dir = trace / "PROF_0" / "host" / "data"
    hash_file = host_dir / "unaging.additional.hash_dic.slice_0"
    hash_file.write_text(hash_file.read_text() + "99999:other_kernel\n", encoding="utf-8")
    track_file = host_dir / "aging.compact.task_track.slice_0"
    word3 = (10 << 32) | (1 << 16)
    track_file.write_bytes(
        track_file.read_bytes() + struct.pack("<8q", 0, 0, 0, word3, 0, 99999, 0, 0)
    )
    with pytest.raises(MsprofAttributionError, match="Conflicting kernel names"):
        resolve_kernel_names(trace)


def test_parse_ffts_merges_aic_and_aiv_roles_and_filters_markers(tmp_path):
    """AIC and AIV records of one (task_id, context_id) collapse to a single merged span."""
    trace = _write_trace(
        tmp_path,
        names={1: (0, _MARKER_NAME), 2: (0, "gemm_kernel")},
        ffts_records=[
            (1, 0, "AIV", 100, 1_000, 2_000),
            (2, 0, "AIC", 500, 3_000, 6_000),
            (2, 0, "AIV", 200, 3_500, 7_000),
        ],
    )
    names = resolve_kernel_names(trace)
    tasks, all_seqs = parse_ffts_tasks(
        trace,
        names,
        exclude_name_marker="_tilelang_profiler_cache_flush",
        require_marker_seen=True,
    )
    assert all_seqs == {1, 2}
    assert len(tasks) == 1
    assert tasks[0]["name"] == "gemm_kernel"
    assert (tasks[0]["start_ticks"], tasks[0]["end_ticks"]) == (3_000, 7_000)


def test_partition_session_attributes_bracketed_repeats_with_union_and_span(tmp_path):
    """Marker-bracketed single session yields exact device_busy_ms, latency_ms, and n_kernels."""
    trace = _write_trace(
        tmp_path,
        names={
            1: (0, _MARKER_NAME),
            2: (0, "op_part_a"),
            3: (0, "op_part_b"),
            4: (0, _MARKER_NAME),
            5: (0, _MARKER_NAME),
            6: (0, "op_part_a"),
            7: (0, _MARKER_NAME),
        },
        ffts_records=[
            (1, 0, "AIV", 10, 1_000, 2_000),
            (2, 0, "AIV", 10, 4_000, 6_000),
            (3, 0, "AIV", 10, 9_000, 10_000),
            (4, 0, "AIV", 10, 12_000, 13_000),
            (5, 0, "AIV", 10, 20_000, 21_000),
            (6, 0, "AIV", 10, 25_000, 29_000),
            (7, 0, "AIV", 10, 31_000, 32_000),
        ],
    )

    first, second = partition_session(trace, n_repeat=2)
    assert first == Sample(
        device_busy_ms=pytest.approx(0.003),
        latency_ms=pytest.approx(0.006),
        n_kernels=2,
    )
    assert second == Sample(
        device_busy_ms=pytest.approx(0.004),
        latency_ms=pytest.approx(0.004),
        n_kernels=1,
    )


def test_partition_session_fails_closed_on_invalid_windows(tmp_path):
    """Missing markers, non-monotonic IDs, empty windows, and out-of-bracket ticks fail closed."""
    missing_marker = _write_trace(
        tmp_path / "missing_marker",
        names={1: (0, _MARKER_NAME), 2: (0, "op_a"), 3: (0, _MARKER_NAME), 4: (0, _MARKER_NAME)},
        ffts_records=[
            (1, 0, "AIV", 10, 1_000, 2_000),
            (2, 0, "AIV", 10, 3_000, 5_000),
            (3, 0, "AIV", 10, 6_000, 7_000),
            (4, 0, "AIV", 10, 8_000, 9_000),
        ],
    )
    with pytest.raises(MsprofAttributionError, match="Expected 4 flush markers"):
        partition_session(missing_marker, n_repeat=2)

    non_monotonic = _write_trace(
        tmp_path / "non_monotonic",
        names={10: (0, _MARKER_NAME), 5: (0, _MARKER_NAME), 7: (0, "op_a")},
        ffts_records=[
            (10, 0, "AIV", 10, 1_000, 2_000),
            (7, 0, "AIV", 10, 3_000, 4_000),
            (5, 0, "AIV", 10, 5_000, 6_000),
        ],
    )
    with pytest.raises(MsprofAttributionError, match="Non-monotonic"):
        partition_session(non_monotonic, n_repeat=1)

    empty_window = _write_trace(
        tmp_path / "empty_window",
        names={1: (0, _MARKER_NAME), 2: (0, _MARKER_NAME)},
        ffts_records=[
            (1, 0, "AIV", 10, 1_000, 2_000),
            (2, 0, "AIV", 10, 3_000, 4_000),
        ],
    )
    with pytest.raises(MsprofAttributionError, match="Empty measurement window"):
        partition_session(empty_window, n_repeat=1)

    past_right = _write_trace(
        tmp_path / "past_right",
        names={1: (0, _MARKER_NAME), 2: (0, "op_a"), 3: (0, _MARKER_NAME)},
        ffts_records=[
            (1, 0, "AIV", 10, 1_000, 2_000),
            (2, 0, "AIV", 10, 3_000, 7_500),
            (3, 0, "AIV", 10, 6_000, 7_000),
        ],
    )
    with pytest.raises(MsprofAttributionError, match="Timestamp/sequence disagreement"):
        partition_session(past_right, n_repeat=1)

    before_left = _write_trace(
        tmp_path / "before_left",
        names={1: (0, _MARKER_NAME), 2: (0, "op_a"), 3: (0, _MARKER_NAME)},
        ffts_records=[
            (1, 0, "AIV", 10, 1_000, 3_000),
            (2, 0, "AIV", 10, 2_500, 4_000),
            (3, 0, "AIV", 10, 6_000, 7_000),
        ],
    )
    with pytest.raises(MsprofAttributionError, match="Timestamp/sequence disagreement"):
        partition_session(before_left, n_repeat=1)


def test_partition_session_raises_unsupported_topology_for_multistream_and_aicpu(tmp_path):
    """Multi-stream or named AICPU traces trigger fallback to isolated per-repeat capture."""
    multi_stream = _write_trace(
        tmp_path / "multi",
        names={1: (0, _MARKER_NAME), 2: (1, "op_kernel"), 3: (0, _MARKER_NAME)},
        ffts_records=[
            (1, 0, "AIV", 10, 1_000, 2_000),
            (2, 0, "AIV", 10, 3_000, 5_000),
            (3, 0, "AIV", 10, 6_000, 7_000),
        ],
    )
    with pytest.raises(UnsupportedTopologyError, match="Multi-stream"):
        partition_session(multi_stream, n_repeat=1)

    with_aicpu = _write_trace(
        tmp_path / "aicpu",
        names={1: (0, _MARKER_NAME), 2: (0, "aicpu_sort"), 3: (0, _MARKER_NAME)},
        ffts_records=[
            (1, 0, "AIV", 10, 1_000, 2_000),
            (3, 0, "AIV", 10, 6_000, 7_000),
        ],
        stars_records=[(2, 4, 3_000, 5_000)],
    )
    with pytest.raises(UnsupportedTopologyError, match="AICPU"):
        partition_session(with_aicpu, n_repeat=1)

    with_sdma = _write_trace(
        tmp_path / "sdma",
        names={1: (0, _MARKER_NAME), 3: (0, "mul_kernel"), 4: (0, _MARKER_NAME)},
        ffts_records=[
            (1, 0, "AIV", 10, 1_000, 2_000),
            (3, 0, "AIV", 10, 4_000, 5_000),
            (4, 0, "AIV", 10, 6_000, 7_000),
        ],
        stars_records=[(2, 11, 2_500, 3_500)],
    )
    with pytest.raises(UnsupportedTopologyError, match="DMA"):
        partition_session(with_sdma, n_repeat=1)


def test_partition_session_respects_count_copies_for_ffts_copy_kernels(tmp_path):
    """FFTS copy kernels are left out by default with uncounted_copy_ms, and counted when asked."""
    mixed = _write_trace(
        tmp_path / "mixed",
        names={
            1: (0, _MARKER_NAME),
            2: (0, "TensorMove_abc_high_performance_2"),
            3: (0, "Mul_def_high_performance_8"),
            4: (0, _MARKER_NAME),
        },
        ffts_records=[
            (1, 0, "AIV", 10, 1_000, 2_000),
            (2, 0, "AIV", 10, 3_000, 6_000),
            (3, 0, "AIV", 10, 8_000, 10_000),
            (4, 0, "AIV", 10, 12_000, 13_000),
        ],
    )
    left_out = partition_session(mixed, n_repeat=1, count_copies=False)
    assert left_out == [
        Sample(
            device_busy_ms=pytest.approx(0.002),
            latency_ms=pytest.approx(0.002),
            n_kernels=1,
            uncounted_copy_ms=pytest.approx(0.003),
        )
    ]
    counted = partition_session(mixed, n_repeat=1, count_copies=True)
    assert counted == [
        Sample(
            device_busy_ms=pytest.approx(0.005),
            latency_ms=pytest.approx(0.007),
            n_kernels=2,
            uncounted_copy_ms=0.0,
        )
    ]

    copy_only = _write_trace(
        tmp_path / "copy_only",
        names={
            1: (0, _MARKER_NAME),
            2: (0, "TensorMove_abc_high_performance_2"),
            3: (0, _MARKER_NAME),
        },
        ffts_records=[
            (1, 0, "AIV", 10, 1_000, 2_000),
            (2, 0, "AIV", 10, 3_000, 6_000),
            (3, 0, "AIV", 10, 7_000, 8_000),
        ],
    )
    with pytest.raises(MsprofAttributionError, match="No non-copy device kernels"):
        partition_session(copy_only, n_repeat=1, count_copies=False)
    only_counted = partition_session(copy_only, n_repeat=1, count_copies=True)
    assert only_counted == [
        Sample(
            device_busy_ms=pytest.approx(0.003),
            latency_ms=pytest.approx(0.003),
            n_kernels=1,
            uncounted_copy_ms=0.0,
        )
    ]


def test_parse_isolated_window_combines_ffts_and_named_aicpu_and_handles_pure_aicpu(tmp_path):
    """Isolated window parsing merges FFTS + STARS AICPU tasks and supports pure-AICPU ops."""
    mixed = _write_trace(
        tmp_path / "mixed",
        names={1: (0, "ffts_op"), 2: (0, "aicpu_op")},
        ffts_records=[(1, 0, "AIC", 100, 1_000, 4_000)],
        stars_records=[(2, 5, 6_000, 8_000)],
        hwts_mhz=1000.0,
    )
    sample = parse_isolated_window(mixed)
    assert sample.device_busy_ms == pytest.approx(0.005)
    assert sample.latency_ms == pytest.approx(0.007)
    assert sample.n_kernels == 2

    pure_aicpu = _write_trace(
        tmp_path / "pure_aicpu",
        names={7: (0, "searchsorted_aicpu")},
        ffts_records=[],
        stars_records=[(7, 4, 10_000, 14_000)],
        hwts_mhz=1000.0,
    )
    pure_sample = parse_isolated_window(pure_aicpu)
    assert pure_sample.device_busy_ms == pytest.approx(0.004)
    assert pure_sample.latency_ms == pytest.approx(0.004)
    assert pure_sample.n_kernels == 1


def test_parse_isolated_window_respects_count_copies_for_ffts_and_stars_dma(tmp_path):
    """Isolated windows filter contiguous FFTS copies and STARS DMA, while strided copies count."""
    mixed = _write_trace(
        tmp_path / "mixed_copies",
        names={
            1: (0, "TensorMove_xyz_high_performance_1"),
            2: (0, "ViewCopy_xyz_high_performance_2"),
            4: (0, "Mul_xyz_high_performance_3"),
        },
        ffts_records=[
            (1, 0, "AIV", 10, 1_000, 3_000),
            (2, 0, "AIV", 10, 6_000, 8_000),
            (4, 0, "AIV", 10, 9_000, 12_000),
        ],
        stars_records=[(3, 11, 4_000, 5_000)],
        hwts_mhz=1000.0,
    )
    # TensorMove (2 us) + STARS SDMA (1 us) are copies; ViewCopy (2 us) + Mul (3 us) count as compute.
    left_out = parse_isolated_window(mixed, count_copies=False)
    assert left_out == Sample(
        device_busy_ms=pytest.approx(0.005),
        latency_ms=pytest.approx(0.006),
        n_kernels=2,
        uncounted_copy_ms=pytest.approx(0.003),
    )
    counted = parse_isolated_window(mixed, count_copies=True)
    assert counted == Sample(
        device_busy_ms=pytest.approx(0.008),
        latency_ms=pytest.approx(0.011),
        n_kernels=4,
        uncounted_copy_ms=0.0,
    )

    sdma_only = _write_trace(
        tmp_path / "sdma_only",
        names={},
        ffts_records=[],
        stars_records=[(1, 11, 1_000, 2_500)],
        hwts_mhz=1000.0,
    )
    with pytest.raises(MsprofAttributionError, match="no attributed device tasks"):
        parse_isolated_window(sdma_only, count_copies=False)
    sdma_counted = parse_isolated_window(sdma_only, count_copies=True)
    assert sdma_counted == Sample(
        device_busy_ms=pytest.approx(0.0015),
        latency_ms=pytest.approx(0.0015),
        n_kernels=1,
        uncounted_copy_ms=0.0,
    )

    # High-uptime HWTS ticks with non-integer hwts_mhz must keep FFTS and STARS on one clock.
    base = 6_565_848_772_850_000
    hwts_mhz = 1000.005005
    mixed_high = _write_trace(
        tmp_path / "mixed_high_uptime",
        names={7: (0, "Mul_high_performance_8")},
        ffts_records=[(7, 0, "AIV", 10, base + 60_000, base + 61_318)],
        stars_records=[(6, 11, base + 5_000, base + 5_662)],
        hwts_mhz=hwts_mhz,
    )
    high_counted = parse_isolated_window(mixed_high, count_copies=True)
    assert high_counted == Sample(
        device_busy_ms=pytest.approx((662 + 1318) / (hwts_mhz * 1000.0)),
        latency_ms=pytest.approx((61_318 - 5_000) / (hwts_mhz * 1000.0)),
        n_kernels=2,
        uncounted_copy_ms=0.0,
    )


class _FakeProfIf:
    def __init__(self, prof_path: Path):
        self.prof_path = str(prof_path)


class _RecordingProfiler:
    """In-memory profiler harness that writes synthetic FFTS traces for kernels launched inside it."""

    def __init__(self):
        self.active = False
        self.events: list[str] = []
        self._captured: list[tuple[str, int, int]] = []
        self._tick = 1_000

    def emit(self, name: str, duration_ticks: int) -> None:
        if not self.active:
            return
        start = self._tick
        end = start + duration_ticks
        self._tick = end + 1_000
        self._captured.append((name, start, end))

    def make(self, _npu, work_dir: Path):
        harness = self

        class _Session:
            def __init__(self):
                self.prof_if = _FakeProfIf(work_dir)

            def __enter__(self):
                harness.active = True
                harness._captured.clear()
                harness.events.append("prof_enter")
                return self

            def step(self) -> None:
                names = {
                    idx: (0, name) for idx, (name, _, _) in enumerate(harness._captured, start=1)
                }
                ffts = [
                    (idx, 0, "AIV", 10, start_ticks, end_ticks)
                    for idx, (_, start_ticks, end_ticks) in enumerate(harness._captured, start=1)
                ]
                _write_trace(work_dir, names=names, ffts_records=ffts)

            def __exit__(self, *_exc):
                harness.active = False
                harness.events.append("prof_exit")

        return _Session()


def test_collect_session_brackets_repeats_and_excludes_reset_kernels(monkeypatch):
    """Single-session capture runs reset before each flush marker so reset kernels stay excluded."""
    harness = _RecordingProfiler()

    def flush_launch(_buf) -> None:
        harness.events.append("flush")
        harness.emit(_MARKER_NAME, 1_000)

    def end_launch(_buf) -> None:
        harness.events.append("end_marker")
        harness.emit(_MARKER_NAME, 500)

    monkeypatch.setattr(msprof, "get_flush_kernel", lambda _dev: (flush_launch, None))
    monkeypatch.setattr(msprof, "_get_end_marker", lambda _dev: (end_launch, None))
    monkeypatch.setattr(msprof, "_make_profiler", harness.make)
    monkeypatch.setattr(torch.accelerator, "synchronize", lambda: None)

    def reset_kernel() -> None:
        harness.events.append("reset")
        harness.emit("ResetFill_high_performance_1", 500)

    def timed_call(i: int) -> None:
        harness.events.append(f"run:{i}")
        harness.emit("TensorMove_stage_high_performance_2", 2_000)
        harness.emit("Mul_op_high_performance_8", 3_000 + i * 1_000)

    fake_npu = type("_Dev", (), {"type": "npu", "index": 0})()
    left_out = msprof._collect_session(
        object(), timed_call, 2, reset_kernel, fake_npu, count_copies=False
    )
    assert left_out == [
        Sample(
            device_busy_ms=pytest.approx(0.003),
            latency_ms=pytest.approx(0.003),
            n_kernels=1,
            uncounted_copy_ms=pytest.approx(0.002),
        ),
        Sample(
            device_busy_ms=pytest.approx(0.004),
            latency_ms=pytest.approx(0.004),
            n_kernels=1,
            uncounted_copy_ms=pytest.approx(0.002),
        ),
    ]
    assert harness.events == [
        "end_marker",
        "prof_enter",
        "reset",
        "flush",
        "run:0",
        "end_marker",
        "reset",
        "flush",
        "run:1",
        "end_marker",
        "prof_exit",
    ]

    counted = msprof._collect_session(
        object(), timed_call, 2, reset_kernel, fake_npu, count_copies=True
    )
    assert counted == [
        Sample(
            device_busy_ms=pytest.approx(0.005),
            latency_ms=pytest.approx(0.006),
            n_kernels=2,
            uncounted_copy_ms=0.0,
        ),
        Sample(
            device_busy_ms=pytest.approx(0.006),
            latency_ms=pytest.approx(0.007),
            n_kernels=2,
            uncounted_copy_ms=0.0,
        ),
    ]


def test_collect_isolated_preserves_timed_kernel_matching_reset_kernel_name(monkeypatch):
    """Isolated capture runs reset outside the profiler, so matching timed kernels stay counted."""
    harness = _RecordingProfiler()
    monkeypatch.setattr(msprof, "get_flush_kernel", lambda _dev: (lambda _buf: None, None))
    monkeypatch.setattr(msprof, "_make_profiler", harness.make)
    monkeypatch.setattr(torch.accelerator, "synchronize", lambda: None)

    def reset_with_copy() -> None:
        harness.events.append("reset")
        harness.emit("TensorMove_shared_high_performance_2", 100)

    def timed_with_same_copy(_i: int) -> None:
        harness.events.append("run")
        harness.emit("TensorMove_shared_high_performance_2", 3_000)

    fake_npu = type("_Dev", (), {"type": "npu", "index": 0})()
    samples = msprof._collect_isolated(
        object(), timed_with_same_copy, 2, reset_with_copy, fake_npu, count_copies=True
    )
    assert samples == [
        Sample(device_busy_ms=pytest.approx(0.003), latency_ms=pytest.approx(0.003), n_kernels=1),
        Sample(device_busy_ms=pytest.approx(0.003), latency_ms=pytest.approx(0.003), n_kernels=1),
    ]
    assert harness.events == [
        "reset",
        "prof_enter",
        "run",
        "prof_exit",
        "reset",
        "prof_enter",
        "run",
        "prof_exit",
    ]

    # Also verify a non-copy kernel sharing a name with reset() stays counted with count_copies=False.
    def reset_with_compute() -> None:
        harness.emit("Fill_shared_high_performance_1", 100)

    def timed_with_same_compute(_i: int) -> None:
        harness.emit("Fill_shared_high_performance_1", 5_000)

    compute_samples = msprof._collect_isolated(
        object(), timed_with_same_compute, 1, reset_with_compute, fake_npu, count_copies=False
    )
    assert compute_samples == [
        Sample(device_busy_ms=pytest.approx(0.005), latency_ms=pytest.approx(0.005), n_kernels=1)
    ]


def test_decode_stars_rejects_uncovered_named_task_and_wrong_platform(tmp_path):
    """Named tasks absent from both FFTS and STARS AICPU fail closed."""
    uncovered = _write_trace(
        tmp_path / "uncovered",
        names={1: (0, "missing_kernel")},
        ffts_records=[],
        stars_records=[],
    )
    with pytest.raises(MsprofAttributionError, match="Uncovered tracked kernels"):
        decode_stars(uncovered, resolve_kernel_names(uncovered), set())

    bad_plat = _write_trace(
        tmp_path / "bad_plat",
        names={1: (0, "aicpu_op")},
        ffts_records=[],
        stars_records=[(1, 4, 1_000, 2_000)],
        platform_version="99",
    )
    with pytest.raises(MsprofAttributionError, match="platform_version"):
        decode_stars(bad_plat, resolve_kernel_names(bad_plat), set())


class _FakeEvent:
    def __init__(self, enable_timing: bool = False):
        self.enable_timing = enable_timing

    def record(self) -> None:
        pass

    def elapsed_time(self, _end) -> float:
        return 1.5


class _FakeFlushBuf:
    def __init__(self, order: list[str]):
        self._order = order

    def max(self) -> None:
        self._order.append("fallback_max")


def test_instrument_for_selects_cupti_msprof_and_events():
    """CUDA uses cupti, Ascend NPU uses msprof, and other devices use events."""
    assert timing._instrument_for(torch.device("cuda", 0)) == "cupti"
    assert timing._instrument_for(torch.device("meta")) == "events"
    fake_npu = type("_Dev", (), {"type": "npu", "index": 0})()
    assert timing._instrument_for(fake_npu) == "msprof"


def test_bench_npu_uses_msprof_and_records_meta(monkeypatch):
    """NPU timing calibrates with the Ascend flush kernel, forwards count_copies, and records meta."""
    order: list[str] = []
    seen_count_copies: list[bool] = []
    expected = [Sample(device_busy_ms=0.12, latency_ms=0.15, n_kernels=2)] * 3

    def fake_collect(run_one, n_repeat, reset, dev, *, count_copies=False):
        order.append(f"collect:{n_repeat}")
        seen_count_copies.append(count_copies)
        return expected[:n_repeat], "msprof", L2_FLUSH_SESSION

    monkeypatch.setattr(msprof, "flush_cache", lambda _dev: order.append("npu_flush"))
    monkeypatch.setattr(msprof, "collect_msprof", fake_collect)
    monkeypatch.setattr(torch, "Event", _FakeEvent)
    monkeypatch.setattr(torch.accelerator, "synchronize", lambda: order.append("sync"))
    monkeypatch.setattr(torch.accelerator, "empty_cache", lambda: None)

    fake_npu = type("_Dev", (), {"type": "npu", "index": 0})()
    for flag in (False, True):
        samples = timing._bench_kernel(
            fake_npu,
            lambda: order.append("run"),
            args=(),
            dry_run_ms=timing.DRY_RUN_MS,
            repeat_ms=timing.REPEAT_MS,
            max_iters=3,
            min_iters=3,
            count_copies=flag,
            allow_events_fallback=False,
            reset=lambda: order.append("reset"),
            start_block=None,
        )
        assert samples == expected

    meta = timing._capture_bench_meta()
    assert meta == {"timing": "msprof", "l2_flush": L2_FLUSH_SESSION}
    assert seen_count_copies == [False, True]
    assert "collect:3" in order
    assert "npu_flush" in order


def test_bench_npu_fails_closed_without_events_fallback(monkeypatch):
    """Attribution failure on NPU raises RuntimeError when events fallback is disabled."""
    monkeypatch.setattr(msprof, "flush_cache", lambda _dev: None)
    monkeypatch.setattr(
        msprof,
        "collect_msprof",
        lambda *_a, **_kw: (_ for _ in ()).throw(MsprofAttributionError("missing marker")),
    )
    monkeypatch.setattr(torch, "Event", _FakeEvent)
    monkeypatch.setattr(torch.accelerator, "synchronize", lambda: None)
    monkeypatch.setattr(torch.accelerator, "empty_cache", lambda: None)

    fake_npu = type("_Dev", (), {"type": "npu", "index": 0})()
    with pytest.raises(RuntimeError, match="NPU-events fallback is disabled"):
        timing._bench_kernel(
            fake_npu,
            lambda: None,
            args=(),
            dry_run_ms=timing.DRY_RUN_MS,
            repeat_ms=timing.REPEAT_MS,
            max_iters=2,
            min_iters=2,
            count_copies=False,
            allow_events_fallback=False,
            reset=None,
            start_block=None,
        )


def test_bench_npu_falls_back_to_npu_events_when_allowed(monkeypatch):
    """With allow_events_fallback=True, MsprofError falls back cleanly to npu-events."""
    order: list[str] = []
    monkeypatch.setattr(
        msprof,
        "flush_cache",
        lambda _dev: (_ for _ in ()).throw(MsprofError("torch_npu missing")),
    )
    monkeypatch.setattr(timing, "l2_flush_buffer", lambda _dev: _FakeFlushBuf(order))
    monkeypatch.setattr(torch, "Event", _FakeEvent)
    monkeypatch.setattr(torch.accelerator, "synchronize", lambda: order.append("sync"))
    monkeypatch.setattr(torch.accelerator, "empty_cache", lambda: None)

    fake_npu = type("_Dev", (), {"type": "npu", "index": 0})()
    samples = timing._bench_kernel(
        fake_npu,
        lambda: order.append("run"),
        args=(),
        dry_run_ms=timing.DRY_RUN_MS,
        repeat_ms=timing.REPEAT_MS,
        max_iters=2,
        min_iters=2,
        count_copies=False,
        allow_events_fallback=True,
        reset=None,
        start_block=None,
    )

    assert len(samples) == 2
    assert all(
        s.device_busy_ms == 1.5 and s.latency_ms == 1.5 and s.n_kernels is None for s in samples
    )
    meta = timing._capture_bench_meta()
    assert meta["timing"] == "npu-events"
    assert meta["l2_flush"] == timing._L2_FLUSH_OTHER
    assert "torch_npu missing" in meta["fallback_reason"]


def test_collect_msprof_switches_to_isolated_on_unsupported_topology(monkeypatch):
    """collect_msprof falls back from session to isolated capture and forwards count_copies."""
    isolated_samples = [Sample(device_busy_ms=0.05, latency_ms=0.06, n_kernels=1)]
    seen: list[tuple[str, bool]] = []

    def fake_session(*_a, count_copies=False):
        seen.append(("session", count_copies))
        raise UnsupportedTopologyError("multi-stream")

    def fake_isolated(*_a, count_copies=False):
        seen.append(("isolated", count_copies))
        return isolated_samples

    monkeypatch.setattr(msprof, "_load_torch_npu", lambda: object())
    monkeypatch.setattr(msprof, "_verify_marker_resolvable", lambda *_a: None)
    monkeypatch.setattr(msprof, "_collect_session", fake_session)
    monkeypatch.setattr(msprof, "_collect_isolated", fake_isolated)

    fake_npu = type("_Dev", (), {"type": "npu", "index": 0})()
    samples, timing_label, flush_label = msprof.collect_msprof(
        lambda _i: None, 1, None, fake_npu, count_copies=True
    )
    assert samples == isolated_samples
    assert timing_label == "msprof-isolated"
    assert flush_label == L2_FLUSH_ISOLATED
    assert seen == [("session", True), ("isolated", True)]


def test_nonzero_device_id_reads_matching_info_json_in_session_and_isolated(tmp_path):
    """Non-zero NPU devices read ``device_<id>/info.json.<id>`` in both session and isolated modes."""
    session_trace = _write_trace(
        tmp_path / "npu_dev3_session",
        names={1: (0, _MARKER_NAME), 2: (0, "gemm_op"), 3: (0, _MARKER_NAME)},
        ffts_records=[
            (1, 0, "AIV", 10, 1_000, 2_000),
            (2, 0, "AIC", 100, 4_000, 9_000),
            (3, 0, "AIV", 10, 11_000, 12_000),
        ],
        hwts_mhz=500.0,
        device_id=3,
    )
    # CANN writes a sibling .done marker beside info.json.<id>.
    (session_trace / "PROF_0" / "device_3" / "info.json.3.done").write_text("", encoding="utf-8")
    (sample,) = partition_session(session_trace, n_repeat=1)
    assert sample == Sample(
        device_busy_ms=pytest.approx(0.010),
        latency_ms=pytest.approx(0.010),
        n_kernels=1,
    )

    isolated_trace = _write_trace(
        tmp_path / "npu_dev3_isolated",
        names={1: (0, "ffts_op"), 2: (0, "aicpu_op")},
        ffts_records=[(1, 0, "AIC", 100, 1_000, 3_000)],
        stars_records=[(2, 4, 4_000, 6_000)],
        hwts_mhz=500.0,
        device_id=3,
    )
    iso = parse_isolated_window(isolated_trace)
    assert iso == Sample(
        device_busy_ms=pytest.approx(0.008),
        latency_ms=pytest.approx(0.010),
        n_kernels=2,
    )

    # Missing matching info.json.<id> fails closed even if another device's info.json.0 exists.
    (isolated_trace / "PROF_0" / "device_3" / "info.json.3").unlink()
    (isolated_trace / "PROF_0" / "device_3" / "info.json.0").write_text(
        json.dumps({"platform_version": "15", "DeviceInfo": [{"hwts_frequency": 500.0}]}),
        encoding="utf-8",
    )
    with pytest.raises(
        MsprofAttributionError, match=r"Missing device clock metadata.*info\.json\.3"
    ):
        parse_isolated_window(isolated_trace)

    # Custom non-device_<id> directory resolves a single numeric info.json.<id>, ignores .done,
    # and fails closed on missing, non-numeric, or ambiguous metadata.
    custom_dir = tmp_path / "custom_dev"
    custom_dir.mkdir()
    with pytest.raises(MsprofAttributionError, match="Missing device clock metadata"):
        msprof._device_info_path(custom_dir)
    (custom_dir / "info.json.").write_text("{}", encoding="utf-8")
    (custom_dir / "info.json.bak").write_text("{}", encoding="utf-8")
    with pytest.raises(MsprofAttributionError, match="Missing device clock metadata"):
        msprof._device_info_path(custom_dir)
    (custom_dir / "info.json.4").write_text("{}", encoding="utf-8")
    (custom_dir / "info.json.4.done").write_text("", encoding="utf-8")
    assert msprof._device_info_path(custom_dir) == custom_dir / "info.json.4"
    (custom_dir / "info.json.5").write_text("{}", encoding="utf-8")
    with pytest.raises(MsprofAttributionError, match="Ambiguous device clock metadata"):
        msprof._device_info_path(custom_dir)

    # Empty or non-numeric device_* directory names fail closed.
    for bad_name in ("device_", "device_abc"):
        bad_dir = tmp_path / bad_name
        bad_dir.mkdir()
        (bad_dir / "info.json.").write_text("{}", encoding="utf-8")
        with pytest.raises(MsprofAttributionError, match="Invalid Ascend device directory name"):
            msprof._device_info_path(bad_dir)


def test_decode_stars_pairs_records_across_numerically_ordered_slices(tmp_path):
    """STARS start/end pairs split across slice boundaries decode in numeric slice order."""
    trace = _write_trace(
        tmp_path / "multi_slice",
        names={1: (0, "aicpu_a"), 2: (0, "aicpu_b")},
        ffts_records=[],
        stars_records=[],
        device_id=2,
    )
    dev_data = trace / "PROF_0" / "device_2" / "data"

    def _pack_stars(seq: int, sqe_type: int, func: int, ticks: int) -> bytes:
        return struct.pack(
            "<4HQHH3L",
            (sqe_type << 10) | func,
            0x6BD3,
            seq & 0xFFFF,
            (seq >> 16) & 0xFFFF,
            ticks,
            0,
            0,
            0,
            0,
            0,
        )

    # Start task 1 in slice_2 and end it in slice_10; lexicographic sorting would put
    # slice_10 before slice_2 and fail with an unmatched end record.
    (dev_data / "stars_soc.data.2.slice_2").write_bytes(_pack_stars(1, 4, 0, 1_000))
    (dev_data / "stars_soc.data.2.slice_9").write_bytes(_pack_stars(2, 5, 0, 2_000))
    (dev_data / "stars_soc.data.2.slice_10").write_bytes(
        _pack_stars(1, 4, 1, 5_000) + _pack_stars(2, 5, 1, 7_000)
    )
    (dev_data / "stars_soc.data.2.slice_10.done").write_bytes(b"ignore")

    sample = parse_isolated_window(trace)
    assert sample == Sample(
        device_busy_ms=pytest.approx(0.006),
        latency_ms=pytest.approx(0.006),
        n_kernels=2,
    )

    # Unexpected sidecar slice suffix fails closed instead of silently double-counting tasks.
    sidecar = dev_data / "stars_soc.data.2.slice_0.bak"
    sidecar.write_bytes(_pack_stars(1, 4, 0, 1_000) + _pack_stars(1, 4, 1, 5_000))
    with pytest.raises(MsprofAttributionError, match="Unexpected CANN slice filename"):
        decode_stars(trace, resolve_kernel_names(trace), set())
    sidecar.unlink()

    # A start record left open after the final slice still fails closed.
    (dev_data / "stars_soc.data.2.slice_11").write_bytes(_pack_stars(3, 4, 0, 9_000))
    with pytest.raises(MsprofAttributionError, match="Unmatched STARS start records"):
        decode_stars(trace, resolve_kernel_names(trace), set())

    # Separate session directories do not pair STARS start/end records across PROF_* trees.
    split_sessions = _write_trace(
        tmp_path / "split_sessions",
        names={1: (0, "aicpu_a")},
        ffts_records=[],
        stars_records=[],
        device_id=2,
    )
    (split_sessions / "PROF_0" / "device_2" / "data" / "stars_soc.data.2.slice_0").write_bytes(
        _pack_stars(1, 4, 0, 1_000)
    )
    prof1_dev = split_sessions / "PROF_1" / "device_2"
    (prof1_dev / "data").mkdir(parents=True)
    (prof1_dev / "info.json.2").write_text(
        json.dumps({"platform_version": "15", "DeviceInfo": [{"hwts_frequency": 1000.0}]}),
        encoding="utf-8",
    )
    (prof1_dev / "data" / "stars_soc.data.2.slice_1").write_bytes(_pack_stars(1, 4, 1, 2_000))
    with pytest.raises(MsprofAttributionError, match="Unmatched STARS start records"):
        decode_stars(split_sessions, resolve_kernel_names(split_sessions), set())


def test_inconsistent_hwts_frequency_across_stars_and_ffts_fails_closed(tmp_path):
    """Mismatched HWTS clocks between STARS streams or between FFTS and STARS fail closed."""
    trace = _write_trace(
        tmp_path / "mismatch",
        names={1: (0, _MARKER_NAME), 2: (0, "gemm_op"), 3: (0, _MARKER_NAME)},
        ffts_records=[
            (1, 0, "AIV", 10, 1_000, 2_000),
            (2, 0, "AIC", 100, 3_000, 5_000),
            (3, 0, "AIV", 10, 6_000, 7_000),
        ],
        hwts_mhz=500.0,
        device_id=0,
    )
    # Add a device_1 STARS stream carrying an ffts_counted task under a different clock.
    dev1 = trace / "PROF_0" / "device_1"
    (dev1 / "data").mkdir(parents=True)
    (dev1 / "info.json.1").write_text(
        json.dumps({"platform_version": "15", "DeviceInfo": [{"hwts_frequency": 1000.0}]}),
        encoding="utf-8",
    )
    stars_pair = struct.pack("<4HQHH3L", 0, 0x6BD3, 2, 0, 3_000, 0, 0, 0, 0, 0) + struct.pack(
        "<4HQHH3L", 1, 0x6BD3, 2, 0, 5_000, 0, 0, 0, 0, 0
    )
    (dev1 / "data" / "stars_soc.data.1.slice_0").write_bytes(stars_pair)

    with pytest.raises(MsprofAttributionError, match="Inconsistent HWTS frequency"):
        partition_session(trace, n_repeat=1)
    with pytest.raises(MsprofAttributionError, match="Inconsistent HWTS frequency"):
        parse_isolated_window(trace)

    # Adding a second STARS stream on device_0 (500 MHz) also fails inside decode_stars itself.
    (trace / "PROF_0" / "device_0" / "data" / "stars_soc.data.0.slice_0").write_bytes(stars_pair)
    with pytest.raises(MsprofAttributionError, match="Inconsistent HWTS frequency across STARS"):
        decode_stars(trace, resolve_kernel_names(trace), {1, 2, 3})


@pytest.mark.parametrize(
    "payload",
    [
        "{not valid json",
        json.dumps([]),
        json.dumps({"platform_version": "15", "DeviceInfo": []}),
        json.dumps({"platform_version": "15", "DeviceInfo": [{}]}),
        json.dumps({"platform_version": "15", "DeviceInfo": [{"hwts_frequency": None}]}),
        json.dumps({"platform_version": "15", "DeviceInfo": [{"hwts_frequency": "abc"}]}),
        json.dumps({"platform_version": "15", "DeviceInfo": [{"hwts_frequency": True}]}),
        json.dumps({"platform_version": "15", "DeviceInfo": [{"hwts_frequency": 0}]}),
        json.dumps({"platform_version": "15", "DeviceInfo": [{"hwts_frequency": -50.0}]}),
        json.dumps({"platform_version": "15", "DeviceInfo": [{"hwts_frequency": float("nan")}]}),
        json.dumps({"platform_version": "15", "DeviceInfo": [{"hwts_frequency": float("inf")}]}),
        '{"platform_version": "15", "DeviceInfo": [{"hwts_frequency": ' + "9" * 400 + "}]}",
        '{"platform_version": "15", "DeviceInfo": [{"hwts_frequency": ' + "9" * 5000 + "}]}",
    ],
    ids=[
        "corrupt-json",
        "non-object",
        "empty-device-info",
        "missing-hwts-frequency",
        "null-frequency",
        "non-numeric-frequency",
        "bool-frequency",
        "zero-frequency",
        "negative-frequency",
        "nan-frequency",
        "inf-frequency",
        "overflow-int-frequency",
        "huge-int-frequency",
    ],
)
def test_malformed_info_json_raises_msprof_attribution_error(tmp_path, payload):
    """Malformed clock metadata fails closed as MsprofAttributionError instead of raw JSON errors."""
    trace = _write_trace(
        tmp_path,
        names={1: (0, "op")},
        ffts_records=[(1, 0, "AIV", 10, 1_000, 2_000)],
    )
    (trace / "PROF_0" / "device_0" / "info.json.0").write_text(payload, encoding="utf-8")
    with pytest.raises(MsprofAttributionError):
        parse_ffts_tasks(trace, resolve_kernel_names(trace))


def test_string_encoded_hwts_frequency_is_parsed(tmp_path):
    """CANN's string-encoded hwts_frequency (e.g. ``"50.000000"``) parses as a float."""
    trace = _write_trace(
        tmp_path,
        names={1: (0, "op")},
        ffts_records=[(1, 0, "AIV", 10, 1_000, 2_000)],
    )
    (trace / "PROF_0" / "device_0" / "info.json.0").write_text(
        json.dumps({"platform_version": "15", "DeviceInfo": [{"hwts_frequency": "50.000000"}]}),
        encoding="utf-8",
    )
    tasks, _ = parse_ffts_tasks(trace, resolve_kernel_names(trace))
    assert len(tasks) == 1
    assert tasks[0]["hwts_mhz"] == pytest.approx(50.0)

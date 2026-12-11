"""The layer comparison excludes state preparation from device-event timing."""

from types import SimpleNamespace

import pytest

from scripts.flash_next_decode_benchmark import _reading

pytestmark = [pytest.mark.smoke, pytest.mark.structural]


def test_decode_timing_prepares_before_start_and_waits_for_end():
    calls = []
    graph = SimpleNamespace(replay=lambda: calls.append("replay"))
    start = SimpleNamespace(record=lambda: calls.append("start"), elapsed_time=lambda end: 3.2)
    end = SimpleNamespace(
        record=lambda: calls.append("end"), synchronize=lambda: calls.append("synchronize")
    )
    measured = _reading(graph, lambda: calls.append("prepare"), start, end, 32)
    assert calls == ["prepare", "start", "replay", "end", "synchronize"]
    assert measured == pytest.approx(100)

"""The README badge: each row's standing against its fastest baseline."""

import math
import xml.etree.ElementTree as ET

from scripts.nightly.history import BASELINE_RATIO_ALERT, _rated_configs
from scripts.nightly.parse import testcase_properties

# Share of rated rows ahead of or level with their fastest baseline, at and above
# which the README badge reads green, and the brighter green when no row is behind.
BADGE_GREEN_SHARE = 0.95

# only if it was also behind the night before: rows that small move about twice
# as much from night to night as larger ones.
BADGE_NOISE_MS = 0.010


def fastest_comparator(props: dict) -> tuple[str, float] | None:
    """``(tag, ms)`` of the fastest comparator among a row's properties, or ``None``.

    Every ``<tag>_device_busy_ms`` property except ``tileops`` and ``baseline`` is a
    comparator, including tags marked ``no_ratio``, unless the benchmark declares the tag
    noncomparable.
    """
    timed = []
    for name, value in props.items():
        tag = name.removesuffix("_device_busy_ms")
        if tag == name or tag in ("tileops", "baseline"):
            continue
        if str(props.get(f"{tag}_unverified", "")).startswith("noncomparable:"):
            continue
        timed.append((tag, float(value)))
    return min(timed, key=lambda item: item[1]) if timed else None


def case_reading(case: ET.Element) -> tuple[dict, tuple[float, float] | None]:
    """A benchmark testcase's properties and its ``(tileops_ms, fastest_ms)`` reading.

    The reading is ``None`` for a failed row, or one without a nonzero TileOPs time or a
    comparator; such a row is judged nowhere.
    """
    props = testcase_properties(case)
    failed = any(child.tag in ("failure", "error") for child in case)
    fastest = fastest_comparator(props)
    tileops = float(props.get("tileops_device_busy_ms") or 0)
    if failed or fastest is None or tileops == 0:
        return props, None
    return props, (tileops, fastest[1])


def badge_rows(bench_xml: str) -> dict:
    """``{(classname, name): reading}`` for the badge, by ``case_reading``."""
    rows = {}
    for case in ET.parse(bench_xml).getroot().iter("testcase"):
        props, reading = case_reading(case)
        if props.get("op"):
            rows[(case.get("classname"), case.get("name"))] = reading
    return rows


def row_behind(reading: tuple[float, float], earlier: tuple[float, float] | None) -> bool:
    """Whether a ``(tileops_ms, fastest_ms)`` row is behind its fastest comparator.

    A row is behind when its ratio is below ``BASELINE_RATIO_ALERT``. A row whose
    fastest comparator takes under ``BADGE_NOISE_MS`` is behind only if *earlier*, the
    same row in the previous night, was also below that ratio.
    """

    def ratio(pair):
        return pair[1] / pair[0]

    if ratio(reading) >= BASELINE_RATIO_ALERT:
        return False
    if reading[1] >= BADGE_NOISE_MS:
        return True
    return earlier is not None and ratio(earlier) < BASELINE_RATIO_ALERT


def badge_standing(rows: dict, previous: dict | None) -> tuple[int, int]:
    """``(rows ahead of or level with their fastest comparator, rows behind)`` for the badge.

    Each row is judged by ``row_behind`` against the same row in *previous*.
    """
    ahead = behind = 0
    for key, reading in rows.items():
        if reading is None:
            continue
        if row_behind(reading, (previous or {}).get(key)):
            behind += 1
        else:
            ahead += 1
    return ahead, behind


def baseline_badge(ahead_or_level: int, behind: int) -> dict:
    """The shields.io endpoint payload for the README's vs-baseline badge.

    The share is rounded down to one decimal, so a night with one row behind never
    reads 100%.
    """
    total = ahead_or_level + behind
    share = ahead_or_level / total
    percent = math.floor(share * 1000) / 10
    color = "brightgreen" if behind == 0 else "green" if share >= BADGE_GREEN_SHARE else "yellow"
    return {
        "schemaVersion": 1,
        "label": "vs fastest baseline",
        "message": f"{percent:g}% ahead",
        "color": color,
    }


def detect_baseline_alerts(bench_ops: dict) -> list[dict]:
    """Find configs where tileops is slower than its strongest baseline: one alert each."""
    return [
        {
            "op": op,
            "config": cfg["name"],
            "tileops_ms": cfg.get("tileops_device_busy_ms"),
            "baseline_ms": baseline_ms,
            "ratio": ratio,
            "baseline_tag": tag,
        }
        for op, cfg, ratio, tag, baseline_ms in _rated_configs(bench_ops)
        if ratio < BASELINE_RATIO_ALERT
    ]

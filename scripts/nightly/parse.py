"""Reading the nightly's JUnit XML and coverage XML, and aggregating their rows per op."""

import json
import re
import xml.etree.ElementTree as ET
from collections import defaultdict

from benchmarks.outcomes import UNAVAILABLE_PROPERTY

# Measurement properties carried from the benchmark XML through to the report.
# Parsing and aggregation must read the same set.
_PERF_KEYS = (
    "tileops_device_busy_ms",
    "tileops_latency_ms",
    "tileops_tflops",
    "tileops_flops",
    "tileops_bytes",
    "tileops_roof_key",
    "tileops_roofline_data_terms",
    "tileops_uncounted_copy_ms",
    "tileops_timing",
    "tileops_l2_flush",
    "tileops_device_busy_p10_ms",
    "tileops_device_busy_p90_ms",
    "baseline_tag",
    "baseline_device_busy_ms",
    "baseline_latency_ms",
    "baseline_tflops",
    "baseline_ratio",
)
# Row properties stating what established the row, and whether anything did, for every tag.
_EVIDENCE_SUFFIXES = ("_no_ratio", "_unverified")

# A dtype name as a case id spells it: the id ends in its dtype cases and dtype parameters.
_DTYPE_TOKEN = re.compile(r"bfloat16|bool|u?int\d+|float\d+(?:_[a-z0-9]+)?|complex\d+")


def testcase_properties(testcase: ET.Element) -> dict[str, str]:
    """The user properties of a JUnit testcase element."""
    return {p.attrib["name"]: p.attrib.get("value", "") for p in testcase.iter("property")}


def testcase_fields(tc: ET.Element, props: dict[str, str]) -> dict:
    """The fields every parsed testcase carries: its id, outcome, op and failure message."""
    failure = tc.find("failure")
    error = tc.find("error")
    if failure is not None or error is not None:
        # A teardown error after a skip writes both elements; the error wins.
        outcome = "failed"
    elif tc.find("skipped") is not None and UNAVAILABLE_PROPERTY in props:
        # A row no implementation serves yet (benchmarks/conftest.py): neither a skip to
        # warn of nor a failure.
        outcome = "unavailable"
    elif tc.find("skipped") is not None:
        outcome = "skipped"
    else:
        outcome = "passed"
    reported = failure if failure is not None else error
    message = None
    if reported is not None:
        # An empty message attribute falls back to the first line of the element's text.
        message = (reported.attrib.get("message") or "").strip()
        if not message:
            text_lines = (reported.text or "").strip().splitlines()
            message = text_lines[0].strip() if text_lines else ""
    return {
        "nodeid": f"{tc.attrib.get('classname', '')}::{tc.attrib.get('name', '')}",
        "name": tc.attrib.get("name", ""),
        "outcome": outcome,
        "op": props.get("op"),
        "op_module": props.get("op_module"),
        "failure_message": message,
    }


def parse_test_xml(path: str) -> list[dict]:
    """Parse correctness test results, returning per-testcase dicts."""
    results = []
    for tc in ET.parse(path).iter("testcase"):
        props = testcase_properties(tc)
        entry = testcase_fields(tc, props)
        # Present only where a comparison completed, which is what
        # distinguishes establishing a value from merely running.
        entry["compared"] = int(props.get("checked_outputs", "0")) > 0
        results.append(entry)
    return results


def _data_terms(text: str) -> dict:
    """A row's ``roofline_data_terms`` JSON property; an empty mapping where it is not one,
    so one unreadable row does not fail the whole history build."""
    try:
        terms = json.loads(text)
    except ValueError:
        return {}
    return terms if isinstance(terms, dict) else {}


def parse_bench_xml(path: str) -> list[dict]:
    """Parse benchmark results, returning per-testcase dicts."""
    results = []
    for tc in ET.parse(path).iter("testcase"):
        props = testcase_properties(tc)
        entry = testcase_fields(tc, props)
        entry |= {k: v for k, v in props.items() if k.endswith(_EVIDENCE_SUFFIXES)}
        entry |= {key: _try_float(props[key]) for key in _PERF_KEYS if key in props}
        terms = props.get("tileops_roofline_data_terms")
        if terms is not None:
            entry["tileops_roofline_data_terms"] = _data_terms(terms)

        # Every other ``<tag>_<metric>`` the benchmark conftest writes is one baseline's.
        baselines = {}
        for pkey, pval in props.items():
            if pkey.endswith("_no_ratio"):
                continue
            for metric in ("device_busy_ms", "latency_ms", "tflops", "ratio"):
                tag = pkey.removesuffix(f"_{metric}")
                if tag != pkey and tag not in ("tileops", "baseline"):
                    value = _try_float(pval)
                    if metric != "ratio" or isinstance(value, float):
                        baselines.setdefault(tag, {})[metric] = value
                    break
        if baselines:
            entry["baselines"] = baselines

        results.append(entry)
    return results


def _try_float(v: str) -> float | str:
    try:
        return float(v)
    except ValueError:
        return v


def parse_coverage_xml(path: str) -> list[dict] | None:
    """Read a coverage.py XML report into one record per file of ``tileops`` and the
    kernel packages.

    Each record carries the path, relative to ``src/tileops/`` in the core, plus covered and
    total counts for statements and branches. Interpretation is left to
    ``_coverage_section`` — the raw per-file numbers mean different things
    in the kernels and outside them.
    """
    try:
        root = ET.parse(path).getroot()
    except (OSError, ET.ParseError):
        return None

    files: list[dict] = []
    for cls in root.iter("class"):
        filename = cls.get("filename") or ""
        found = re.search(r"(?:^|/)(?:src/tileops/(?P<core>.*)|(?P<package>targets/.*))", filename)
        if not found:
            continue

        stmts = covered = branches = branches_hit = 0
        for line in cls.iter("line"):
            stmts += 1
            covered += int(line.get("hits") or 0) > 0
            condition = line.get("condition-coverage") or ""
            if line.get("branch") == "true" and "(" in condition:
                hit, total = condition.split("(", 1)[1].rstrip(")").split("/")
                branches += int(total)
                branches_hit += int(hit)
        if stmts:
            files.append(
                {
                    "path": found["core"] or found["package"],
                    "stmts": stmts,
                    "covered": covered,
                    "branches": branches,
                    "branches_hit": branches_hit,
                }
            )

    return files or None


def _tally(results: list[dict], key_of) -> dict[str, dict]:
    """Group testcases by ``key_of``, counting each group's outcomes and naming its failing
    tests. A testcase ``key_of`` maps to nothing is left out."""
    groups: dict[str, dict] = defaultdict(
        lambda: {"passed": 0, "failed": 0, "skipped": 0, "failing_tests": []}
    )
    for r in results:
        key = key_of(r)
        if key:
            d = groups[key]
            d[r["outcome"]] += 1
            if r["outcome"] == "failed":
                d["failing_tests"].append(r["name"])
    return dict(groups)


def aggregate_test_results(results: list[dict]) -> dict:
    """Group test results by Op."""
    ops = _tally(results, lambda r: r.get("op"))
    for d in ops.values():
        d.update(module=None, compared=0)
    for r in results:
        d = ops.get(r.get("op"))
        if d is not None:
            d["module"] = d["module"] or r.get("op_module")
            d["compared"] += r["outcome"] == "passed" and bool(r.get("compared"))
    return ops


def _model_of(result: dict) -> str:
    """The model a testcase tests: ``<model>`` of the ``tests.models.test_<model>`` module in
    its classname, or in its name where a collection error leaves the classname empty."""
    source = result["nodeid"].split("::")[0] or result["name"]
    parts = source.split(".")
    module = parts[parts.index("models") + 1] if "models" in parts[:-1] else source
    return module.removeprefix("test_")


def aggregate_model_results(results: list[dict]) -> dict[str, dict]:
    """Group model test results by model, the ``tests/models/test_<model>.py`` file each
    testcase comes from."""
    return _tally(results, _model_of)


def aggregate_bench_results(results: list[dict]) -> dict:
    """Group bench results by Op, keeping per-config perf data."""
    ops = defaultdict(lambda: {"configs": []})
    for r in results:
        op = r.get("op")
        if not op or r["outcome"] != "passed":
            continue
        d = ops[op]
        config_entry = {"name": r["name"]}
        config_entry |= {
            key: value
            for key, value in r.items()
            if key in _PERF_KEYS or key == "baselines" or key.endswith(_EVIDENCE_SUFFIXES)
        }
        d["configs"].append(config_entry)
    return dict(ops)


def case_id(name: str) -> str:
    """The parametrized part of a testcase name, which is the workload's own id and keys the
    row's history: renaming a test function keeps it. It is unique per op, which
    ``scripts/check_bench_coverage.py`` holds."""
    if name.endswith("]") and "[" in name:
        return name[name.index("[") + 1 : -1]
    return name


def _dtypes_of(name: str) -> tuple[str, ...]:
    """The dtype names in a row's case id, in order."""
    return tuple(t for t in case_id(name).split("-") if _DTYPE_TOKEN.fullmatch(t))


def count_bench_outcome(results: list[dict], outcome: str) -> int:
    """Cases with *outcome*, skipped or unavailable, which are neither configs nor failures:
    without a count they vanish."""
    return sum(1 for r in results if r["outcome"] == outcome)


def collect_bench_failures(results: list[dict]) -> list[dict]:
    """Collect failed benchmark results for reporting."""
    return [
        {
            "name": r["name"],
            "failure_message": r.get("failure_message"),
        }
        for r in results
        if r["outcome"] == "failed"
    ]


def _coverage_signals(files: list[dict]) -> dict:
    """Reduce per-file coverage to the three numbers worth acting on.

    A kernel's line counts as covered once the kernel is traced into IR, so
    its percentage says the kernel was built, not that its generated code ran.
    Only the never-built case carries information there, and it is returned as
    a file list rather than a rate. Elsewhere the ordinary reading holds.
    """
    # A snapshot older than the kernel packages has the kernels under ``_kernels/``.
    kernel_trees = ("targets/", "_kernels/")
    kernels = [f for f in files if f["path"].startswith(kernel_trees)]
    pure = [f for f in files if not f["path"].startswith(kernel_trees)]
    # A kernel file below this share of executed lines was never constructed by any test.
    kernel_built_pct = 25
    # Below this, one statement swings the percentage too far to read.
    min_stmts = 20

    never_built = sorted(
        (
            f
            for f in kernels
            if f["stmts"] >= min_stmts and 100 * f["covered"] / f["stmts"] < kernel_built_pct
        ),
        key=lambda f: f["covered"] / f["stmts"],
    )
    untested = sorted(
        (f for f in pure if f["stmts"] - f["covered"] > 0), key=lambda f: f["covered"] - f["stmts"]
    )

    ops = [f for f in files if f["path"].startswith("_ops/")]
    roofline = [f for f in pure if f["path"].startswith("_perf/")]
    return {
        "never_built": never_built,
        "untested": untested,
        "untested_lines": sum(f["stmts"] - f["covered"] for f in pure),
        "roofline_untested": sum(f["stmts"] - f["covered"] for f in roofline),
        "roofline_worst": min(
            (f for f in roofline if f["stmts"] >= min_stmts),
            key=lambda f: f["covered"] / f["stmts"],
            default=None,
        ),
        "op_untested": sum(f["stmts"] - f["covered"] for f in ops),
        "op_branches_hit": sum(f["branches_hit"] for f in ops),
        "op_branches": sum(f["branches"] for f in ops),
    }

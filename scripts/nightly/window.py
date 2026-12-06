"""The history entry a run appends, and the run facts the report states beside it."""

import subprocess

from scripts.nightly.parse import _coverage_signals, case_id


def build_history_entry(bench_ops: dict, run: dict, coverage: list[dict] | None = None) -> dict:
    """Build the history entry for one nightly run.

    ``run`` states where the readings came from: ``date``, ``commit``, ``gpu``
    and, where the snapshot recorded one, ``run_id``. Coverage sits in a key of
    its own beside ``ops``, which regression detection does not read.
    """
    tileops_keys = (
        "latency_ms",
        "device_busy_ms",
        "tflops",
        "flops",
        "bytes",
        "roof_key",
        "roofline_data_terms",
        "device_busy_p10_ms",
        "device_busy_p90_ms",
        "l2_flush",
    )
    baseline_keys = ("latency_ms", "device_busy_ms", "tflops")
    ops_data = {}
    for op, data in (bench_ops or {}).items():
        cfg_data = {}
        for cfg in data["configs"]:
            entry = {}
            tileops = {
                k: cfg[f"tileops_{k}"] for k in tileops_keys if cfg.get(f"tileops_{k}") is not None
            }
            if "latency_ms" in tileops or "device_busy_ms" in tileops:
                sol = cfg.get("sol")
                if sol is not None:
                    tileops["sol"] = {
                        "efficiency": round(sol["efficiency"], 4),
                        "bound": sol["bound"],
                        "latency_bound": sol["latency_bound"],
                    }
                entry["tileops"] = tileops
            # The unprefixed ``baseline_*`` properties are the first baseline's, under its tag.
            baselines = dict(cfg.get("baselines", {}))
            tag = cfg.get("baseline_tag", "baseline")
            if isinstance(tag, str):
                baselines[tag] = {k: cfg.get(f"baseline_{k}") for k in baseline_keys}
            for btag, bl in baselines.items():
                reading = {k: bl[k] for k in baseline_keys if bl.get(k) is not None}
                if reading:
                    entry[btag] = reading
            if entry:
                cfg_data[case_id(cfg["name"])] = entry
        if cfg_data:
            ops_data[op] = cfg_data
    entry = {
        "date": run["date"],
        "commit": run["commit"],
        "gpu": run["gpu"],
        "ops": ops_data,
    }
    if run.get("run_id"):
        entry["run_id"] = run["run_id"]
    if coverage:
        entry["coverage"] = _coverage_snapshot(coverage)
    return entry


def _coverage_snapshot(files: list[dict]) -> dict:
    """The three tracked coverage quantities, as plain numbers for history."""
    s = _coverage_signals(files)
    return {
        "never_built": len(s["never_built"]),
        "roofline_untested": s["roofline_untested"],
        "op_untested": s["op_untested"],
        "op_branches_hit": s["op_branches_hit"],
        "op_branches": s["op_branches"],
    }


def _window_caption(runs: list[dict], read: bool) -> str:
    """The span the verdicts were drawn from, as the report captions it.

    An unread window leaves every verdict unmade; an empty one says no prior
    run falls in the period.
    """
    if not read:
        return "not read"
    if not runs:
        return "empty"
    return f"{len(runs)} runs, {runs[0]['date']} to {runs[-1]['date']}"


def _previous_coverage(runs: list[dict]) -> dict | None:
    """The most recent recorded coverage snapshot, or None before any exists."""
    for run in reversed(runs):
        snapshot = run.get("coverage")
        if snapshot:
            return {**snapshot, "date": run.get("date", "")}
    return None


def _delta(current: int | float, previous: int | float | None, unit: str = "") -> str:
    """A signed change against the previous run, empty when it held.

    ``unit`` is ``"pp"`` for percentage points, otherwise a plain count. The
    footnote under the table names the run compared against, so an empty
    result reads as steady rather than as missing history.
    """
    if previous is None:
        return ""
    change = current - previous
    if abs(change) < (0.05 if unit == "pp" else 1):
        return ""
    sign = "+" if change > 0 else "−"
    magnitude = f"{abs(change):.1f}" if unit == "pp" else f"{abs(change):.0f}"
    return f" **{sign}{magnitude}{unit}**"


def _ops_verified(
    test_ops: dict | None, bench_ops: dict | None, implemented: set[str] | None
) -> tuple[int, int] | None:
    """``(ops with a verified result, implemented ops)``, or None without *implemented*.

    An op is verified when a unit test compared one of its outputs or a benchmark row
    published a ratio against a baseline.
    """
    if implemented is None:
        return None
    # A constructor-rejection test passes without comparing any of the op's values.
    passed = {op for op, d in (test_ops or {}).items() if d.get("compared", 0) > 0}
    # A noncomparable baseline still records its timing; only a ratio is evidence.
    compared = {
        op
        for op, data in (bench_ops or {}).items()
        if any(
            cfg.get("baseline_ratio") is not None
            or any(bl.get("ratio") is not None for bl in cfg.get("baselines", {}).values())
            for cfg in data.get("configs", ())
        )
    }
    return len((passed | compared) & implemented), len(implemented)


def _kernel_count() -> int | None:
    """Concrete ``Kernel`` classes in the ``__all__`` of the subpackages of
    ``tileops._kernels`` and the modules directly under it, or None when they will not
    import."""
    try:
        import importlib
        import inspect
        import pkgutil

        import tileops._kernels as kernels_pkg
        from tileops._kernels.kernel_base import Kernel

        def exported(module) -> set:
            names = getattr(module, "__all__", ())
            return {
                attribute
                for attribute in (getattr(module, name, None) for name in names)
                if inspect.isclass(attribute)
                and issubclass(attribute, Kernel)
                and not inspect.isabstract(attribute)
            }

        # A module inside a subpackage is private; its own ``__all__`` is not an export.
        found = set()
        for module in pkgutil.walk_packages(kernels_pkg.__path__, prefix="tileops._kernels."):
            if not module.ispkg and module.name.count(".") > 2:
                continue
            try:
                found |= exported(importlib.import_module(module.name))
            except Exception:
                continue
    except Exception:
        return None
    return len(found)


def _load_manifest() -> dict | None:
    """The installed op manifest, or None when it will not load.

    Returns None rather than raising: a night whose benchmark data is intact still
    has a report to render, and the rows the manifest feeds are dropped instead.
    """
    try:
        from tileops.manifest import load_manifest

        return load_manifest()
    except Exception:
        return None


def _library_scale(manifest: dict | None) -> dict[str, int] | None:
    """Implemented ``operators``, ``specs``, ``workloads`` of implemented ops and, where they
    import, ``kernels``, counted as the manifest stats job counts them; None without
    *manifest*."""
    if manifest is None:
        return None
    try:
        from manifest_stats import collect_stats

        stats = collect_stats(manifest)
    except Exception:
        return None
    scale = {
        "operators": stats["by_status"].get("implemented", 0),
        "specs": stats["by_status"].get("spec-only", 0),
        "workloads": stats["workloads_implemented_total"],
    }
    kernels = _kernel_count()
    if kernels is not None:
        scale["kernels"] = kernels
    return scale


def git_commit() -> str:
    """The checkout's short commit hash, or ``unknown``."""
    try:
        result = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            timeout=5,
        )
    except (FileNotFoundError, subprocess.TimeoutExpired):
        return "unknown"
    return (result.returncode == 0 and result.stdout.strip()) or "unknown"


def _get_gpu_name() -> str:
    try:
        import torch

        if torch.cuda.is_available():
            return torch.cuda.get_device_name(0)
    except ImportError:
        pass
    return "N/A"

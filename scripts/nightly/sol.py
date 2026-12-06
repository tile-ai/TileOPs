"""Speed-of-light (SOL) efficiency of each benchmark row against the GPU profile."""

# Algorithmic speed-of-light (SOL) efficiency is sol_time / measured_time against the
# calibrated (effective) ceilings; see docs/design/roofline.md §1.2 and §4.3.
SOL_ANOMALY = 1.05  # above the effective ceiling: formula or profile is wrong
# Below both floors the roofline has no traction: launch overhead and wave
# quantization dominate, so the row is labeled instead of judged. Regression
# detection still covers it.
LATENCY_BOUND_SOL_MS = 0.003
LATENCY_BOUND_MEASURED_MS = 0.020


def load_gpu_profile(gpu_name: str) -> dict | None:
    """Profile matching the measured device, or None when none claims it."""
    try:
        from tileops._perf.profile import find_profile
    except ImportError:
        return None
    try:
        return find_profile(gpu_name)
    except Exception:
        return None


def _compute_sol(cfg: dict, profile: dict) -> dict | None:
    """Algorithmic SOL efficiency for one benchmark row, or None.

    Returns None when the row lacks any input the model needs: (flops,
    bytes) from ``op.eval_roofline()``, a declared compute roof, a CUPTI
    reading, and a calibrated profile section for both ceilings. A missing
    input leaves the SOL column blank rather than guessing.
    """
    from tileops._perf.profile import resolve_roof

    flops = cfg.get("tileops_flops")
    nbytes = cfg.get("tileops_bytes")
    busy = cfg.get("tileops_device_busy_ms")
    roof_key = cfg.get("tileops_roof_key")
    if not all(isinstance(v, (int, float)) for v in (flops, nbytes, busy)):
        return None
    if nbytes <= 0 or busy <= 0 or not isinstance(roof_key, str):
        return None
    if cfg.get("tileops_timing") != "cupti":
        return None
    hbm = profile.get("hbm")
    roof = resolve_roof(profile, roof_key)
    if not isinstance(hbm, dict) or "effective" not in hbm or roof is None:
        return None
    # Copies the reading excluded are device work the op's algorithm issued;
    # the roofline denominator has to carry them or efficiency inflates.
    denom_ms = busy + (cfg.get("tileops_uncounted_copy_ms") or 0.0)
    mem_ms = nbytes / hbm["effective"] * 1e3
    comp_ms = flops / roof["effective"] * 1e3
    sol_ms = max(mem_ms, comp_ms)
    return {
        "efficiency": sol_ms / denom_ms,
        "bound": "memory" if mem_ms >= comp_ms else "compute",
        "latency_bound": (sol_ms < LATENCY_BOUND_SOL_MS and denom_ms < LATENCY_BOUND_MEASURED_MS),
        "roof": roof_key,
        # Physically impossible rates: the formula (or roof) is wrong, not fast.
        "impossible": [
            signal
            for signal, rate, ceiling in (
                ("bytes/s over HBM theoretical", nbytes / denom_ms * 1e3, hbm["theoretical"]),
                ("FLOP/s over roof theoretical", flops / denom_ms * 1e3, roof["theoretical"]),
            )
            if rate > ceiling
        ],
    }


def annotate_sol(bench_ops: dict, profile: dict | None) -> list[dict]:
    """Attach a ``sol`` reading to every config row; return the anomalies.

    FAIL anomalies are physically impossible rates (a broken formula or
    roof); WARN anomalies exceed the calibrated ceiling by more than
    ``SOL_ANOMALY`` allows. Both exclude the row from green verdicts.
    """
    anomalies = []
    if profile is None:
        return anomalies
    for op, data in bench_ops.items():
        for cfg in data["configs"]:
            sol = _compute_sol(cfg, profile)
            if sol is None:
                continue
            cfg["sol"] = sol
            for signal in sol["impossible"]:
                anomalies.append(
                    {"level": "FAIL", "op": op, "config": cfg["name"], "signal": signal}
                )
            if not sol["impossible"] and sol["efficiency"] > SOL_ANOMALY:
                anomalies.append(
                    {
                        "level": "WARN",
                        "op": op,
                        "config": cfg["name"],
                        "signal": f"{sol['efficiency']:.0%} of the calibrated ceiling",
                    }
                )
    return anomalies

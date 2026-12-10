import functools
from pathlib import Path
from typing import NamedTuple

import torch


def calibration_key(device_name: str) -> "str | None":
    """The key of the calibrated board *device_name* belongs to, or ``None``.

    The one place a device name is matched; fitted tuning data is keyed by the result.
    Case-insensitive.
    """
    # The key selection tables use -> the name fragment CUDA reports. All SKUs of a board
    # share its key. GPU profiles match the full name instead
    # (:func:`tileops._perf.find_profile`): a speed-of-light reading is not shared.
    boards = {"h200": "H200"}
    upper = device_name.upper()
    return next((key for key, board in boards.items() if board in upper), None)


class CudaFacts(NamedTuple):
    """What kernel selection and builds read about one CUDA device."""

    # ``major * 10 + minor``.
    arch: int
    # :func:`calibration_key` of the device's name.
    calibration: "str | None"
    sm_count: int
    # Shared memory one block may take after opting in, in bytes.
    smem_budget: int
    threads_per_sm: int
    regs_per_sm: int
    # Shared memory of one SM, in bytes.
    smem_per_sm: int
    l2_bytes: int
    # The device's GPU profile (:func:`tileops._perf.find_profile`): the calibrated
    # tensor-core rate of each dtype it covers, in flop/s; the calibrated HBM rate, in
    # bytes/s; and the busy time one more dependent kernel launch adds, in seconds. Empty
    # and zero for a device without a profile.
    tensor_core_rates: "tuple[tuple[str, float], ...]"
    hbm_rate: float
    launch_latency: float
    # The profile's DRAM round trip at low load and the time between CTA starts on one SM,
    # in seconds; zero for a device without them.
    hbm_latency: float
    cta_interval: float
    # Clusters of ``MAX_CLUSTER_BLOCKS[arch]`` blocks the device runs at once with one block
    # per SM; zero on an architecture without clusters. A cluster stays in one GPC, so a
    # cluster past this count shares SMs with another.
    spread_clusters: int


def _spread_clusters(index: int, blocks: int, smem_budget: int) -> int:
    """``spread_clusters`` of device *index* for clusters of *blocks* blocks, each block
    taking *smem_budget* bytes; 0 when the query fails, so only the cluster kernel refuses."""
    try:
        from cuda.bindings import driver, nvrtc
    except ImportError:
        return 0

    from tileops._csrc import csrc_path

    def checked(result):
        status, *values = result
        if status not in (driver.CUresult.CUDA_SUCCESS, nvrtc.nvrtcResult.NVRTC_SUCCESS):
            raise RuntimeError(f"cluster occupancy query on device {index} failed: {status}")
        return values[0] if len(values) == 1 else values

    try:
        major, minor = torch.cuda.get_device_capability(index)
        source = Path(csrc_path("cluster_spread.h")).read_bytes()
        program = checked(nvrtc.nvrtcCreateProgram(source, b"spread.cu", 0, [], []))
        try:
            checked(
                nvrtc.nvrtcCompileProgram(
                    program, 1, [f"--gpu-architecture=sm_{major}{minor}".encode()]
                )
            )
            cubin = bytes(checked(nvrtc.nvrtcGetCUBINSize(program)))
            checked(nvrtc.nvrtcGetCUBIN(program, cubin))
        finally:
            nvrtc.nvrtcDestroyProgram(program)
        device = checked(driver.cuDeviceGet(index))
        context = checked(driver.cuDevicePrimaryCtxRetain(device))
        checked(driver.cuCtxPushCurrent(context))
        try:
            module = checked(driver.cuModuleLoadData(cubin))
            try:
                function = checked(driver.cuModuleGetFunction(module, b"spread"))
                attribute = driver.CUfunction_attribute
                checked(
                    driver.cuFuncSetAttribute(
                        function, attribute.CU_FUNC_ATTRIBUTE_NON_PORTABLE_CLUSTER_SIZE_ALLOWED, 1
                    )
                )
                checked(
                    driver.cuFuncSetAttribute(
                        function,
                        attribute.CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                        smem_budget,
                    )
                )
                cluster = driver.CUlaunchAttribute()
                cluster.id = driver.CUlaunchAttributeID.CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION
                (
                    cluster.value.clusterDim.x,
                    cluster.value.clusterDim.y,
                    cluster.value.clusterDim.z,
                ) = (
                    blocks,
                    1,
                    1,
                )
                config = driver.CUlaunchConfig()
                config.gridDimX, config.gridDimY, config.gridDimZ = blocks, 1, 1
                config.blockDimX, config.blockDimY, config.blockDimZ = 32, 1, 1
                config.sharedMemBytes = smem_budget
                # A device configuration (MIG, for one) may support no cluster that large.
                if checked(driver.cuOccupancyMaxPotentialClusterSize(function, config)) < blocks:
                    return 0
                config.attrs, config.numAttrs = [cluster], 1
                return checked(driver.cuOccupancyMaxActiveClusters(function, config))
            finally:
                driver.cuModuleUnload(module)
        finally:
            driver.cuCtxPopCurrent()
            driver.cuDevicePrimaryCtxRelease(device)
    except RuntimeError:
        return 0


def _profile_rates(
    device_name: str,
) -> "tuple[tuple[tuple[str, float], ...], float, float, float, float]":
    """The ``tensor_core_rates``, ``hbm_rate``, ``launch_latency``, ``hbm_latency`` and
    ``cta_interval`` of *device_name*'s GPU profile; empty and zero without one."""
    from tileops._perf import find_profile

    profile = find_profile(device_name)
    if profile is None:
        return (), 0.0, 0.0, 0.0, 0.0
    rates = tuple(
        sorted(
            (dtype, float(section["effective"]))
            for dtype, section in (profile.get("tensor_core") or {}).items()
            if "effective" in section
        )
    )
    hbm = float((profile.get("hbm") or {}).get("effective", 0.0))
    launch = profile.get("launch") or {}
    latency = float(launch.get("latency", 0.0))
    hbm_latency = float((profile.get("hbm") or {}).get("latency", 0.0))
    cta_interval = float(launch.get("cta_interval", 0.0))
    return rates, hbm, latency, hbm_latency, cta_interval


# Cached per device index, never process-wide: one process may drive several cards, and
# they need not be the same model or architecture. Selection reads these on the per-call
# path, so an uncached `get_device_name` string scan would run on every forward.
@functools.lru_cache(maxsize=16)
def _device_facts(index: int) -> CudaFacts:
    major, minor = torch.cuda.get_device_capability(index)
    props = torch.cuda.get_device_properties(index)
    name = torch.cuda.get_device_name(index)
    tensor_core_rates, hbm_rate, launch_latency, hbm_latency, cta_interval = _profile_rates(name)
    from tileops._kernels.constants import MAX_CLUSTER_BLOCKS

    arch = major * 10 + minor
    blocks = MAX_CLUSTER_BLOCKS.get(arch)
    smem_budget = props.shared_memory_per_block_optin
    return CudaFacts(
        arch=arch,
        calibration=calibration_key(name),
        sm_count=props.multi_processor_count,
        smem_budget=smem_budget,
        threads_per_sm=props.max_threads_per_multi_processor,
        regs_per_sm=props.regs_per_multiprocessor,
        smem_per_sm=props.shared_memory_per_multiprocessor,
        l2_bytes=props.L2_cache_size,
        tensor_core_rates=tensor_core_rates,
        hbm_rate=hbm_rate,
        launch_latency=launch_latency,
        hbm_latency=hbm_latency,
        cta_interval=cta_interval,
        spread_clusters=_spread_clusters(index, blocks, smem_budget) if blocks else 0,
    )


def device_facts(index: "int | None" = None) -> CudaFacts:
    """The facts of CUDA device *index*; defaults to the current device.

    The one reader of CUDA device facts: call specs, build targets and kernels all read
    through it. The index is resolved before the cache is read, so ``None`` never
    names whichever device happened to be current on the first call. Raises without a
    device: a stand-in for a fact decides a dispatch the caller cannot tell from a measured
    one.
    """
    return _device_facts(torch.cuda.current_device() if index is None else index)


def forget_device_properties() -> None:
    """Drop the cached accelerator type and the facts of every device, so the next query
    probes the device again."""
    from tileops._utils.device import current_accelerator_type

    _device_facts.cache_clear()
    current_accelerator_type.cache_clear()

"""One engine server process, its log, and the memory of the card it runs on."""

from __future__ import annotations

import os
import signal
import subprocess
import threading
import time
from pathlib import Path
from typing import NamedTuple

from scripts.serving.engine import Engine

_SAMPLE_S = 1.0


class GpuReading(NamedTuple):
    used_mib: float
    total_mib: float
    clock_mhz: float


def _gpu_query(visible: str | None) -> list[str]:
    """The nvidia-smi command for the first card of *visible*, a ``CUDA_VISIBLE_DEVICES`` value."""
    fields = "memory.used,memory.total,clocks.current.graphics"
    query = ["nvidia-smi", f"--query-gpu={fields}", "--format=csv,noheader,nounits"]
    # nvidia-smi lists every card, whichever the server is given.
    return query + ["-i", visible.split(",")[0]] if visible else query


def read_gpu() -> GpuReading | None:
    """The visible card's memory and graphics clock, ``None`` where nvidia-smi cannot say."""
    query = _gpu_query(os.environ.get("CUDA_VISIBLE_DEVICES"))
    try:
        out = subprocess.run(query, capture_output=True, text=True, timeout=10, check=True).stdout
        return GpuReading(*map(float, out.splitlines()[0].split(",")))
    except (OSError, subprocess.SubprocessError, IndexError, TypeError, ValueError):
        return None


class GpuSampler:
    """The card's memory and clock, read in the background."""

    def __init__(self) -> None:
        self._samples: list[tuple[float, GpuReading | None]] = []
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def __enter__(self) -> GpuSampler:
        self._thread.start()
        return self

    def __exit__(self, *exc) -> None:
        self._stop.set()
        self._thread.join()

    def _run(self) -> None:
        while not self._stop.is_set():
            reading = read_gpu()
            self._samples.append((time.perf_counter(), reading))
            self._stop.wait(_SAMPLE_S)

    def since(self, start: float) -> list[GpuReading] | None:
        """The readings from *start* on, ``None`` if one failed or there are none."""
        readings = [r for t, r in list(self._samples) if t >= start]
        return readings if readings and None not in readings else None


class Server:
    """A running server. Its log is a file, read back for what happened between two points."""

    def __init__(
        self,
        engine: Engine,
        impl: str,
        model_path: Path,
        port: int,
        args: tuple[str, ...],
        cache_dir: Path,
        log_path: Path,
    ) -> None:
        self._engine = engine
        self._log_path = log_path
        self.command = engine.command(model_path, port, args)
        # Every compile cache starts empty.
        env = os.environ | engine.environment(impl)
        # A line must reach the log when it is printed: requests are matched to what they logged.
        env["PYTHONUNBUFFERED"] = "1"
        for name in (
            "TILELANG_CACHE_DIR",
            "TILELANG_TMP_DIR",
            "TRITON_CACHE_DIR",
            "TORCHINDUCTOR_CACHE_DIR",
            "CUDA_CACHE_PATH",
            "FLASHINFER_WORKSPACE_BASE",
            "XDG_CACHE_HOME",
            "SGLANG_CACHE_DIR",
        ):
            path = cache_dir / name.lower()
            path.mkdir(parents=True)
            env[name] = str(path)
        self._started = time.perf_counter()
        with log_path.open("w") as log:
            self._process = subprocess.Popen(
                self.command, env=env, stdout=log, stderr=log, start_new_session=True
            )

    def log(self, start: int = 0) -> str:
        """The log from byte *start*."""
        with self._log_path.open("rb") as f:
            f.seek(start)
            return f.read().decode(errors="replace")

    def log_size(self) -> int:
        return self._log_path.stat().st_size

    def wait_ready(self) -> float:
        """The seconds from the process's start until it takes requests."""
        # Several cold starts long: only a hang takes it.
        timeout_s = 15 * 60
        while time.perf_counter() - self._started < timeout_s:
            if self._engine.is_ready(self.log()):
                return time.perf_counter() - self._started
            if self._process.poll() is not None:
                raise RuntimeError(f"the server exited with code {self._process.returncode}")
            time.sleep(0.5)
        raise TimeoutError(f"the server was not ready in {timeout_s} s")

    def stop(self) -> None:
        """End the server and every process it started."""
        # Three such waits fit between the job's SIGTERM and its SIGKILL.
        timeout_s = 60
        for sig in (signal.SIGTERM, signal.SIGKILL):
            try:
                os.killpg(self._process.pid, sig)
            except ProcessLookupError:
                break
            try:
                self._process.wait(timeout_s)
            except subprocess.TimeoutExpired:
                continue
        self._process.wait(timeout_s)

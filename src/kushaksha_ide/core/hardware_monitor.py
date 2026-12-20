# SPDX-License-Identifier: Apache-2.0

"""Hardware monitoring service (CPU/RAM via psutil + optional NVML GPU telemetry).

Strict rules:
- Never import pynvml unless GPU polling is explicitly requested.
- Degrade gracefully on CPU-only machines or when nvidia-ml-py is missing.
- Never fabricate training metrics from NVML; TrainingMetricsSnapshot comes only
  from an active Training Studio process/callback.
"""

from __future__ import annotations

import contextlib
import logging
from dataclasses import dataclass, field
from typing import Any, Protocol

import psutil

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class GpuProcessInfo:
    """Single active process occupying NVIDIA GPU memory."""

    pid: int
    name: str
    used_memory_mb: float | None = None


@dataclass(slots=True)
class GpuSnapshot:
    """Point-in-time hardware telemetry for one NVIDIA GPU."""

    index: int
    name: str
    architecture: str | None = None
    driver_version: str | None = None
    total_vram_mb: float = 0.0
    used_vram_mb: float = 0.0
    free_vram_mb: float = 0.0
    gpu_utilization_pct: float | None = None
    memory_utilization_pct: float | None = None
    temperature_c: float | None = None
    power_draw_w: float | None = None
    power_limit_w: float | None = None
    processes: list[GpuProcessInfo] = field(default_factory=list)


@dataclass(slots=True)
class SystemSnapshot:
    """Combined host CPU/RAM and optional NVIDIA GPU telemetry."""

    cpu_percent: float
    cpu_count_logical: int
    ram_total_mb: float
    ram_used_mb: float
    ram_percent: float
    nvml_available: bool = False
    nvml_status_message: str = ""
    driver_version: str | None = None
    gpus: list[GpuSnapshot] = field(default_factory=list)


@dataclass(slots=True)
class TrainingMetricsSnapshot:
    """Real training metrics pushed exclusively by Training Studio callbacks/logs."""

    run_name: str
    epoch: int
    total_epochs: int
    batch: int | None = None
    total_batches: int | None = None
    train_loss: float | None = None
    val_loss: float | None = None
    precision: float | None = None
    recall: float | None = None
    map50: float | None = None
    map50_95: float | None = None
    learning_rate: float | None = None
    elapsed_seconds: float | None = None
    eta_seconds: float | None = None


class NvmlBackend(Protocol):
    """Injectable protocol around pynvml for deterministic testing."""

    def init(self) -> None: ...
    def shutdown(self) -> None: ...
    def driver_version(self) -> str | None: ...
    def device_count(self) -> int: ...
    def query_gpu(self, index: int) -> GpuSnapshot: ...


_ARCH_NAMES: dict[int, str] = {
    2: "Kepler",
    3: "Maxwell",
    4: "Pascal",
    5: "Volta",
    6: "Turing",
    7: "Ampere",
    8: "Ada Lovelace",
    9: "Hopper",
    10: "Blackwell",
}


def _decode_str(val: Any) -> str:
    if isinstance(val, bytes):
        return val.decode("utf-8", errors="replace")
    return str(val)


def _lookup_process_name(pid: int) -> str:
    try:
        return str(psutil.Process(pid).name())
    except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.ZombieProcess):
        return f"pid:{pid}"


class RealNvmlBackend:
    """Lazy wrapper around optional `nvidia-ml-py` (`pynvml`)."""

    def __init__(self) -> None:
        self._nvml: Any = None
        self._initialized = False

    def init(self) -> None:
        import pynvml  # Lazy import by design — never imported at app startup

        pynvml.nvmlInit()
        self._nvml = pynvml
        self._initialized = True

    def shutdown(self) -> None:
        if self._nvml is not None and self._initialized:
            try:
                self._nvml.nvmlShutdown()
            except Exception as exc:
                logger.debug("NVML shutdown error: %s", exc)
            finally:
                self._initialized = False

    def driver_version(self) -> str | None:
        if not self._initialized:
            return None
        try:
            return _decode_str(self._nvml.nvmlSystemGetDriverVersion())
        except Exception as exc:
            logger.debug("Failed to read NVIDIA driver version: %s", exc)
            return None

    def device_count(self) -> int:
        if not self._initialized:
            return 0
        return int(self._nvml.nvmlDeviceGetCount())

    def query_gpu(self, index: int) -> GpuSnapshot:
        nvml = self._nvml
        handle = nvml.nvmlDeviceGetHandleByIndex(index)
        name = _decode_str(nvml.nvmlDeviceGetName(handle))
        driver = self.driver_version()

        arch: str | None = None
        if hasattr(nvml, "nvmlDeviceGetArchitecture"):
            try:
                arch_code = int(nvml.nvmlDeviceGetArchitecture(handle))
                arch = _ARCH_NAMES.get(arch_code, f"arch_{arch_code}")
            except Exception:
                arch = None

        mem = nvml.nvmlDeviceGetMemoryInfo(handle)
        total_mb = float(mem.total) / (1024.0 * 1024.0)
        used_mb = float(mem.used) / (1024.0 * 1024.0)
        free_mb = float(mem.free) / (1024.0 * 1024.0)

        gpu_util: float | None = None
        mem_util: float | None = None
        try:
            rates = nvml.nvmlDeviceGetUtilizationRates(handle)
            gpu_util = float(rates.gpu)
            mem_util = float(rates.memory)
        except Exception:
            pass

        temp_c: float | None = None
        with contextlib.suppress(Exception):
            temp_c = float(nvml.nvmlDeviceGetTemperature(handle, nvml.NVML_TEMPERATURE_GPU))

        power_w: float | None = None
        with contextlib.suppress(Exception):
            power_w = float(nvml.nvmlDeviceGetPowerUsage(handle)) / 1000.0

        limit_w: float | None = None
        with contextlib.suppress(Exception):
            limit_w = float(nvml.nvmlDeviceGetPowerManagementLimit(handle)) / 1000.0

        processes: list[GpuProcessInfo] = []
        seen_pids: set[int] = set()
        for fn_name in (
            "nvmlDeviceGetComputeRunningProcesses",
            "nvmlDeviceGetGraphicsRunningProcesses",
        ):
            fn = getattr(nvml, fn_name, None)
            if fn is None:
                continue
            try:
                for proc in fn(handle):
                    pid = int(proc.pid)
                    if pid in seen_pids:
                        continue
                    seen_pids.add(pid)
                    raw_mem = getattr(proc, "usedGpuMemory", None)
                    used_proc_mb = (
                        float(raw_mem) / (1024.0 * 1024.0)
                        if isinstance(raw_mem, (int, float)) and raw_mem >= 0
                        else None
                    )
                    processes.append(
                        GpuProcessInfo(
                            pid=pid,
                            name=_lookup_process_name(pid),
                            used_memory_mb=used_proc_mb,
                        )
                    )
            except Exception:
                continue

        return GpuSnapshot(
            index=index,
            name=name,
            architecture=arch,
            driver_version=driver,
            total_vram_mb=total_mb,
            used_vram_mb=used_mb,
            free_vram_mb=free_mb,
            gpu_utilization_pct=gpu_util,
            memory_utilization_pct=mem_util,
            temperature_c=temp_c,
            power_draw_w=power_w,
            power_limit_w=limit_w,
            processes=processes,
        )


class HardwareMonitorService:
    """Provides host CPU/RAM and optional NVIDIA GPU snapshots with clean lifecycle."""

    def __init__(
        self,
        nvml_backend: NvmlBackend | None = None,
        *,
        enable_gpu: bool = True,
    ) -> None:
        self._nvml_backend: NvmlBackend | None = nvml_backend
        self._enable_gpu = enable_gpu
        self._nvml_initialized = False
        self._nvml_failed = False
        self._nvml_message = ""
        self._active_training: TrainingMetricsSnapshot | None = None

    @property
    def nvml_active(self) -> bool:
        return self._nvml_initialized

    @property
    def active_training_metrics(self) -> TrainingMetricsSnapshot | None:
        return self._active_training

    def set_training_metrics(self, snapshot: TrainingMetricsSnapshot | None) -> None:
        """Accept real metrics pushed by Training Studio (never synthesized)."""
        self._active_training = snapshot

    def set_gpu_enabled(self, enabled: bool) -> None:
        if enabled == self._enable_gpu:
            return
        self._enable_gpu = enabled
        if not enabled:
            self.shutdown_gpu()
        else:
            self._nvml_failed = False
            self._nvml_message = ""

    def _ensure_nvml(self) -> bool:
        if not self._enable_gpu:
            self._nvml_message = "GPU monitoring disabled in settings."
            return False
        if self._nvml_initialized:
            return True
        if self._nvml_failed:
            return False

        backend = self._nvml_backend if self._nvml_backend is not None else RealNvmlBackend()
        try:
            backend.init()
        except ImportError:
            self._nvml_failed = True
            self._nvml_message = (
                "nvidia-ml-py is not installed. Install optional extra '[metrics]' for GPU stats."
            )
            return False
        except Exception as exc:
            self._nvml_failed = True
            self._nvml_message = f"NVML unavailable ({exc}); showing CPU/RAM only."
            logger.info("%s", self._nvml_message)
            return False

        self._nvml_backend = backend
        self._nvml_initialized = True
        self._nvml_message = "NVML active."
        return True

    def snapshot(self) -> SystemSnapshot:
        vm = psutil.virtual_memory()
        cpu_pct = float(psutil.cpu_percent(interval=None))
        cpu_count = psutil.cpu_count(logical=True) or 1

        gpus: list[GpuSnapshot] = []
        driver: str | None = None
        nvml_ok = False

        if self._ensure_nvml() and self._nvml_backend is not None:
            try:
                driver = self._nvml_backend.driver_version()
                count = self._nvml_backend.device_count()
                for idx in range(count):
                    gpus.append(self._nvml_backend.query_gpu(idx))
                nvml_ok = True
                if count == 0:
                    self._nvml_message = "NVML initialized, but no NVIDIA GPUs detected."
            except Exception as exc:
                self._nvml_message = f"NVML polling error: {exc}"
                logger.warning("%s", self._nvml_message)
                nvml_ok = False

        return SystemSnapshot(
            cpu_percent=cpu_pct,
            cpu_count_logical=cpu_count,
            ram_total_mb=float(vm.total) / (1024.0 * 1024.0),
            ram_used_mb=float(vm.used) / (1024.0 * 1024.0),
            ram_percent=float(vm.percent),
            nvml_available=nvml_ok,
            nvml_status_message=self._nvml_message,
            driver_version=driver,
            gpus=gpus,
        )

    def estimate_vram_warning(self, required_mb: float) -> str | None:
        """Return an advisory warning if free VRAM looks lower than required_mb."""
        if not self._enable_gpu or required_mb <= 0:
            return None
        snap = self.snapshot()
        if not snap.nvml_available or not snap.gpus:
            return None
        best_free = max(g.free_vram_mb for g in snap.gpus)
        if best_free < required_mb:
            return (
                f"Low free VRAM: ~{best_free:.0f} MiB available vs ~{required_mb:.0f} MiB "
                "recommended. You may close another GPU process or proceed at your own risk."
            )
        return None

    def shutdown_gpu(self) -> None:
        if self._nvml_backend is not None and self._nvml_initialized:
            self._nvml_backend.shutdown()
        self._nvml_initialized = False

    def shutdown(self) -> None:
        self.shutdown_gpu()

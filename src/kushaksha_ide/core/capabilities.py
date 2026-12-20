# SPDX-License-Identifier: Apache-2.0

"""Lightweight, zero-import Capability Registry for optional integrations.

Probes use importlib.util.find_spec, importlib.metadata.version, and
shutil.which so heavy libraries (PyTorch, Ultralytics, EasyOCR, TensorRT,
pynvml) are NEVER imported during application startup.
"""

from __future__ import annotations

import importlib.metadata as md
import importlib.util
import shutil
from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from kushaksha_ide.core.environment_service import EnvironmentInfo, EnvironmentService


class CapabilityState(StrEnum):
    """Distinguishes installed packages from detected/configured/operational states."""

    UNAVAILABLE = "unavailable"
    DETECTED = "detected"
    INSTALLED = "installed"
    NEEDS_CONFIG = "needs_config"
    AVAILABLE = "available"
    OPERATIONAL = "operational"
    ERROR = "error"


@dataclass(slots=True)
class CapabilityStatus:
    """Diagnostic record describing a single capability or optional backend."""

    key: str
    display_name: str
    state: CapabilityState
    version: str | None = None
    provider: str = "builtin"
    reason: str = ""
    install_hint: str = ""
    extra_group: str = ""
    details: dict[str, Any] = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        if self.details is None:
            self.details = {}

    @property
    def is_available(self) -> bool:
        """True when ready to use without missing deps or configuration."""
        return self.state in (CapabilityState.AVAILABLE, CapabilityState.OPERATIONAL)

    @property
    def is_installed(self) -> bool:
        """True when the backing package/tool is present (even if unconfigured)."""
        return self.state in (
            CapabilityState.INSTALLED,
            CapabilityState.NEEDS_CONFIG,
            CapabilityState.AVAILABLE,
            CapabilityState.OPERATIONAL,
        )


ProbeFn = Callable[[], CapabilityStatus]


def _safe_spec_exists(module_name: str) -> bool:
    try:
        return importlib.util.find_spec(module_name) is not None
    except (ImportError, ValueError, ModuleNotFoundError):
        return False


def _safe_dist_version(*dist_names: str) -> str | None:
    for name in dist_names:
        try:
            return md.version(name)
        except md.PackageNotFoundError:
            continue
    return None


def _probe_opencv() -> CapabilityStatus:
    present = _safe_spec_exists("cv2")
    version = _safe_dist_version("opencv-python-headless", "opencv-python", "opencv-contrib-python")
    installed_wheels = [
        w
        for w in ("opencv-python-headless", "opencv-python", "opencv-contrib-python")
        if _safe_dist_version(w) is not None
    ]
    if not present:
        return CapabilityStatus(
            key="opencv",
            display_name="OpenCV",
            state=CapabilityState.UNAVAILABLE,
            provider="cv2",
            reason="cv2 module not found in active interpreter.",
            install_hint='uv pip install "opencv-python-headless>=4.10"',
        )
    reason = "Headless OpenCV ready."
    if len(installed_wheels) > 1:
        reason = f"WARNING: multiple OpenCV wheels installed: {', '.join(installed_wheels)}"
    return CapabilityStatus(
        key="opencv",
        display_name="OpenCV",
        state=CapabilityState.AVAILABLE,
        version=version,
        provider=installed_wheels[0] if installed_wheels else "cv2",
        reason=reason,
        details={"wheels": installed_wheels},
    )


def _probe_orangecv() -> CapabilityStatus:
    present = _safe_spec_exists("orangecv")
    version = _safe_dist_version("orangecv")
    return CapabilityStatus(
        key="orangecv",
        display_name="OrangeCV",
        state=CapabilityState.AVAILABLE if present else CapabilityState.UNAVAILABLE,
        version=version,
        provider="orangecv",
        reason="Standalone CV library ready." if present else "orangecv package not installed.",
        install_hint="uv pip install -e packages/orangecv",
    )


def _probe_pytorch() -> CapabilityStatus:
    present = _safe_spec_exists("torch")
    version = _safe_dist_version("torch")
    if not present:
        return CapabilityStatus(
            key="pytorch",
            display_name="PyTorch",
            state=CapabilityState.UNAVAILABLE,
            provider="torch",
            reason="Optional deep learning runtime not installed.",
            install_hint='uv pip install -e ".[yolo]"',
            extra_group="yolo",
        )
    return CapabilityStatus(
        key="pytorch",
        display_name="PyTorch",
        state=CapabilityState.INSTALLED,
        version=version,
        provider="torch",
        reason="Package installed (CUDA runtime not probed on startup to avoid import cost).",
        extra_group="yolo",
    )


def _probe_ultralytics() -> CapabilityStatus:
    present = _safe_spec_exists("ultralytics")
    version = _safe_dist_version("ultralytics")
    if not present:
        return CapabilityStatus(
            key="ultralytics",
            display_name="Ultralytics YOLO",
            state=CapabilityState.UNAVAILABLE,
            provider="ultralytics",
            reason="Optional YOLO integration not installed.",
            install_hint='uv pip install -e ".[yolo]"',
            extra_group="yolo",
        )
    return CapabilityStatus(
        key="ultralytics",
        display_name="Ultralytics YOLO",
        state=CapabilityState.AVAILABLE,
        version=version,
        provider="ultralytics",
        reason="Package installed; models load lazily only when requested.",
        extra_group="yolo",
    )


def _probe_sam3(checkpoint_path_getter: Callable[[], str]) -> CapabilityStatus:
    has_sam3_module = _safe_spec_exists("ultralytics.models.sam.sam3")
    ul_version = _safe_dist_version("ultralytics")
    ckpt_raw = checkpoint_path_getter().strip()
    ckpt_exists = bool(ckpt_raw) and Path(ckpt_raw).expanduser().is_file()
    ckpt_has_sam3 = ckpt_exists and "sam3" in Path(ckpt_raw).stem.lower()
    has_clip = _safe_spec_exists("clip")

    if not has_sam3_module:
        return CapabilityStatus(
            key="sam3",
            display_name="SAM 3 Segmentation",
            state=CapabilityState.UNAVAILABLE,
            provider="ultralytics.sam3",
            reason="Ultralytics SAM 3 module is not installed.",
            install_hint='uv pip install -e ".[sam]"',
            extra_group="sam",
            details={"clip_installed": has_clip, "checkpoint_configured": False},
        )
    if not ckpt_exists:
        return CapabilityStatus(
            key="sam3",
            display_name="SAM 3 Segmentation",
            state=CapabilityState.NEEDS_CONFIG,
            version=ul_version,
            provider="ultralytics.sam3",
            reason=(
                "SAM 3 module installed, but no local checkpoint is configured. "
                "KushakshaAI never auto-downloads SAM 3 weights."
            ),
            install_hint="Set a local SAM 3 .pt/.pth checkpoint path in Settings.",
            extra_group="sam",
            details={"clip_installed": has_clip, "checkpoint_configured": False},
        )
    if not ckpt_has_sam3:
        return CapabilityStatus(
            key="sam3",
            display_name="SAM 3 Segmentation",
            state=CapabilityState.NEEDS_CONFIG,
            version=ul_version,
            provider="ultralytics.sam3",
            reason=(
                "Checkpoint file exists, but filename stem lacks 'sam3' "
                "(required by Ultralytics SAM3Predictor routing)."
            ),
            extra_group="sam",
            details={
                "clip_installed": has_clip,
                "checkpoint_configured": True,
                "checkpoint_path": ckpt_raw,
            },
        )
    note = (
        "Interactive prompts ready (text/semantic prompts also available)."
        if has_clip
        else "Interactive point/box prompts ready (install 'clip' for text prompts)."
    )
    return CapabilityStatus(
        key="sam3",
        display_name="SAM 3 Segmentation",
        state=CapabilityState.AVAILABLE,
        version=ul_version,
        provider="ultralytics.sam3",
        reason=note,
        extra_group="sam",
        details={
            "clip_installed": has_clip,
            "checkpoint_configured": True,
            "checkpoint_path": ckpt_raw,
        },
    )


def _probe_clip() -> CapabilityStatus:
    present = _safe_spec_exists("clip")
    version = _safe_dist_version("clip", "openai-clip")
    return CapabilityStatus(
        key="clip",
        display_name="CLIP (SAM 3 Text Prompts)",
        state=CapabilityState.INSTALLED if present else CapabilityState.UNAVAILABLE,
        version=version,
        provider="clip",
        reason=(
            "Installed for semantic text prompts."
            if present
            else "Optional; only needed for SAM 3 text/semantic prompting."
        ),
        install_hint="Install CLIP manually before enabling SAM 3 text prompts.",
        extra_group="sam",
    )


def _probe_easyocr() -> CapabilityStatus:
    present = _safe_spec_exists("easyocr")
    version = _safe_dist_version("easyocr")
    return CapabilityStatus(
        key="easyocr",
        display_name="EasyOCR",
        state=CapabilityState.AVAILABLE if present else CapabilityState.UNAVAILABLE,
        version=version,
        provider="easyocr",
        reason="Installed; loads lazily on request." if present else "Optional OCR not installed.",
        install_hint='uv pip install -e ".[ocr]"',
        extra_group="ocr",
    )


def _probe_cuda() -> CapabilityStatus:
    nvidia_smi = shutil.which("nvidia-smi")
    nvcc = shutil.which("nvcc")
    has_nvml = _safe_spec_exists("pynvml")
    if nvidia_smi or has_nvml:
        reason = (
            "NVIDIA driver tooling detected. PyTorch CUDA runtime status is verified "
            "lazily when a CUDA workload is requested."
        )
        return CapabilityStatus(
            key="cuda",
            display_name="CUDA / NVIDIA Driver",
            state=CapabilityState.DETECTED,
            provider="nvidia-smi" if nvidia_smi else "pynvml",
            reason=reason,
            details={"nvidia_smi": bool(nvidia_smi), "nvcc": bool(nvcc), "pynvml": has_nvml},
        )
    if nvcc:
        return CapabilityStatus(
            key="cuda",
            display_name="CUDA / NVIDIA Driver",
            state=CapabilityState.DETECTED,
            provider="nvcc",
            reason="CUDA toolkit found, but no NVIDIA driver utility (nvidia-smi) detected.",
            details={"nvidia_smi": False, "nvcc": True, "pynvml": False},
        )
    return CapabilityStatus(
        key="cuda",
        display_name="CUDA / NVIDIA Driver",
        state=CapabilityState.UNAVAILABLE,
        provider="none",
        reason=(
            "No NVIDIA driver or CUDA toolkit detected; CPU-supported features remain available."
        ),
        details={"nvidia_smi": False, "nvcc": False, "pynvml": False},
    )


def _probe_tensorrt() -> CapabilityStatus:
    present = _safe_spec_exists("tensorrt")
    version = _safe_dist_version("tensorrt")
    return CapabilityStatus(
        key="tensorrt",
        display_name="TensorRT",
        state=CapabilityState.INSTALLED if present else CapabilityState.UNAVAILABLE,
        version=version,
        provider="tensorrt",
        reason=(
            "Installed; runtime compatibility verified on model load."
            if present
            else "Optional acceleration backend not installed."
        ),
    )


def _probe_nvidia_monitoring() -> CapabilityStatus:
    present = _safe_spec_exists("pynvml")
    version = _safe_dist_version("nvidia-ml-py", "nvidia-ml-py3", "pynvml")
    if not present:
        return CapabilityStatus(
            key="nvidia_monitoring",
            display_name="NVIDIA Monitoring (NVML)",
            state=CapabilityState.UNAVAILABLE,
            provider="nvidia-ml-py",
            reason="Optional NVML binding not installed; CPU/RAM monitoring still works.",
            install_hint='uv pip install -e ".[metrics]"',
            extra_group="metrics",
        )
    return CapabilityStatus(
        key="nvidia_monitoring",
        display_name="NVIDIA Monitoring (NVML)",
        state=CapabilityState.INSTALLED,
        version=version,
        provider="nvidia-ml-py",
        reason="Installed; NVML initializes lazily when Hardware Monitor polls GPU.",
        extra_group="metrics",
    )


class CapabilityRegistry:
    """Extensible registry tracking optional dependency and hardware availability."""

    def __init__(
        self,
        *,
        sam3_checkpoint_getter: Callable[[], str] | None = None,
        environment_service: EnvironmentService | None = None,
        register_defaults: bool = True,
    ) -> None:
        self._probes: dict[str, ProbeFn] = {}
        self._cache: dict[str, CapabilityStatus] = {}
        self._sam3_ckpt_getter = sam3_checkpoint_getter or (lambda: "")
        self._env_service = environment_service
        if register_defaults:
            self.register_probe("opencv", lambda: self._eval_opencv())
            self.register_probe("orangecv", lambda: self._eval_orangecv())
            self.register_probe("pytorch", lambda: self._eval_pytorch())
            self.register_probe("ultralytics", lambda: self._eval_ultralytics())
            self.register_probe("sam3", lambda: self._eval_sam3())
            self.register_probe("clip", lambda: self._eval_clip())
            self.register_probe("easyocr", lambda: self._eval_easyocr())
            self.register_probe("cuda", lambda: self._eval_cuda())
            self.register_probe("tensorrt", lambda: self._eval_tensorrt())
            self.register_probe("nvidia_monitoring", lambda: self._eval_nvidia_monitoring())
        if self._env_service is not None:
            self._env_service.environment_changed.connect(lambda _info: self.refresh())

    def _active_env_info(self) -> EnvironmentInfo | None:
        if self._env_service is None:
            return None
        info = self._env_service.active_info
        # Before first async/sync probe completes on IDE env, use fast in-proc fallback
        if (
            info.is_current_ide_env
            and not info.packages
            and not info.module_specs
            and info.is_valid
        ):
            return None
        return info

    def _eval_opencv(self) -> CapabilityStatus:
        env = self._active_env_info()
        if env is None:
            return _probe_opencv()
        if not env.is_valid:
            return CapabilityStatus(
                "opencv", "OpenCV", CapabilityState.ERROR, reason=env.error or "Invalid env"
            )
        wheels = [
            w
            for w in ("opencv-python-headless", "opencv-python", "opencv-contrib-python")
            if w in env.packages
        ]
        present = env.module_specs.get("cv2", bool(wheels))
        if not present:
            return CapabilityStatus(
                "opencv",
                "OpenCV",
                CapabilityState.UNAVAILABLE,
                provider=env.name,
                reason=f"cv2 not found in environment {env.name!r}.",
                install_hint='uv pip install "opencv-python-headless>=4.10"',
            )
        reason = f"Available in {env.name}."
        if len(wheels) > 1:
            reason = f"WARNING in {env.name}: multiple OpenCV wheels ({', '.join(wheels)})"
        return CapabilityStatus(
            "opencv",
            "OpenCV",
            CapabilityState.AVAILABLE,
            version=env.packages.get(wheels[0]) if wheels else None,
            provider=wheels[0] if wheels else "cv2",
            reason=reason,
            details={"wheels": wheels, "interpreter": env.interpreter},
        )

    def _eval_orangecv(self) -> CapabilityStatus:
        env = self._active_env_info()
        if env is None:
            return _probe_orangecv()
        if not env.is_valid:
            return CapabilityStatus(
                "orangecv", "OrangeCV", CapabilityState.ERROR, reason=env.error or "Invalid env"
            )
        present = env.module_specs.get("orangecv", "orangecv" in env.packages)
        return CapabilityStatus(
            "orangecv",
            "OrangeCV",
            CapabilityState.AVAILABLE if present else CapabilityState.UNAVAILABLE,
            version=env.packages.get("orangecv"),
            provider=env.name,
            reason=f"Ready in {env.name}." if present else f"Not installed in {env.name}.",
            install_hint="uv pip install -e packages/orangecv",
        )

    def _eval_pytorch(self) -> CapabilityStatus:
        env = self._active_env_info()
        if env is None:
            return _probe_pytorch()
        if not env.is_valid:
            return CapabilityStatus(
                "pytorch", "PyTorch", CapabilityState.ERROR, reason=env.error or "Invalid env"
            )
        if "torch" in env.import_errors:
            return CapabilityStatus(
                "pytorch",
                "PyTorch",
                CapabilityState.ERROR,
                version=env.packages.get("torch"),
                provider=env.name,
                reason=f"Import failed in {env.name}: {env.import_errors['torch']}",
            )
        present = env.module_specs.get("torch", "torch" in env.packages)
        if not present:
            return CapabilityStatus(
                "pytorch",
                "PyTorch",
                CapabilityState.UNAVAILABLE,
                provider=env.name,
                reason=f"Not installed in {env.name}.",
                install_hint='uv pip install -e ".[yolo]"',
                extra_group="yolo",
            )
        state = (
            CapabilityState.OPERATIONAL
            if env.cuda_runtime_available is not None
            else CapabilityState.INSTALLED
        )
        reason = (
            f"Operational in {env.name} (CUDA={'Yes' if env.cuda_runtime_available else 'CPU'})."
            if env.cuda_runtime_available is not None
            else f"Installed in {env.name} (CUDA runtime verified on workload or deep check)."
        )
        return CapabilityStatus(
            "pytorch",
            "PyTorch",
            state,
            version=env.packages.get("torch"),
            provider=env.name,
            reason=reason,
            extra_group="yolo",
        )

    def _eval_ultralytics(self) -> CapabilityStatus:
        env = self._active_env_info()
        if env is None:
            return _probe_ultralytics()
        if not env.is_valid:
            return CapabilityStatus(
                "ultralytics",
                "Ultralytics YOLO",
                CapabilityState.ERROR,
                reason=env.error or "Invalid env",
            )
        if "ultralytics" in env.import_errors:
            return CapabilityStatus(
                "ultralytics",
                "Ultralytics YOLO",
                CapabilityState.ERROR,
                version=env.packages.get("ultralytics"),
                provider=env.name,
                reason=f"Import failed in {env.name}: {env.import_errors['ultralytics']}",
            )
        present = env.module_specs.get("ultralytics", "ultralytics" in env.packages)
        if not present:
            return CapabilityStatus(
                "ultralytics",
                "Ultralytics YOLO",
                CapabilityState.UNAVAILABLE,
                provider=env.name,
                reason=f"Not installed in {env.name}.",
                install_hint='uv pip install -e ".[yolo]"',
                extra_group="yolo",
            )
        return CapabilityStatus(
            "ultralytics",
            "Ultralytics YOLO",
            CapabilityState.AVAILABLE,
            version=env.packages.get("ultralytics"),
            provider=env.name,
            reason=f"Installed in {env.name}; models load lazily on request.",
            extra_group="yolo",
        )

    def _eval_sam3(self) -> CapabilityStatus:
        env = self._active_env_info()
        if env is None:
            return _probe_sam3(self._sam3_ckpt_getter)
        if not env.is_valid:
            return CapabilityStatus(
                "sam3",
                "SAM 3 Segmentation",
                CapabilityState.ERROR,
                reason=env.error or "Invalid env",
            )
        has_sam3 = env.module_specs.get("ultralytics.models.sam.sam3", False)
        ul_ver = env.packages.get("ultralytics")
        ckpt_raw = self._sam3_ckpt_getter().strip()
        ckpt_exists = bool(ckpt_raw) and Path(ckpt_raw).expanduser().is_file()
        ckpt_has_sam3 = ckpt_exists and "sam3" in Path(ckpt_raw).stem.lower()
        has_clip = env.module_specs.get(
            "clip", "clip" in env.packages or "openai-clip" in env.packages
        )
        if not has_sam3:
            return CapabilityStatus(
                "sam3",
                "SAM 3 Segmentation",
                CapabilityState.UNAVAILABLE,
                provider=env.name,
                reason=f"Ultralytics SAM 3 module not installed in {env.name}.",
                install_hint='uv pip install -e ".[sam]"',
                extra_group="sam",
                details={"clip_installed": has_clip, "checkpoint_configured": ckpt_exists},
            )
        if not ckpt_exists:
            return CapabilityStatus(
                "sam3",
                "SAM 3 Segmentation",
                CapabilityState.NEEDS_CONFIG,
                version=ul_ver,
                provider=env.name,
                reason=f"SAM 3 installed in {env.name}, but no local checkpoint is configured.",
                install_hint="Set a local sam3*.pt/.pth checkpoint path in Settings.",
                extra_group="sam",
                details={"clip_installed": has_clip, "checkpoint_configured": False},
            )
        if not ckpt_has_sam3:
            return CapabilityStatus(
                "sam3",
                "SAM 3 Segmentation",
                CapabilityState.NEEDS_CONFIG,
                version=ul_ver,
                provider=env.name,
                reason="Checkpoint filename stem lacks 'sam3' required by Ultralytics.",
                extra_group="sam",
                details={"clip_installed": has_clip, "checkpoint_configured": True},
            )
        return CapabilityStatus(
            "sam3",
            "SAM 3 Segmentation",
            CapabilityState.AVAILABLE,
            version=ul_ver,
            provider=env.name,
            reason=f"Ready in {env.name} (CLIP={'Yes' if has_clip else 'No'}).",
            extra_group="sam",
            details={"clip_installed": has_clip, "checkpoint_configured": True},
        )

    def _eval_clip(self) -> CapabilityStatus:
        env = self._active_env_info()
        if env is None:
            return _probe_clip()
        present = env.module_specs.get(
            "clip", "clip" in env.packages or "openai-clip" in env.packages
        )
        ver = env.packages.get("clip") or env.packages.get("openai-clip")
        return CapabilityStatus(
            "clip",
            "CLIP (SAM 3 Text Prompts)",
            CapabilityState.INSTALLED if present else CapabilityState.UNAVAILABLE,
            version=ver,
            provider=env.name,
            reason=f"Installed in {env.name}." if present else f"Optional; absent in {env.name}.",
            extra_group="sam",
        )

    def _eval_easyocr(self) -> CapabilityStatus:
        env = self._active_env_info()
        if env is None:
            return _probe_easyocr()
        present = env.module_specs.get("easyocr", "easyocr" in env.packages)
        return CapabilityStatus(
            "easyocr",
            "EasyOCR",
            CapabilityState.AVAILABLE if present else CapabilityState.UNAVAILABLE,
            version=env.packages.get("easyocr"),
            provider=env.name,
            reason=f"Installed in {env.name}."
            if present
            else f"Optional OCR absent in {env.name}.",
            install_hint='uv pip install -e ".[ocr]"',
            extra_group="ocr",
        )

    def _eval_cuda(self) -> CapabilityStatus:
        env = self._active_env_info()
        base = _probe_cuda()
        if env is not None and env.cuda_runtime_available is not None:
            if env.cuda_runtime_available:
                base.state = CapabilityState.OPERATIONAL
                base.reason = f"PyTorch CUDA operational in {env.name}."
            else:
                base.state = (
                    CapabilityState.DETECTED
                    if base.state == CapabilityState.DETECTED
                    else CapabilityState.UNAVAILABLE
                )
                base.reason = f"PyTorch CUDA returned False in {env.name} (CPU-only PyTorch)."
        return base

    def _eval_tensorrt(self) -> CapabilityStatus:
        env = self._active_env_info()
        if env is None:
            return _probe_tensorrt()
        present = env.module_specs.get("tensorrt", "tensorrt" in env.packages)
        return CapabilityStatus(
            "tensorrt",
            "TensorRT",
            CapabilityState.INSTALLED if present else CapabilityState.UNAVAILABLE,
            version=env.packages.get("tensorrt"),
            provider=env.name,
            reason=f"Installed in {env.name}." if present else f"Not installed in {env.name}.",
        )

    def _eval_nvidia_monitoring(self) -> CapabilityStatus:
        env = self._active_env_info()
        if env is None:
            return _probe_nvidia_monitoring()
        present = env.module_specs.get("pynvml", "nvidia-ml-py" in env.packages)
        return CapabilityStatus(
            "nvidia_monitoring",
            "NVIDIA Monitoring (NVML)",
            CapabilityState.INSTALLED if present else CapabilityState.UNAVAILABLE,
            version=env.packages.get("nvidia-ml-py"),
            provider=env.name,
            reason=(
                f"Installed in {env.name}."
                if present
                else f"Not installed in {env.name} (CPU/RAM monitoring still works)."
            ),
            install_hint='uv pip install -e ".[metrics]"',
            extra_group="metrics",
        )

    def register_probe(self, key: str, probe: ProbeFn) -> None:
        self._probes[key] = probe
        self._cache.pop(key, None)

    def keys(self) -> list[str]:
        return list(self._probes.keys())

    def get(self, key: str, *, refresh: bool = False) -> CapabilityStatus:
        if key not in self._probes:
            return CapabilityStatus(
                key=key,
                display_name=key,
                state=CapabilityState.UNAVAILABLE,
                reason=f"Unknown capability key: {key!r}",
            )
        if refresh or key not in self._cache:
            self._cache[key] = self._probes[key]()
        return self._cache[key]

    def is_available(self, key: str, *, refresh: bool = False) -> bool:
        return self.get(key, refresh=refresh).is_available

    def all_statuses(self, *, refresh: bool = False) -> dict[str, CapabilityStatus]:
        return {key: self.get(key, refresh=refresh) for key in self._probes}

    def refresh(self) -> dict[str, CapabilityStatus]:
        self._cache.clear()
        return self.all_statuses(refresh=True)

    def summary_counts(self) -> tuple[int, int]:
        statuses = self.all_statuses()
        available = sum(1 for s in statuses.values() if s.is_available or s.is_installed)
        return available, len(statuses)

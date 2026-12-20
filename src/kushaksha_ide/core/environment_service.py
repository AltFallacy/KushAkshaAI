# SPDX-License-Identifier: Apache-2.0

"""Central authoritative EnvironmentService for active Python interpreter & dependencies.

All modules consume EnvironmentService rather than independently probing
sys.executable or caching stale package lists.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from PySide6.QtCore import QObject, Signal

from kushaksha_ide.core.jobs import JobManager, sanitize_env

KEY_PACKAGES: tuple[str, ...] = (
    "PySide6",
    "PyQt5",
    "PyQt6",
    "pygame",
    "opencv-python-headless",
    "opencv-python",
    "opencv-contrib-python",
    "numpy",
    "torch",
    "torchvision",
    "ultralytics",
    "easyocr",
    "nvidia-ml-py",
    "PyYAML",
    "Pillow",
    "pyqtgraph",
    "pandas",
)


def analyze_package_conflicts(
    packages: dict[str, str],
    *,
    host_pythonpath: str = "",
) -> list[str]:
    """Detect known compatibility hazards (duplicate OpenCV wheels, Qt5/Qt6 mix, ROS)."""
    warnings: list[str] = []
    cv_wheels = [
        name
        for name in ("opencv-python-headless", "opencv-python", "opencv-contrib-python")
        if name in packages
    ]
    if len(cv_wheels) > 1:
        warnings.append(
            f"Conflicting OpenCV wheels installed simultaneously: {', '.join(cv_wheels)}. "
            "Keep only one (prefer 'opencv-python-headless' with PySide6)."
        )
    if "PySide6" in packages and ("PyQt5" in packages or "PyQt6" in packages):
        warnings.append("Qt binding conflict: PySide6 co-installed with PyQt5/PyQt6.")
    if "PySide6" in packages and "opencv-python" in packages:
        warnings.append(
            "GUI 'opencv-python' wheel alongside PySide6 may clash on Linux X11 Qt plugins."
        )
    if "pygame" in packages and "PySide6" in packages:
        warnings.append(
            "Legacy 'pygame' detected alongside PySide6 (avoid running both in one process)."
        )
    if "/opt/ros/" in host_pythonpath:
        warnings.append(
            "Host PYTHONPATH contains '/opt/ros/'; "
            "KushakshaAI sanitizes subprocess env automatically."
        )
    return warnings


_ALL_PROBE_PACKAGES: tuple[str, ...] = tuple(
    dict.fromkeys(
        [
            *KEY_PACKAGES,
            "orangecv",
            "tensorrt",
            "clip",
            "openai-clip",
        ]
    )
)

_PROBE_SPECS: tuple[str, ...] = (
    "cv2",
    "orangecv",
    "torch",
    "ultralytics",
    "ultralytics.models.sam.sam3",
    "clip",
    "easyocr",
    "tensorrt",
    "pynvml",
)


@dataclass(slots=True)
class EnvironmentInfo:
    """Authoritative snapshot of the active Python environment."""

    interpreter: str
    name: str
    root: str
    python_version: str = "unknown"
    is_valid: bool = False
    is_current_ide_env: bool = False
    packages: dict[str, str] = field(default_factory=dict)
    module_specs: dict[str, bool] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    ultralytics_schema: dict[str, Any] | None = None
    cuda_runtime_available: bool | None = None
    import_errors: dict[str, str] = field(default_factory=dict)
    error: str | None = None
    last_refreshed: str = field(
        default_factory=lambda: datetime.now(UTC).isoformat(timespec="seconds")
    )


def _normalize_exe_path(path: str | Path) -> str:
    raw = str(path).strip()
    if not raw:
        raw = sys.executable
    # Preserve venv symlinks! Never call Path.resolve() on venv/bin/python.
    return os.path.abspath(os.path.expanduser(raw))


def _derive_name_and_root(exe_path: str) -> tuple[str, str]:
    p = Path(exe_path)
    if p.parent.name in ("bin", "Scripts") and (p.parent.parent / "pyvenv.cfg").is_file():
        return p.parent.parent.name, str(p.parent.parent)
    return p.name, str(p.parent)


def probe_environment_sync(
    interpreter: str | Path,
    *,
    verify_imports: bool = False,
) -> EnvironmentInfo:
    """Inspect a target Python interpreter via an isolated read-only subprocess."""
    exe = _normalize_exe_path(interpreter)
    name, root = _derive_name_and_root(exe)
    is_ide_env = exe == _normalize_exe_path(sys.executable)

    if not Path(exe).is_file():
        return EnvironmentInfo(
            interpreter=exe,
            name=name,
            root=root,
            is_valid=False,
            is_current_ide_env=is_ide_env,
            error=f"Interpreter executable not found: {exe}",
        )

    script = (
        "import importlib.metadata as md, importlib.util as iu, json, sys\n"
        f"pkgs_to_check = {list(_ALL_PROBE_PACKAGES)!r}\n"
        f"specs_to_check = {list(_PROBE_SPECS)!r}\n"
        "pkgs = {}\n"
        "for k in pkgs_to_check:\n"
        "  try: pkgs[k] = md.version(k)\n"
        "  except md.PackageNotFoundError: pass\n"
        "specs = {}\n"
        "for s in specs_to_check:\n"
        "  try: specs[s] = iu.find_spec(s) is not None\n"
        "  except Exception: specs[s] = False\n"
        "ul_schema = None\n"
        "if specs.get('ultralytics'):\n"
        "  try:\n"
        "    import yaml\n"
        "    spec = iu.find_spec('ultralytics')\n"
        "    if spec and spec.origin:\n"
        "      from pathlib import Path\n"
        "      cfg_p = Path(spec.origin).parent / 'cfg' / 'default.yaml'\n"
        "      if cfg_p.is_file():\n"
        "        ul_schema = {\n"
        "          'defaults': yaml.safe_load(cfg_p.read_text(encoding='utf-8')),\n"
        "          'version': pkgs.get('ultralytics'),\n"
        "        }\n"
        "  except Exception: pass\n"
        "cuda_ok = None\n"
        "imp_err = {}\n"
        f"if {bool(verify_imports)!r}:\n"
        "  if specs.get('torch'):\n"
        "    try:\n"
        "      import torch\n"
        "      cuda_ok = bool(torch.cuda.is_available())\n"
        "    except Exception as e: imp_err['torch'] = str(e)\n"
        "  if specs.get('ultralytics'):\n"
        "    try: import ultralytics\n"
        "    except Exception as e: imp_err['ultralytics'] = str(e)\n"
        "print(json.dumps({\n"
        "  'py': sys.version.split()[0], 'pkgs': pkgs, 'specs': specs,\n"
        "  'ul_schema': ul_schema, 'cuda_ok': cuda_ok, 'imp_err': imp_err\n"
        "}))\n"
    )

    try:
        proc = subprocess.run(
            [exe, "-c", script],
            capture_output=True,
            text=True,
            timeout=30 if verify_imports else 15,
            env=sanitize_env(),
            check=False,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        return EnvironmentInfo(
            interpreter=exe,
            name=name,
            root=root,
            is_valid=False,
            is_current_ide_env=is_ide_env,
            error=f"Failed to execute interpreter {exe}: {exc}",
        )

    if proc.returncode != 0:
        msg = (proc.stderr or proc.stdout).strip() or f"Exited with code {proc.returncode}"
        return EnvironmentInfo(
            interpreter=exe,
            name=name,
            root=root,
            is_valid=False,
            is_current_ide_env=is_ide_env,
            error=msg,
        )

    try:
        payload = json.loads(proc.stdout.strip().splitlines()[-1])
    except (json.JSONDecodeError, IndexError) as exc:
        return EnvironmentInfo(
            interpreter=exe,
            name=name,
            root=root,
            is_valid=False,
            is_current_ide_env=is_ide_env,
            error=f"Invalid probe response: {exc}",
        )

    pkgs = {str(k): str(v) for k, v in payload.get("pkgs", {}).items()}
    specs = {str(k): bool(v) for k, v in payload.get("specs", {}).items()}
    imp_err = {str(k): str(v) for k, v in payload.get("imp_err", {}).items()}
    warnings = analyze_package_conflicts(pkgs, host_pythonpath=os.environ.get("PYTHONPATH", ""))

    return EnvironmentInfo(
        interpreter=exe,
        name=name,
        root=root,
        python_version=str(payload.get("py", "unknown")),
        is_valid=True,
        is_current_ide_env=is_ide_env,
        packages=pkgs,
        module_specs=specs,
        warnings=warnings,
        ultralytics_schema=payload.get("ul_schema"),
        cuda_runtime_available=payload.get("cuda_ok"),
        import_errors=imp_err,
        error=None,
    )


class EnvironmentService(QObject):
    """Single authoritative source of truth for the active Python environment."""

    environment_changing = Signal(str)
    environment_changed = Signal(object)  # EnvironmentInfo
    refresh_failed = Signal(str)

    def __init__(
        self,
        job_manager: JobManager,
        *,
        initial_interpreter: str = "",
        parent: QObject | None = None,
    ) -> None:
        super().__init__(parent)
        self._jobs = job_manager
        self._cache: dict[str, EnvironmentInfo] = {}
        self._active_path = _normalize_exe_path(initial_interpreter)
        self._is_refreshing = False

        # Populate lightweight initial info without blocking or importing heavy DL libs
        self._active_info = self._build_initial_info(self._active_path)

    @staticmethod
    def _build_initial_info(exe: str) -> EnvironmentInfo:
        name, root = _derive_name_and_root(exe)
        is_ide = exe == _normalize_exe_path(sys.executable)
        valid = Path(exe).is_file()
        return EnvironmentInfo(
            interpreter=exe,
            name=name,
            root=root,
            python_version=sys.version.split()[0] if is_ide else "unknown",
            is_valid=valid,
            is_current_ide_env=is_ide,
            error=None if valid else f"Interpreter not found: {exe}",
        )

    @property
    def active_interpreter(self) -> str:
        return self._active_path

    @property
    def active_info(self) -> EnvironmentInfo:
        return self._active_info

    @property
    def is_refreshing(self) -> bool:
        return self._is_refreshing

    def set_active_interpreter_sync(
        self,
        interpreter: str | Path,
        *,
        force_refresh: bool = False,
        verify_imports: bool = False,
    ) -> EnvironmentInfo:
        """Synchronously switch & probe interpreter (used by tests & startup)."""
        exe = _normalize_exe_path(interpreter)
        self.environment_changing.emit(exe)
        if not force_refresh and not verify_imports and exe in self._cache:
            info = self._cache[exe]
        else:
            info = probe_environment_sync(exe, verify_imports=verify_imports)
            self._cache[exe] = info
        self._active_path = exe
        self._active_info = info
        if info.error:
            self.refresh_failed.emit(info.error)
        self.environment_changed.emit(info)
        return info

    def set_active_interpreter_async(
        self,
        interpreter: str | Path,
        *,
        force_refresh: bool = True,
        verify_imports: bool = False,
    ) -> None:
        """Asynchronously inspect & switch active interpreter without freezing UI."""
        exe = _normalize_exe_path(interpreter)
        self._active_path = exe
        self.environment_changing.emit(exe)
        if not force_refresh and not verify_imports and exe in self._cache:
            info = self._cache[exe]
            self._active_info = info
            self.environment_changed.emit(info)
            return

        self._is_refreshing = True

        def _on_done(info: EnvironmentInfo) -> None:
            self._is_refreshing = False
            self._cache[exe] = info
            if exe == self._active_path:
                self._active_info = info
                if info.error:
                    self.refresh_failed.emit(info.error)
                self.environment_changed.emit(info)

        def _on_err(msg: str, _tb: str) -> None:
            self._is_refreshing = False
            self.refresh_failed.emit(msg)

        self._jobs.submit(
            f"env_probe:{exe}",
            probe_environment_sync,
            exe,
            verify_imports=verify_imports,
            on_result=_on_done,
            on_error=_on_err,
        )

    def refresh_active(self, *, verify_imports: bool = False, async_mode: bool = True) -> None:
        if async_mode:
            self.set_active_interpreter_async(
                self._active_path, force_refresh=True, verify_imports=verify_imports
            )
        else:
            self.set_active_interpreter_sync(
                self._active_path, force_refresh=True, verify_imports=verify_imports
            )

    def invalidate_cache(self, interpreter: str | Path | None = None) -> None:
        if interpreter is None:
            self._cache.clear()
        else:
            self._cache.pop(_normalize_exe_path(interpreter), None)

    @staticmethod
    def has_nvidia_driver() -> bool:
        return shutil.which("nvidia-smi") is not None

"""Phase 8 tests for EnvironmentService, dependency sync, and CapabilityRegistry."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

from kushaksha_ide.core.capabilities import CapabilityRegistry, CapabilityState
from kushaksha_ide.core.environment_service import (
    EnvironmentService,
    probe_environment_sync,
)
from kushaksha_ide.core.jobs import JobManager
from kushaksha_ide.core.settings import AppSettings, SettingsStore
from kushaksha_ide.ui.main_window import MainWindow

TRIDENT_PYTHON = Path("/home/sachinm/codingalright/tridentwork/.venv/bin/python")


def test_probe_current_venv_has_no_ultralytics() -> None:
    info = probe_environment_sync(sys.executable)
    assert info.is_valid is True
    assert info.python_version != "unknown"
    assert "PySide6" in info.packages
    assert info.module_specs.get("ultralytics") is False
    assert info.ultralytics_schema is None


def test_probe_invalid_and_deleted_interpreter(tmp_path: Path) -> None:
    missing = tmp_path / "nonexistent" / "bin" / "python"
    info = probe_environment_sync(str(missing))
    assert info.is_valid is False
    assert info.error != ""

    not_python = tmp_path / "fake.txt"
    not_python.write_text("not executable", encoding="utf-8")
    info2 = probe_environment_sync(str(not_python))
    assert info2.is_valid is False
    assert info2.error != ""


@pytest.mark.skipif(not TRIDENT_PYTHON.is_file(), reason="External DL venv not present")
def test_probe_external_dl_venv_detects_ultralytics_and_schema() -> None:
    info = probe_environment_sync(str(TRIDENT_PYTHON))
    assert info.is_valid is True
    assert "ultralytics" in info.packages
    assert "torch" in info.packages
    assert info.module_specs.get("ultralytics") is True
    assert info.ultralytics_schema is not None
    assert len(info.ultralytics_schema.get("defaults", {})) > 50
    assert "epochs" in info.ultralytics_schema["defaults"]
    assert "lr0" in info.ultralytics_schema["defaults"]


def test_environment_service_switches_and_updates_capabilities(tmp_path: Path) -> None:
    jobs = JobManager()
    svc = EnvironmentService(jobs, initial_interpreter=sys.executable)
    caps = CapabilityRegistry(environment_service=svc)

    info1 = svc.set_active_interpreter_sync(sys.executable)
    assert info1.is_valid is True
    assert caps.get("ultralytics").state == CapabilityState.UNAVAILABLE
    assert caps.get("orangecv").state == CapabilityState.AVAILABLE

    # Switch to invalid interpreter -> capabilities reflect invalid/unavailable cleanly
    bad_info = svc.set_active_interpreter_sync(str(tmp_path / "missing_py"))
    assert bad_info.is_valid is False
    assert svc.active_info.is_valid is False

    # Switch back to valid interpreter -> restores info
    info2 = svc.set_active_interpreter_sync(sys.executable)
    assert info2.is_valid is True
    assert svc.active_info.interpreter == info1.interpreter


@pytest.mark.skipif(not TRIDENT_PYTHON.is_file(), reason="External DL venv not present")
def test_main_window_syncs_status_and_training_on_env_switch(qtbot, tmp_path: Path) -> None:
    store = SettingsStore(tmp_path / "settings.json")
    store.save(AppSettings(active_python=sys.executable))
    win = MainWindow(settings_store=store, enable_status_timer=False)
    qtbot.addWidget(win)

    # Start on .venv (no ultralytics)
    win.env_service.set_active_interpreter_sync(sys.executable)
    assert "env:" in win.env_pill.text().lower()
    assert win.capabilities.get("ultralytics").state == CapabilityState.UNAVAILABLE

    # Open training module lazily and switch to tridentwork venv
    win.navigate("training")
    win.env_service.set_active_interpreter_sync(str(TRIDENT_PYTHON))
    assert win.capabilities.get("ultralytics").state == CapabilityState.AVAILABLE
    assert win._training_widget is not None
    assert win._training_widget.yolo_config._installed_defaults is not None
    assert len(win._training_widget.yolo_config._installed_defaults) > 50

    # Switch back to .venv -> clears installed schema and marks ultralytics unavailable
    win.env_service.set_active_interpreter_sync(sys.executable)
    assert win.capabilities.get("ultralytics").state == CapabilityState.UNAVAILABLE
    assert win._training_widget.yolo_config._installed_defaults is None
    win.close()

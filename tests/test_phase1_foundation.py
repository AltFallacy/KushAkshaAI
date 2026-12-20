"""Phase 1 tests: settings, workspace, capabilities, hardware monitor, jobs, and shell."""

from __future__ import annotations

import json
import subprocess
import sys
import threading
from pathlib import Path

import pytest
from PySide6.QtWidgets import QWidget

from kushaksha_ide.core.capabilities import (
    CapabilityRegistry,
    CapabilityState,
    CapabilityStatus,
)
from kushaksha_ide.core.hardware_monitor import (
    GpuProcessInfo,
    GpuSnapshot,
    HardwareMonitorService,
    TrainingMetricsSnapshot,
)
from kushaksha_ide.core.jobs import JobManager, SubprocessRunner, sanitize_env
from kushaksha_ide.core.settings import SettingsStore
from kushaksha_ide.core.workspace import WORKSPACE_FILENAME, ProjectManager
from kushaksha_ide.ui.main_window import MainWindow
from kushaksha_ide.ui.theme import build_stylesheet

# ---------------------------------------------------------------------------
# Settings & Workspace
# ---------------------------------------------------------------------------


def test_settings_persistence_and_corruption_recovery(tmp_path: Path) -> None:
    path = tmp_path / "settings.json"
    store = SettingsStore(path)

    defaults = store.load()
    assert defaults.theme == "dark"
    assert defaults.autosave_enabled is False
    assert defaults.confirm_discard is True
    assert defaults.write_batch_phase1_to_disk is False
    assert store.last_warning is None

    defaults.theme = "light"
    defaults.hardware_poll_interval_ms = 2000
    defaults.active_python = "/usr/bin/python3"
    defaults.add_recent_workspace(tmp_path / "proj_a")
    defaults.add_recent_workspace(tmp_path / "proj_b")
    defaults.add_recent_workspace(tmp_path / "proj_a")  # deduplicated to front
    store.save(defaults)

    loaded = store.load()
    assert loaded.theme == "light"
    assert loaded.hardware_poll_interval_ms == 2000
    assert loaded.active_python == "/usr/bin/python3"
    assert len(loaded.recent_workspaces) == 2
    assert loaded.recent_workspaces[0].endswith("proj_a")

    # Corrupted JSON recovers gracefully with warning
    path.write_text("{not valid json", encoding="utf-8")
    recovered = store.load()
    assert recovered.theme == "dark"
    assert store.last_warning is not None

    # Invalid values clamp/fallback safely
    path.write_text(json.dumps({"theme": "neon", "hardware_poll_interval_ms": 5}), encoding="utf-8")
    sanitized = store.load()
    assert sanitized.theme == "dark"
    assert sanitized.hardware_poll_interval_ms == 250


def test_workspace_create_open_save_and_recent(tmp_path: Path) -> None:
    store = SettingsStore(tmp_path / "settings.json")
    settings = store.load()
    mgr = ProjectManager(store, settings)

    ws_dir = tmp_path / "my_cv_project"
    ws = mgr.create(ws_dir, name="Stereo Lab", description="Test workspace")
    assert (ws_dir / WORKSPACE_FILENAME).is_file()
    assert (ws_dir / "datasets").is_dir()
    assert (ws_dir / "scripts").is_dir()
    assert (ws_dir / "runs").is_dir()
    assert ws.name == "Stereo Lab"

    ws.description = "Updated description"
    mgr.save(ws)
    mgr.close()
    assert mgr.current is None

    reopened = mgr.open(ws_dir)
    assert reopened.name == "Stereo Lab"
    assert reopened.description == "Updated description"
    assert str(ws_dir.resolve()) in mgr.recent_workspaces()

    # Corrupted manifest raises ValueError cleanly
    (ws_dir / WORKSPACE_FILENAME).write_text("broken{", encoding="utf-8")
    with pytest.raises(ValueError):
        mgr.open(ws_dir)


# ---------------------------------------------------------------------------
# Capability Registry
# ---------------------------------------------------------------------------


def test_capability_registry_states_and_custom_probe(tmp_path: Path) -> None:
    ckpt = tmp_path / "sam3_base.pt"
    reg = CapabilityRegistry(sam3_checkpoint_getter=lambda: str(ckpt))
    assert reg.get("opencv").is_available
    assert reg.get("orangecv").is_available
    assert not reg.get("pytorch").is_available
    assert not reg.get("ultralytics").is_available
    assert not reg.get("sam3").is_available
    assert reg.get("nvidia_monitoring").is_installed

    # Custom probe extension
    reg.register_probe(
        "custom_backend",
        lambda: CapabilityStatus(
            key="custom_backend",
            display_name="Custom",
            state=CapabilityState.NEEDS_CONFIG,
            reason="API key missing",
        ),
    )
    assert reg.get("custom_backend").state == CapabilityState.NEEDS_CONFIG
    assert not reg.is_available("custom_backend")
    assert reg.get("does_not_exist").state == CapabilityState.UNAVAILABLE


# ---------------------------------------------------------------------------
# Hardware Monitor (Mock NVML + Fallback + Live NVML Check)
# ---------------------------------------------------------------------------


class _FakeNvml:
    def __init__(self, *, fail_init: bool = False) -> None:
        self.fail_init = fail_init
        self.init_called = 0
        self.shutdown_called = 0

    def init(self) -> None:
        self.init_called += 1
        if self.fail_init:
            raise RuntimeError("No NVIDIA driver")

    def shutdown(self) -> None:
        self.shutdown_called += 1

    def driver_version(self) -> str | None:
        return "620.70.10"

    def device_count(self) -> int:
        return 1

    def query_gpu(self, index: int) -> GpuSnapshot:
        return GpuSnapshot(
            index=index,
            name="Fake RTX 3050",
            architecture="Ampere",
            driver_version="620.70.10",
            total_vram_mb=6144.0,
            used_vram_mb=1024.0,
            free_vram_mb=5120.0,
            gpu_utilization_pct=15.0,
            memory_utilization_pct=20.0,
            temperature_c=48.0,
            power_draw_w=18.5,
            power_limit_w=75.0,
            processes=[GpuProcessInfo(pid=1234, name="python", used_memory_mb=512.0)],
        )


def test_hardware_monitor_mock_nvml_and_cleanup() -> None:
    backend = _FakeNvml()
    mon = HardwareMonitorService(nvml_backend=backend, enable_gpu=True)
    snap = mon.snapshot()
    assert backend.init_called == 1
    assert snap.nvml_available is True
    assert snap.gpus[0].name == "Fake RTX 3050"
    assert snap.gpus[0].processes[0].used_memory_mb == 512.0
    assert mon.estimate_vram_warning(8000.0) is not None
    assert mon.estimate_vram_warning(1000.0) is None

    # Training metrics stay None unless pushed explicitly
    assert mon.active_training_metrics is None
    tm = TrainingMetricsSnapshot(run_name="exp1", epoch=2, total_epochs=10, train_loss=0.42)
    mon.set_training_metrics(tm)
    assert mon.active_training_metrics == tm

    mon.shutdown()
    assert backend.shutdown_called == 1
    assert mon.nvml_active is False


def test_hardware_monitor_graceful_fallback_without_nvml() -> None:
    backend = _FakeNvml(fail_init=True)
    mon = HardwareMonitorService(nvml_backend=backend, enable_gpu=True)
    snap = mon.snapshot()
    assert snap.nvml_available is False
    assert snap.gpus == []
    assert snap.cpu_count_logical >= 1
    assert snap.ram_total_mb > 0
    assert "NVML unavailable" in snap.nvml_status_message
    mon.shutdown()


def test_hardware_monitor_live_nvml_smoke() -> None:
    mon = HardwareMonitorService(enable_gpu=True)
    try:
        snap = mon.snapshot()
        assert snap.ram_total_mb > 0
        # Either real NVML works (NVIDIA host) or gracefully reports unavailable
        if snap.nvml_available and snap.gpus:
            assert snap.gpus[0].total_vram_mb > 0
            assert snap.gpus[0].name
        else:
            assert snap.nvml_status_message
    finally:
        mon.shutdown()


# ---------------------------------------------------------------------------
# Async Jobs & Subprocess Runner
# ---------------------------------------------------------------------------


def test_sanitize_env_strips_ros_pythonpath() -> None:
    env = sanitize_env(
        base_env={
            "PATH": "/usr/bin",
            "PYTHONPATH": "/opt/ros/jazzy/lib/python3.12/site-packages:/custom/lib",
        },
        overrides={"KUSHAKSHA_TEST": "1"},
    )
    assert env["PYTHONPATH"] == "/custom/lib"
    assert env["KUSHAKSHA_TEST"] == "1"

    env_empty = sanitize_env(base_env={"PYTHONPATH": "/opt/ros/jazzy/lib"})
    assert "PYTHONPATH" not in env_empty


def test_job_manager_executes_and_cancels(qtbot) -> None:
    mgr = JobManager()
    results: list[object] = []
    progress_events: list[tuple[int, str]] = []
    done_evt = threading.Event()

    def work(progress_cb, cancel_event):
        progress_cb(50, "halfway")
        assert not cancel_event.is_set()
        return 42

    mgr.submit(
        "add_job",
        work,
        inject_hooks=True,
        on_progress=lambda p, m: progress_events.append((p, m)),
        on_result=results.append,
        on_finished=lambda _n: done_evt.set(),
    )
    qtbot.waitUntil(done_evt.is_set, timeout=3000)
    qtbot.waitUntil(lambda: results == [42] and progress_events == [(50, "halfway")], timeout=3000)

    cancelled_flag: list[str] = []
    started_evt = threading.Event()
    cancel_done = threading.Event()

    def cancellable(progress_cb, cancel_event):
        started_evt.set()
        while not cancel_event.is_set():
            cancel_event.wait(0.01)
        return "stopped"

    h2 = mgr.submit(
        "cancel_job",
        cancellable,
        inject_hooks=True,
        on_cancelled=cancelled_flag.append,
        on_finished=lambda _n: cancel_done.set(),
    )
    assert started_evt.wait(2.0)
    h2.cancel()
    qtbot.waitUntil(cancel_done.is_set, timeout=3000)
    qtbot.waitUntil(lambda: cancelled_flag == ["cancel_job"], timeout=3000)


def test_subprocess_runner_captures_stdout_and_stderr(qtbot) -> None:
    runner = SubprocessRunner()
    out_chunks: list[str] = []
    err_chunks: list[str] = []
    codes: list[int] = []
    runner.stdout_received.connect(out_chunks.append)
    runner.stderr_received.connect(err_chunks.append)
    runner.finished.connect(codes.append)

    runner.start(
        sys.executable,
        ["-c", "import sys; print('hello_out'); print('hello_err', file=sys.stderr)"],
    )
    with qtbot.waitSignal(runner.finished, timeout=5000):
        pass
    assert codes == [0]
    assert "hello_out" in "".join(out_chunks)
    assert "hello_err" in "".join(err_chunks)


# ---------------------------------------------------------------------------
# Main Window, Lazy Loading & Theme
# ---------------------------------------------------------------------------


def test_main_window_navigation_lazy_loading_and_theme(qtbot, tmp_path: Path) -> None:
    store = SettingsStore(tmp_path / "settings.json")
    fake_mon = HardwareMonitorService(nvml_backend=_FakeNvml(), enable_gpu=True)
    win = MainWindow(settings_store=store, hardware_monitor=fake_mon, enable_status_timer=False)
    qtbot.addWidget(win)

    # Only 'home' is instantiated at startup; NVML not yet initialized
    assert win.module_host.instantiated_keys() == ["home"]
    assert not fake_mon.nvml_active

    # Theme switching works cleanly
    assert "FF6B1A" in build_stylesheet("dark")
    win.toggle_theme()
    assert win.settings.theme == "light"
    assert "E85A0C" in win.styleSheet()

    # Navigating initializes only the requested module
    hw_widget = win.navigate("hardware_monitor")
    assert isinstance(hw_widget, QWidget)
    assert win.module_host.is_instantiated("hardware_monitor")
    assert not win.module_host.is_instantiated("annotation")
    assert not win.module_host.is_instantiated("training")
    assert fake_mon.nvml_active

    annot_widget = win.navigate("annotation")
    assert isinstance(annot_widget, QWidget)
    assert win.module_host.is_instantiated("annotation")
    assert not win.module_host.is_instantiated("playground")

    win.close()
    assert not fake_mon.nvml_active


# ---------------------------------------------------------------------------
# Startup Import Isolation
# ---------------------------------------------------------------------------


def test_startup_does_not_import_heavy_optional_packages() -> None:
    forbidden = ("torch", "ultralytics", "easyocr", "tensorrt", "pynvml", "pygame", "PyQt5")
    code = (
        "import os, sys; os.environ['QT_QPA_PLATFORM']='offscreen'; "
        "from kushaksha_ide.app import create_app; "
        "from kushaksha_ide.ui.main_window import MainWindow; "
        "from kushaksha_ide.core.settings import SettingsStore; "
        "import tempfile, pathlib; "
        "app = create_app([]); "
        "td = tempfile.mkdtemp(); "
        "w = MainWindow(settings_store=SettingsStore(pathlib.Path(td)/'s.json'), "
        "enable_status_timer=False); "
        f"bad = [m for m in {forbidden!r} "
        "if any(k == m or k.startswith(m + '.') for k in sys.modules)]; "
        "w.close(); "
        "assert not bad, f'Heavy/forbidden modules imported on startup: {bad}'"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"

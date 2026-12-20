"""Phase 5 tests: Dataset Manager UI & Environment Scanner/Manager UI (zero DL deps)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import orangecv as ocv

from kushaksha_ide.core.jobs import JobManager
from kushaksha_ide.core.settings import SettingsStore
from kushaksha_ide.modules.dataset_manager.dataset_widget import DatasetManagerWidget
from kushaksha_ide.modules.env_manager.env_scanner import (
    analyze_package_conflicts,
    discover_environments,
    inspect_environment,
)
from kushaksha_ide.modules.env_manager.env_widget import EnvManagerWidget
from kushaksha_ide.ui.main_window import MainWindow


def _make_dataset(root: Path) -> tuple[Path, Path]:
    img_dir = root / "train" / "images"
    lbl_dir = root / "train" / "labels"
    img_dir.mkdir(parents=True)
    lbl_dir.mkdir(parents=True)
    img = np.zeros((64, 64, 3), dtype=np.uint8)
    for i in range(4):
        stem = f"cam.01.{i:02d}"
        ocv.write_image(img_dir / f"{stem}.png", img)
        cid = 0 if i < 3 else 1
        (lbl_dir / f"{stem}.txt").write_text(f"{cid} 0.5 0.5 0.2 0.2\n", encoding="utf-8")
    return img_dir, lbl_dir


def test_dataset_manager_audit_split_and_sample(qtbot, tmp_path: Path) -> None:
    img_dir, lbl_dir = _make_dataset(tmp_path)
    widget = DatasetManagerWidget(JobManager())
    qtbot.addWidget(widget)
    widget.images_edit.setText(str(img_dir))
    widget.labels_edit.setText(str(lbl_dir))

    widget.run_validation()
    qtbot.waitUntil(lambda: widget.stats_table.rowCount() == 2, timeout=3000)
    assert "HEALTHY" in widget.summary_label.text()

    widget.split_src_edit.setText(str(tmp_path))
    widget.split_out_edit.setText(str(tmp_path / "split_out"))
    widget.train_ratio_spin.setValue(0.5)
    widget.test_ratio_spin.setValue(0.25)
    res = widget.run_split()
    assert res is not None and res.processed == 4

    widget.sample_out_edit.setText(str(tmp_path / "sample_out"))
    widget.sample_class_spin.setValue(0)
    widget.sample_size_spin.setValue(2)
    sres = widget.run_conditional_sample()
    assert sres is not None and sres.processed == 2


def test_env_scanner_conflict_detection_and_real_probe() -> None:
    warnings = analyze_package_conflicts(
        {
            "PySide6": "6.10.3",
            "PyQt5": "5.15.10",
            "pygame": "2.6.1",
            "opencv-python": "4.11.0.86",
            "opencv-python-headless": "5.1.0.95",
        },
        host_pythonpath="/opt/ros/jazzy/lib/python3.12/site-packages",
    )
    assert any("OpenCV wheels" in w for w in warnings)
    assert any("Qt binding conflict" in w for w in warnings)
    assert any("pygame" in w for w in warnings)
    assert any("/opt/ros/" in w for w in warnings)

    envs = discover_environments()
    assert len(envs) >= 1
    report = inspect_environment(envs[0])
    assert report.error is None
    assert "PySide6" in report.packages
    assert "opencv-python-headless" in report.packages


def test_main_window_mounts_dataset_and_env_lazily(qtbot, tmp_path: Path) -> None:
    store = SettingsStore(tmp_path / "settings.json")
    win = MainWindow(settings_store=store, enable_status_timer=False)
    qtbot.addWidget(win)
    assert win.module_host.instantiated_keys() == ["home"]

    ds = win.navigate("dataset")
    assert isinstance(ds, DatasetManagerWidget)
    em = win.navigate("env_manager")
    assert isinstance(em, EnvManagerWidget)
    win.close()

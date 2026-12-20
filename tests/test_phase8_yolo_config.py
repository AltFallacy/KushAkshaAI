"""Phase 8 tests for the complete YOLO hyperparameter & configuration system."""

from __future__ import annotations

import sys
from pathlib import Path

from orangecv.training.yolo_schema import (
    YoloOperationConfig,
    build_effective_args,
    build_ultralytics_op_command,
    default_values_for,
    diff_yolo_configs,
    load_yolo_config,
    save_yolo_config,
    specs_for,
)

from kushaksha_ide.modules.training.yolo_config_widget import YoloConfigWidget


def test_specs_for_operations_and_tasks() -> None:
    train_det = {s.name for s in specs_for("train", "detect", include_advanced=True)}
    assert {"model", "data", "epochs", "lr0", "mosaic", "amp", "device"}.issubset(train_det)
    assert "pose" not in train_det
    assert "angle" not in train_det

    train_pose = {s.name for s in specs_for("train", "pose", include_advanced=True)}
    assert {"pose", "kobj"}.issubset(train_pose)

    train_seg = {s.name for s in specs_for("train", "segment", include_advanced=True)}
    assert {"mask_ratio", "overlap_mask"}.issubset(train_seg)

    train_obb = {s.name for s in specs_for("train", "obb", include_advanced=True)}
    assert "angle" in train_obb

    export_specs = {s.name for s in specs_for("export", "detect", include_advanced=True)}
    assert {"format", "imgsz", "half", "int8", "dynamic", "simplify", "opset"}.issubset(
        export_specs
    )


def test_effective_args_reconciles_against_installed_schema() -> None:
    installed_defaults = {"epochs": 100, "batch": 16, "imgsz": 640, "device": None}
    cfg = YoloOperationConfig(
        operation="train",
        task="detect",
        values={"epochs": 25, "batch": 8, "crop_fraction": 0.9, "unknown_flag": 123},
    )
    effective, unsupported = build_effective_args(cfg, installed_defaults=installed_defaults)
    assert effective["epochs"] == 25
    assert effective["batch"] == 8
    assert any("crop_fraction" in u for u in unsupported)
    assert any("unknown_flag" in u for u in unsupported)
    assert "crop_fraction" not in effective


def test_save_load_diff_and_command_generation(tmp_path: Path) -> None:
    cfg1 = YoloOperationConfig(
        operation="train",
        task="detect",
        values={"model": "yolo11n.pt", "data": "data.yaml", "epochs": 50, "lr0": 0.01},
        ultralytics_version="8.4.48",
    )
    yaml_path = tmp_path / "yolo_cfg.yaml"
    json_path = tmp_path / "yolo_cfg.json"
    save_yolo_config(cfg1, yaml_path)
    save_yolo_config(cfg1, json_path)

    loaded_yaml = load_yolo_config(yaml_path)
    loaded_json = load_yolo_config(json_path)
    assert loaded_yaml.operation == "train"
    assert loaded_yaml.values["epochs"] == 50
    assert loaded_json.ultralytics_version == "8.4.48"

    cfg2 = YoloOperationConfig(
        operation="train",
        task="detect",
        values={"model": "yolo11n.pt", "data": "data.yaml", "epochs": 100, "lr0": 0.005},
    )
    diffs = diff_yolo_configs(cfg1, cfg2)
    assert "epochs" in diffs
    assert diffs["epochs"] == (50, 100)
    assert "lr0" in diffs

    cmd_train, unsup1 = build_ultralytics_op_command(
        sys.executable,
        cfg1,
        installed_defaults={"model": None, "data": None, "epochs": 100, "lr0": 0.01},
    )
    assert cmd_train[:2] == [sys.executable, "-c"]
    assert "train" in cmd_train[2]
    assert "'epochs': 50" in cmd_train[2]
    assert unsup1 == []

    export_cfg = YoloOperationConfig(
        operation="export",
        task="detect",
        values={"model": "best.pt", "format": "onnx", "half": True},
    )
    cmd_export, _ = build_ultralytics_op_command(sys.executable, export_cfg)
    assert cmd_export[:2] == [sys.executable, "-c"]
    assert "export" in cmd_export[2]
    assert "'format': 'onnx'" in cmd_export[2]


def test_yolo_config_widget_ui_sync(qtbot) -> None:
    w = YoloConfigWidget()
    qtbot.addWidget(w)

    w.set_ultralytics_schema({"epochs": 100, "batch": 16, "imgsz": 640}, "8.4.48")
    assert "8.4.48" in w.ver_label.text()

    w.op_combo.setCurrentText("export")
    cfg = w.current_config()
    assert cfg.operation == "export"

    w.op_combo.setCurrentText("train")
    w.task_combo.setCurrentText("pose")
    assert w.current_config().task == "pose"

    defaults = default_values_for("train", "detect")
    assert defaults["epochs"] == 100
    w.reset_to_defaults()
    assert w.current_config().values["epochs"] == 100

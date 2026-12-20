"""Phase 7 tests: Playground pipeline/codegen, Python IDE, Training Studio."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import orangecv as ocv
import pytest
from orangecv.pipeline.codegen import generate_python_script
from orangecv.pipeline.nodes import PipelineStage
from orangecv.pipeline.runner import run_pipeline
from orangecv.training.config import TrainingRunConfig, build_training_command
from orangecv.training.metrics_log import parse_jsonl_metrics, parse_ultralytics_results_csv

from kushaksha_ide.core.capabilities import CapabilityRegistry
from kushaksha_ide.core.hardware_monitor import HardwareMonitorService
from kushaksha_ide.core.jobs import sanitize_env
from kushaksha_ide.modules.editor.editor_widget import PythonEditorWidget
from kushaksha_ide.modules.playground.playground_widget import PlaygroundWidget
from kushaksha_ide.modules.training.training_widget import TrainingStudioWidget


def test_pipeline_execution_and_codegen_executes(tmp_path: Path) -> None:
    img = np.zeros((64, 64, 3), dtype=np.uint8)
    img[16:48, 16:48] = (0, 200, 255)
    in_path = tmp_path / "in.png"
    out_path = tmp_path / "out.png"
    ocv.write_image(in_path, img)

    stages = [
        PipelineStage("gaussian_blur", {"ksize": 5, "sigma": 1.0}),
        PipelineStage("canny_edges", {"low_threshold": 40.0, "high_threshold": 120.0}),
    ]
    res = run_pipeline(img, stages)
    assert res.output_image.shape == (64, 64)
    assert len(res.timings) == 2
    assert res.total_ms >= 0.0

    script = generate_python_script(stages, image_path=str(in_path), output_path=str(out_path))
    proc = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        env=sanitize_env(),
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert out_path.is_file()


def test_playground_widget_zero_pytorch_and_export(qtbot) -> None:
    pg_widget = PlaygroundWidget()
    qtbot.addWidget(pg_widget)
    pg_widget.add_stage("gaussian_blur")
    pg_widget.add_stage("sobel_edges")

    exported: list[tuple[str, str]] = []
    pg_widget.export_code_requested.connect(lambda t, c: exported.append((t, c)))
    code = pg_widget.export_to_editor()
    assert len(exported) == 1
    assert "ocv.gaussian_blur" in code
    assert "ocv.sobel_edges" in code


def test_python_editor_runs_code_in_subprocess(qtbot) -> None:
    ed = PythonEditorWidget()
    qtbot.addWidget(ed)
    ed.open_code_in_new_tab("hi.py", "import orangecv as ocv\nprint('OK_IDE', ocv.__version__)\n")
    ed.run_current()
    qtbot.waitUntil(lambda: "OK_IDE 0.1.0" in ed.console.toPlainText(), timeout=5000)


def test_training_config_and_metric_parsers_and_studio(qtbot, tmp_path: Path) -> None:
    cfg = TrainingRunConfig(
        framework="custom_script",
        model_or_script=str(tmp_path / "train.py"),
        epochs=5,
    )
    argv = build_training_command(sys.executable, cfg)
    assert argv[0] == sys.executable and argv[1].endswith("train.py")

    csv_path = tmp_path / "results.csv"
    csv_path.write_text(
        "epoch, train/box_loss, val/box_loss, "
        "metrics/precision(B), metrics/recall(B), metrics/mAP50(B), lr/pg0\n"
        "1, 1.25, 1.10, 0.70, 0.65, 0.60, 0.01\n"
        "2, 0.85, 0.80, 0.82, 0.78, 0.75, 0.008\n",
        encoding="utf-8",
    )
    pts = parse_ultralytics_results_csv(csv_path)
    assert len(pts) == 2
    assert pts[1].map50 == pytest.approx(0.75)

    jsonl_path = tmp_path / "metrics.jsonl"
    jsonl_path.write_text(
        json.dumps({"epoch": 3, "train_loss": 0.4, "map50": 0.88}) + "\n",
        encoding="utf-8",
    )
    jpts = parse_jsonl_metrics(jsonl_path)
    assert len(jpts) == 1 and jpts[0].epoch == 3

    mon = HardwareMonitorService(enable_gpu=False)
    studio = TrainingStudioWidget(CapabilityRegistry(), mon)
    qtbot.addWidget(studio)
    assert mon.active_training_metrics is None
    studio.update_metrics_points(pts, run_name="exp_test", total_epochs=5)
    assert mon.active_training_metrics is not None
    assert mon.active_training_metrics.epoch == 2
    assert mon.active_training_metrics.map50 == pytest.approx(0.75)
    mon.shutdown()

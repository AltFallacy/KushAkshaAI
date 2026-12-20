# SPDX-License-Identifier: Apache-2.0

"""Training run specification and subprocess command builders."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(slots=True)
class TrainingRunConfig:
    framework: str = "ultralytics"  # "ultralytics" | "custom_script"
    model_or_script: str = "yolo11n.pt"
    data_yaml: str = ""
    epochs: int = 50
    batch_size: int = 16
    imgsz: int = 640
    lr0: float = 0.01
    device: str = "0"
    project_dir: str = "runs"
    run_name: str = "exp"
    extra_args: list[str] = field(default_factory=list)


def build_training_command(python_exe: str, cfg: TrainingRunConfig) -> list[str]:
    """Build subprocess argv for Ultralytics or custom PyTorch training."""
    if cfg.framework == "custom_script":
        if not cfg.model_or_script.strip():
            raise ValueError("Custom script path cannot be empty")
        return [python_exe, cfg.model_or_script, *cfg.extra_args]

    if cfg.framework == "ultralytics":
        if not cfg.data_yaml.strip():
            raise ValueError("data.yaml path is required for Ultralytics training")
        snippet = (
            "from ultralytics import YOLO; "
            f"m = YOLO({cfg.model_or_script!r}); "
            f"m.train(data={cfg.data_yaml!r}, epochs={int(cfg.epochs)}, "
            f"batch={int(cfg.batch_size)}, imgsz={int(cfg.imgsz)}, "
            f"lr0={float(cfg.lr0)}, device={cfg.device!r}, "
            f"project={cfg.project_dir!r}, name={cfg.run_name!r}, exist_ok=True)"
        )
        return [python_exe, "-c", snippet]

    raise ValueError(f"Unsupported training framework: {cfg.framework!r}")

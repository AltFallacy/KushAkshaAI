# SPDX-License-Identifier: Apache-2.0

"""Dynamic, version-aware Ultralytics YOLO parameter schema and config management.

Pure Python (zero Qt, zero mandatory ultralytics import). When an active
interpreter provides its `ultralytics/cfg/default.yaml` snapshot, defaults and
supported keys are reconciled against that exact installed version.
"""

from __future__ import annotations

import copy
import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

YOLO_OPERATIONS: tuple[str, ...] = ("train", "val", "predict", "export")
YOLO_TASKS: tuple[str, ...] = ("detect", "segment", "classify", "pose", "obb")
YOLO_GROUPS: tuple[str, ...] = (
    "Basic",
    "Model and Dataset",
    "Optimisation",
    "Augmentation",
    "Validation",
    "Hardware and Runtime",
    "Advanced",
    "Export/Deployment",
)

EXPORT_FORMATS: tuple[str, ...] = (
    "torchscript",
    "onnx",
    "openvino",
    "engine",
    "coreml",
    "saved_model",
    "pb",
    "tflite",
    "edgetpu",
    "tfjs",
    "paddle",
    "mnn",
    "ncnn",
    "imx",
    "rknn",
    "executorch",
)


@dataclass(frozen=True, slots=True)
class YoloParamSpec:
    name: str
    group: str
    kind: str  # str|path_file|path_dir|int|float|bool|choice|opt_int|opt_float
    default: Any
    description: str
    operations: tuple[str, ...] = YOLO_OPERATIONS
    tasks: tuple[str, ...] = YOLO_TASKS
    choices: tuple[str, ...] = ()
    min_val: float | None = None
    max_val: float | None = None
    step: float = 1.0
    advanced: bool = False


def _p(
    name: str,
    group: str,
    kind: str,
    default: Any,
    description: str,
    *,
    ops: tuple[str, ...] = ("train",),
    tasks: tuple[str, ...] = YOLO_TASKS,
    choices: tuple[str, ...] = (),
    min_val: float | None = None,
    max_val: float | None = None,
    step: float = 1.0,
    advanced: bool = False,
) -> YoloParamSpec:
    return YoloParamSpec(
        name=name,
        group=group,
        kind=kind,
        default=default,
        description=description,
        operations=ops,
        tasks=tasks,
        choices=choices,
        min_val=min_val,
        max_val=max_val,
        step=step,
        advanced=advanced,
    )


YOLO_PARAM_SPECS: tuple[YoloParamSpec, ...] = (
    # --- 1. Basic ---
    _p(
        "model",
        "Basic",
        "path_file",
        "yolo11n.pt",
        "Model checkpoint (.pt) or model YAML.",
        ops=YOLO_OPERATIONS,
    ),
    _p(
        "data",
        "Basic",
        "path_file",
        "",
        "Path to dataset data.yaml (or dataset dir for classify).",
        ops=("train", "val", "export"),
    ),
    _p(
        "source",
        "Basic",
        "path_dir",
        "",
        "Image/video/folder/stream source for prediction.",
        ops=("predict",),
    ),
    _p(
        "format",
        "Basic",
        "choice",
        "onnx",
        "Target export format.",
        ops=("export",),
        choices=EXPORT_FORMATS,
    ),
    _p(
        "epochs",
        "Basic",
        "int",
        100,
        "Total training epochs.",
        ops=("train",),
        min_val=1,
        max_val=10000,
    ),
    _p(
        "imgsz",
        "Basic",
        "int",
        640,
        "Input image size (pixels).",
        ops=YOLO_OPERATIONS,
        min_val=32,
        max_val=4096,
        step=32,
    ),
    _p(
        "batch",
        "Basic",
        "int",
        16,
        "Batch size (-1 for AutoBatch).",
        ops=YOLO_OPERATIONS,
        min_val=-1,
        max_val=512,
    ),
    _p(
        "project",
        "Basic",
        "path_dir",
        "runs",
        "Parent output directory for runs.",
        ops=("train", "val", "predict"),
    ),
    _p("name", "Basic", "str", "exp", "Experiment run name.", ops=("train", "val", "predict")),
    _p(
        "exist_ok",
        "Basic",
        "bool",
        False,
        "Overwrite existing run directory.",
        ops=("train", "val", "predict"),
    ),
    # --- 2. Model and Dataset ---
    _p(
        "pretrained",
        "Model and Dataset",
        "bool",
        True,
        "Use pretrained weights when initializing model.",
        ops=("train",),
    ),
    _p(
        "single_cls",
        "Model and Dataset",
        "bool",
        False,
        "Treat all classes as a single class.",
        ops=("train", "val"),
    ),
    _p(
        "rect",
        "Model and Dataset",
        "bool",
        False,
        "Rectangular training/validation batching.",
        ops=("train", "val"),
    ),
    _p(
        "resume",
        "Model and Dataset",
        "bool",
        False,
        "Resume training from last checkpoint.",
        ops=("train",),
    ),
    _p(
        "fraction",
        "Model and Dataset",
        "float",
        1.0,
        "Fraction of dataset to train on.",
        ops=("train",),
        min_val=0.01,
        max_val=1.0,
        step=0.05,
    ),
    _p(
        "cache",
        "Model and Dataset",
        "choice",
        "False",
        "Cache images in RAM/disk (False, True, ram, disk).",
        ops=("train",),
        choices=("False", "True", "ram", "disk"),
    ),
    _p(
        "classes",
        "Model and Dataset",
        "str",
        "",
        "Comma-separated class IDs to filter predictions (e.g. '0,2').",
        ops=("predict",),
    ),
    _p(
        "split",
        "Model and Dataset",
        "choice",
        "val",
        "Dataset split for validation.",
        ops=("val",),
        choices=("val", "test", "train"),
    ),
    _p(
        "mask_ratio",
        "Model and Dataset",
        "int",
        4,
        "Mask downsample ratio.",
        ops=("train",),
        tasks=("segment",),
        min_val=1,
        max_val=16,
        advanced=True,
    ),
    _p(
        "overlap_mask",
        "Model and Dataset",
        "bool",
        True,
        "Merge overlapping masks into one tensor.",
        ops=("train",),
        tasks=("segment",),
        advanced=True,
    ),
    # --- 3. Optimisation ---
    _p(
        "optimizer",
        "Optimisation",
        "choice",
        "auto",
        "Optimizer choice.",
        ops=("train",),
        choices=("auto", "SGD", "Adam", "AdamW", "NAdam", "RAdam", "RMSProp"),
    ),
    _p(
        "lr0",
        "Optimisation",
        "float",
        0.01,
        "Initial learning rate.",
        ops=("train",),
        min_val=1e-6,
        max_val=1.0,
        step=0.001,
    ),
    _p(
        "lrf",
        "Optimisation",
        "float",
        0.01,
        "Final learning rate factor (lr0 * lrf).",
        ops=("train",),
        min_val=1e-5,
        max_val=1.0,
        step=0.005,
    ),
    _p(
        "momentum",
        "Optimisation",
        "float",
        0.937,
        "SGD momentum / Adam beta1.",
        ops=("train",),
        min_val=0.0,
        max_val=0.999,
        step=0.01,
    ),
    _p(
        "weight_decay",
        "Optimisation",
        "float",
        0.0005,
        "L2 weight decay.",
        ops=("train",),
        min_val=0.0,
        max_val=0.1,
        step=0.0001,
    ),
    _p(
        "warmup_epochs",
        "Optimisation",
        "float",
        3.0,
        "Warmup epochs.",
        ops=("train",),
        min_val=0.0,
        max_val=50.0,
        step=0.5,
    ),
    _p(
        "warmup_momentum",
        "Optimisation",
        "float",
        0.8,
        "Warmup initial momentum.",
        ops=("train",),
        min_val=0.0,
        max_val=0.99,
        step=0.05,
        advanced=True,
    ),
    _p(
        "warmup_bias_lr",
        "Optimisation",
        "float",
        0.1,
        "Warmup initial bias learning rate.",
        ops=("train",),
        min_val=0.0,
        max_val=1.0,
        step=0.01,
        advanced=True,
    ),
    _p(
        "box",
        "Optimisation",
        "float",
        7.5,
        "Box loss gain.",
        ops=("train",),
        tasks=("detect", "segment", "pose", "obb"),
        min_val=0.0,
        max_val=50.0,
        step=0.5,
    ),
    _p(
        "cls",
        "Optimisation",
        "float",
        0.5,
        "Classification loss gain.",
        ops=("train",),
        min_val=0.0,
        max_val=50.0,
        step=0.1,
    ),
    _p(
        "dfl",
        "Optimisation",
        "float",
        1.5,
        "Distribution Focal Loss gain.",
        ops=("train",),
        tasks=("detect", "segment", "pose", "obb"),
        min_val=0.0,
        max_val=20.0,
        step=0.1,
        advanced=True,
    ),
    _p(
        "pose",
        "Optimisation",
        "float",
        12.0,
        "Pose loss gain.",
        ops=("train",),
        tasks=("pose",),
        min_val=0.0,
        max_val=50.0,
        step=0.5,
    ),
    _p(
        "kobj",
        "Optimisation",
        "float",
        1.0,
        "Keypoint objectness loss gain.",
        ops=("train",),
        tasks=("pose",),
        min_val=0.0,
        max_val=20.0,
        step=0.1,
    ),
    _p(
        "angle",
        "Optimisation",
        "float",
        1.0,
        "OBB angle loss gain.",
        ops=("train",),
        tasks=("obb",),
        min_val=0.0,
        max_val=20.0,
        step=0.1,
    ),
    _p(
        "nbs",
        "Optimisation",
        "int",
        64,
        "Nominal batch size for loss scaling.",
        ops=("train",),
        min_val=1,
        max_val=512,
        advanced=True,
    ),
    _p(
        "dropout",
        "Optimisation",
        "float",
        0.0,
        "Dropout rate (classify).",
        ops=("train",),
        tasks=("classify",),
        min_val=0.0,
        max_val=0.9,
        step=0.05,
    ),
    _p(
        "cos_lr",
        "Optimisation",
        "bool",
        False,
        "Use cosine learning-rate scheduler.",
        ops=("train",),
    ),
    _p(
        "close_mosaic",
        "Optimisation",
        "int",
        10,
        "Disable mosaic in final N epochs.",
        ops=("train",),
        min_val=0,
        max_val=100,
    ),
    _p(
        "patience",
        "Optimisation",
        "int",
        100,
        "Early stopping patience (epochs).",
        ops=("train",),
        min_val=0,
        max_val=1000,
    ),
    _p(
        "time",
        "Optimisation",
        "opt_float",
        None,
        "Max training hours (None = unlimited).",
        ops=("train",),
        min_val=0.01,
        max_val=1000.0,
        step=0.5,
        advanced=True,
    ),
    # --- 4. Augmentation ---
    _p(
        "hsv_h",
        "Augmentation",
        "float",
        0.015,
        "HSV hue augmentation fraction.",
        ops=("train",),
        min_val=0.0,
        max_val=1.0,
        step=0.005,
    ),
    _p(
        "hsv_s",
        "Augmentation",
        "float",
        0.7,
        "HSV saturation augmentation fraction.",
        ops=("train",),
        min_val=0.0,
        max_val=1.0,
        step=0.05,
    ),
    _p(
        "hsv_v",
        "Augmentation",
        "float",
        0.4,
        "HSV value augmentation fraction.",
        ops=("train",),
        min_val=0.0,
        max_val=1.0,
        step=0.05,
    ),
    _p(
        "degrees",
        "Augmentation",
        "float",
        0.0,
        "Random rotation (+/- deg).",
        ops=("train",),
        min_val=0.0,
        max_val=180.0,
        step=1.0,
    ),
    _p(
        "translate",
        "Augmentation",
        "float",
        0.1,
        "Random translation fraction.",
        ops=("train",),
        min_val=0.0,
        max_val=1.0,
        step=0.05,
    ),
    _p(
        "scale",
        "Augmentation",
        "float",
        0.5,
        "Random scale gain.",
        ops=("train",),
        min_val=0.0,
        max_val=1.0,
        step=0.05,
    ),
    _p(
        "shear",
        "Augmentation",
        "float",
        0.0,
        "Random shear (+/- deg).",
        ops=("train",),
        min_val=0.0,
        max_val=45.0,
        step=1.0,
        advanced=True,
    ),
    _p(
        "perspective",
        "Augmentation",
        "float",
        0.0,
        "Perspective warp fraction.",
        ops=("train",),
        min_val=0.0,
        max_val=0.01,
        step=0.0005,
        advanced=True,
    ),
    _p(
        "flipud",
        "Augmentation",
        "float",
        0.0,
        "Vertical flip probability.",
        ops=("train",),
        min_val=0.0,
        max_val=1.0,
        step=0.05,
    ),
    _p(
        "fliplr",
        "Augmentation",
        "float",
        0.5,
        "Horizontal flip probability.",
        ops=("train",),
        min_val=0.0,
        max_val=1.0,
        step=0.05,
    ),
    _p(
        "bgr",
        "Augmentation",
        "float",
        0.0,
        "RGB->BGR channel swap probability.",
        ops=("train",),
        min_val=0.0,
        max_val=1.0,
        step=0.05,
        advanced=True,
    ),
    _p(
        "mosaic",
        "Augmentation",
        "float",
        1.0,
        "Mosaic augmentation probability.",
        ops=("train",),
        tasks=("detect", "segment", "pose", "obb"),
        min_val=0.0,
        max_val=1.0,
        step=0.05,
    ),
    _p(
        "mixup",
        "Augmentation",
        "float",
        0.0,
        "MixUp augmentation probability.",
        ops=("train",),
        min_val=0.0,
        max_val=1.0,
        step=0.05,
    ),
    _p(
        "cutmix",
        "Augmentation",
        "float",
        0.0,
        "CutMix augmentation probability.",
        ops=("train",),
        min_val=0.0,
        max_val=1.0,
        step=0.05,
        advanced=True,
    ),
    _p(
        "copy_paste",
        "Augmentation",
        "float",
        0.0,
        "Copy-Paste segmentation augmentation.",
        ops=("train",),
        tasks=("segment",),
        min_val=0.0,
        max_val=1.0,
        step=0.05,
    ),
    _p(
        "copy_paste_mode",
        "Augmentation",
        "choice",
        "flip",
        "Copy-Paste mode.",
        ops=("train",),
        tasks=("segment",),
        choices=("flip", "mixup"),
        advanced=True,
    ),
    _p(
        "auto_augment",
        "Augmentation",
        "choice",
        "randaugment",
        "AutoAugment policy (classify).",
        ops=("train",),
        tasks=("classify",),
        choices=("randaugment", "autoaugment", "augmix", "None"),
    ),
    _p(
        "erasing",
        "Augmentation",
        "float",
        0.4,
        "Random erasing probability.",
        ops=("train",),
        tasks=("classify",),
        min_val=0.0,
        max_val=0.9,
        step=0.05,
    ),
    # --- 5. Validation ---
    _p("val", "Validation", "bool", True, "Run validation during training.", ops=("train",)),
    _p(
        "conf",
        "Validation",
        "opt_float",
        None,
        "Confidence threshold (None = Ultralytics default).",
        ops=("val", "predict"),
        min_val=0.001,
        max_val=0.99,
        step=0.05,
    ),
    _p(
        "iou",
        "Validation",
        "float",
        0.7,
        "NMS IoU threshold.",
        ops=("val", "predict"),
        min_val=0.05,
        max_val=0.99,
        step=0.05,
    ),
    _p(
        "max_det",
        "Validation",
        "int",
        300,
        "Maximum detections per image.",
        ops=("val", "predict"),
        min_val=1,
        max_val=3000,
    ),
    _p(
        "plots",
        "Validation",
        "bool",
        True,
        "Save confusion matrix & PR curve plots.",
        ops=("train", "val"),
    ),
    _p(
        "save_json", "Validation", "bool", False, "Save COCO-format JSON predictions.", ops=("val",)
    ),
    # --- 6. Hardware and Runtime ---
    _p(
        "device",
        "Hardware and Runtime",
        "str",
        "0",
        "Device ('0', '0,1', 'cpu', 'mps').",
        ops=YOLO_OPERATIONS,
    ),
    _p(
        "workers",
        "Hardware and Runtime",
        "int",
        8,
        "DataLoader worker threads.",
        ops=("train", "val"),
        min_val=0,
        max_val=64,
    ),
    _p(
        "amp",
        "Hardware and Runtime",
        "bool",
        True,
        "Enable Automatic Mixed Precision (AMP).",
        ops=("train",),
    ),
    _p(
        "half",
        "Hardware and Runtime",
        "bool",
        False,
        "FP16 half-precision inference/export.",
        ops=("val", "predict", "export"),
    ),
    _p(
        "seed",
        "Hardware and Runtime",
        "int",
        0,
        "Global random seed.",
        ops=("train",),
        min_val=0,
        max_val=999999,
    ),
    _p(
        "deterministic",
        "Hardware and Runtime",
        "bool",
        True,
        "Deterministic cuDNN operations.",
        ops=("train",),
        advanced=True,
    ),
    _p(
        "compile",
        "Hardware and Runtime",
        "bool",
        False,
        "Use torch.compile() if supported.",
        ops=("train",),
        advanced=True,
    ),
    _p(
        "profile",
        "Hardware and Runtime",
        "bool",
        False,
        "Profile ONNX/TensorRT speeds during train.",
        ops=("train",),
        advanced=True,
    ),
    _p(
        "workspace",
        "Hardware and Runtime",
        "opt_float",
        None,
        "TensorRT workspace size (GiB).",
        ops=("export",),
        min_val=0.5,
        max_val=64.0,
        step=0.5,
        advanced=True,
    ),
    # --- 7. Advanced ---
    _p(
        "freeze",
        "Advanced",
        "opt_int",
        None,
        "Freeze first N layers during training.",
        ops=("train",),
        min_val=0,
        max_val=100,
        advanced=True,
    ),
    _p(
        "multi_scale",
        "Advanced",
        "float",
        0.0,
        "Multi-scale training jitter factor.",
        ops=("train",),
        min_val=0.0,
        max_val=0.5,
        step=0.05,
        advanced=True,
    ),
    _p(
        "augment",
        "Advanced",
        "bool",
        False,
        "Test-time augmentation (TTA).",
        ops=("val", "predict"),
        advanced=True,
    ),
    _p(
        "agnostic_nms",
        "Advanced",
        "bool",
        False,
        "Class-agnostic NMS.",
        ops=("val", "predict"),
        advanced=True,
    ),
    _p(
        "retina_masks",
        "Advanced",
        "bool",
        False,
        "Return high-resolution masks.",
        ops=("val", "predict"),
        tasks=("segment",),
        advanced=True,
    ),
    _p(
        "vid_stride",
        "Advanced",
        "int",
        1,
        "Video frame-rate stride.",
        ops=("predict",),
        min_val=1,
        max_val=60,
        advanced=True,
    ),
    _p(
        "stream_buffer",
        "Advanced",
        "bool",
        False,
        "Buffer video stream frames.",
        ops=("predict",),
        advanced=True,
    ),
    _p(
        "visualize",
        "Advanced",
        "bool",
        False,
        "Visualize model feature maps.",
        ops=("predict",),
        advanced=True,
    ),
    _p(
        "line_width",
        "Advanced",
        "opt_int",
        None,
        "Bounding box line width (px).",
        ops=("predict",),
        min_val=1,
        max_val=20,
        advanced=True,
    ),
    _p(
        "save",
        "Advanced",
        "bool",
        True,
        "Save checkpoints or predicted outputs.",
        ops=("train", "predict"),
        advanced=True,
    ),
    _p(
        "save_period",
        "Advanced",
        "int",
        -1,
        "Save checkpoint every N epochs (-1 = disabled).",
        ops=("train",),
        min_val=-1,
        max_val=500,
        advanced=True,
    ),
    _p(
        "save_txt",
        "Advanced",
        "bool",
        False,
        "Save predicted labels as .txt.",
        ops=("predict",),
        advanced=True,
    ),
    _p(
        "save_conf",
        "Advanced",
        "bool",
        False,
        "Include confidence scores in saved .txt.",
        ops=("predict",),
        advanced=True,
    ),
    _p(
        "save_crop",
        "Advanced",
        "bool",
        False,
        "Save cropped prediction images.",
        ops=("predict",),
        advanced=True,
    ),
    _p(
        "show_labels",
        "Advanced",
        "bool",
        True,
        "Draw class labels on predictions.",
        ops=("predict",),
        advanced=True,
    ),
    _p(
        "show_conf",
        "Advanced",
        "bool",
        True,
        "Draw confidence scores on predictions.",
        ops=("predict",),
        advanced=True,
    ),
    _p(
        "show_boxes",
        "Advanced",
        "bool",
        True,
        "Draw bounding boxes on predictions.",
        ops=("predict",),
        advanced=True,
    ),
    _p(
        "tracker",
        "Advanced",
        "str",
        "botsort.yaml",
        "Tracker config YAML.",
        ops=("predict",),
        advanced=True,
    ),
    # --- 8. Export/Deployment ---
    _p(
        "int8",
        "Export/Deployment",
        "bool",
        False,
        "INT8 quantization (TFLite/OpenVINO/TensorRT).",
        ops=("export",),
    ),
    _p(
        "dynamic",
        "Export/Deployment",
        "bool",
        False,
        "Dynamic axes for ONNX/TensorRT export.",
        ops=("export",),
    ),
    _p("simplify", "Export/Deployment", "bool", True, "Simplify ONNX graph.", ops=("export",)),
    _p(
        "opset",
        "Export/Deployment",
        "opt_int",
        None,
        "ONNX opset version.",
        ops=("export",),
        min_val=9,
        max_val=22,
        advanced=True,
    ),
    _p(
        "nms",
        "Export/Deployment",
        "bool",
        False,
        "Attach NMS into exported graph.",
        ops=("export",),
    ),
    _p(
        "optimize",
        "Export/Deployment",
        "bool",
        False,
        "Optimize TorchScript for mobile.",
        ops=("export",),
    ),
    _p(
        "keras",
        "Export/Deployment",
        "bool",
        False,
        "Enable Keras SavedModel export.",
        ops=("export",),
        advanced=True,
    ),
    _p(
        "dnn",
        "Export/Deployment",
        "bool",
        False,
        "Use OpenCV DNN backend for ONNX.",
        ops=("val", "predict"),
        advanced=True,
    ),
)

SPECS_BY_NAME: dict[str, YoloParamSpec] = {s.name: s for s in YOLO_PARAM_SPECS}


@dataclass(slots=True)
class YoloOperationConfig:
    operation: str = "train"
    task: str = "detect"
    values: dict[str, Any] = field(default_factory=dict)
    ultralytics_version: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "operation": self.operation,
            "task": self.task,
            "ultralytics_version": self.ultralytics_version,
            "values": copy.deepcopy(self.values),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> YoloOperationConfig:
        if not isinstance(data, dict):
            raise ValueError("YOLO config root must be a mapping")
        op = str(data.get("operation", "train"))
        task = str(data.get("task", "detect"))
        if op not in YOLO_OPERATIONS:
            raise ValueError(f"Unsupported YOLO operation {op!r}")
        if task not in YOLO_TASKS:
            raise ValueError(f"Unsupported YOLO task {task!r}")
        raw_vals = data.get("values", {})
        if not isinstance(raw_vals, dict):
            raise ValueError("YOLO config 'values' must be a mapping")
        return cls(
            operation=op,
            task=task,
            values=copy.deepcopy(raw_vals),
            ultralytics_version=data.get("ultralytics_version"),
        )


def specs_for(
    operation: str,
    task: str,
    *,
    include_advanced: bool = True,
    installed_defaults: dict[str, Any] | None = None,
) -> list[YoloParamSpec]:
    """Return specs applicable to (operation, task), filtering out keys absent in installed API."""
    out: list[YoloParamSpec] = []
    for spec in YOLO_PARAM_SPECS:
        if operation not in spec.operations or task not in spec.tasks:
            continue
        if not include_advanced and spec.advanced:
            continue
        if installed_defaults is not None and spec.name not in installed_defaults:
            continue
        out.append(spec)
    return out


def default_values_for(
    operation: str,
    task: str,
    *,
    installed_defaults: dict[str, Any] | None = None,
) -> dict[str, Any]:
    defaults: dict[str, Any] = {}
    for spec in specs_for(
        operation, task, include_advanced=True, installed_defaults=installed_defaults
    ):
        if installed_defaults is not None and spec.name in installed_defaults:
            val = installed_defaults[spec.name]
            if spec.kind == "choice" and isinstance(val, bool):
                val = str(val)
            defaults[spec.name] = val
        else:
            defaults[spec.name] = spec.default
    return defaults


def _coerce_param_value(spec: YoloParamSpec | None, val: Any) -> Any:
    if spec is None:
        return val
    if spec.name == "classes" and isinstance(val, str):
        parts = [p.strip() for p in val.split(",") if p.strip()]
        return [int(p) for p in parts] if parts else None
    if spec.name == "cache" and isinstance(val, str):
        if val == "True":
            return True
        if val == "False":
            return False
    if spec.name == "auto_augment" and val == "None":
        return None
    return val


def build_effective_args(
    cfg: YoloOperationConfig,
    *,
    installed_defaults: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], list[str]]:
    """Compute final Ultralytics kwargs and explicitly report unsupported keys."""
    applicable = {s.name: s for s in specs_for(cfg.operation, cfg.task, include_advanced=True)}
    effective: dict[str, Any] = {}
    unsupported: list[str] = []

    for key, raw_val in cfg.values.items():
        if installed_defaults is not None and key not in installed_defaults:
            unsupported.append(f"{key} (not supported in installed Ultralytics version)")
            continue
        if key not in applicable:
            unsupported.append(f"{key} (not applicable to {cfg.operation}/{cfg.task})")
            continue
        val = _coerce_param_value(applicable.get(key), raw_val)
        if val == "" and key in ("data", "source", "classes"):
            val = None
        effective[key] = val

    return effective, unsupported


def build_ultralytics_op_command(
    python_exe: str,
    cfg: YoloOperationConfig,
    *,
    installed_defaults: dict[str, Any] | None = None,
) -> tuple[list[str], list[str]]:
    """Build subprocess argv for train/val/predict/export and return unsupported keys."""
    effective, unsupported = build_effective_args(cfg, installed_defaults=installed_defaults)
    model_path = effective.pop("model", None) or "yolo11n.pt"
    call_kwargs = {k: v for k, v in effective.items() if v is not None}

    if cfg.operation == "train" and not call_kwargs.get("data"):
        raise ValueError("Training requires a valid 'data' (data.yaml) path.")
    if cfg.operation == "val" and not call_kwargs.get("data"):
        raise ValueError("Validation requires a valid 'data' (data.yaml) path.")
    if cfg.operation == "predict" and not call_kwargs.get("source"):
        raise ValueError("Prediction requires a valid 'source' image/folder/video path.")

    method = cfg.operation
    snippet = (
        "from ultralytics import YOLO; "
        f"m = YOLO({model_path!r}, task={cfg.task!r}); "
        f"res = m.{method}(**{call_kwargs!r}); "
        f"print('ULTRALYTICS_{method.upper()}_DONE', type(res).__name__)"
    )
    return [python_exe, "-c", snippet], unsupported


def save_yolo_config(cfg: YoloOperationConfig, path: str | Path) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    payload = cfg.to_dict()
    if p.suffix.lower() in (".yaml", ".yml"):
        tmp.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
    else:
        tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, p)
    return p


def load_yolo_config(path: str | Path) -> YoloOperationConfig:
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Config file not found: {p}")
    text = p.read_text(encoding="utf-8")
    data = yaml.safe_load(text) if p.suffix.lower() in (".yaml", ".yml") else json.loads(text)
    return YoloOperationConfig.from_dict(data)


def diff_yolo_configs(
    cfg_a: YoloOperationConfig, cfg_b: YoloOperationConfig
) -> dict[str, tuple[Any, Any]]:
    """Return differences between two YoloOperationConfig objects."""
    diffs: dict[str, tuple[Any, Any]] = {}
    if cfg_a.operation != cfg_b.operation:
        diffs["operation"] = (cfg_a.operation, cfg_b.operation)
    if cfg_a.task != cfg_b.task:
        diffs["task"] = (cfg_a.task, cfg_b.task)
    all_keys = sorted(set(cfg_a.values) | set(cfg_b.values))
    for k in all_keys:
        va = cfg_a.values.get(k)
        vb = cfg_b.values.get(k)
        if va != vb:
            diffs[k] = (va, vb)
    return diffs

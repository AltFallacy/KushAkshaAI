# SPDX-License-Identifier: Apache-2.0

"""Safe YOLO data.yaml reading and writing."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml

from ..core.types import ClassSchema


def load_data_yaml(path: str | Path) -> dict[str, Any]:
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"data.yaml not found: {p}")
    data = yaml.safe_load(p.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Expected YAML mapping in {p}")
    return data


def save_data_yaml(
    path: str | Path,
    *,
    schema: ClassSchema,
    train_path: str = "train/images",
    val_path: str = "valid/images",
    test_path: str | None = None,
    root_path: str | None = None,
) -> Path:
    payload: dict[str, Any] = {}
    if root_path:
        payload["path"] = root_path
    payload["train"] = train_path
    payload["val"] = val_path
    if test_path:
        payload["test"] = test_path
    names = schema.to_yolo_names()
    payload["nc"] = len(names)
    payload["names"] = names

    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
    os.replace(tmp, p)
    return p

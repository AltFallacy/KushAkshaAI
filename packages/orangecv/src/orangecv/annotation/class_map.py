# SPDX-License-Identifier: Apache-2.0

"""Configurable class schema & taxonomy mapping persistence (YAML/JSON)."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import yaml

from ..core.types import ClassSchema, TaxonomyMap


def load_class_schema_from_yaml(
    yaml_path: str | Path,
    *,
    schema_name: str | None = None,
) -> ClassSchema:
    """Import a ClassSchema from a YOLO data.yaml (supports both dict and list `names`)."""
    p = Path(yaml_path)
    if not p.is_file():
        raise FileNotFoundError(f"YAML file not found: {p}")
    data = yaml.safe_load(p.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or "names" not in data:
        raise ValueError(f"Invalid YOLO YAML {p}: missing 'names' key")
    return ClassSchema.from_yolo_names(data["names"], schema_name=schema_name or p.parent.name)


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)
    return path


def save_class_schema(schema: ClassSchema, path: str | Path) -> Path:
    """Persist a ClassSchema (with custom IDs and colors) as JSON."""
    return _write_json_atomic(Path(path), schema.to_dict())


def load_class_schema(path: str | Path) -> ClassSchema:
    p = Path(path)
    data = json.loads(p.read_text(encoding="utf-8"))
    return ClassSchema.from_dict(data)


def save_taxonomy_map(mapping: TaxonomyMap, path: str | Path) -> Path:
    """Persist an import/export TaxonomyMap as JSON."""
    return _write_json_atomic(Path(path), mapping.to_dict())


def load_taxonomy_map(path: str | Path) -> TaxonomyMap:
    p = Path(path)
    data = json.loads(p.read_text(encoding="utf-8"))
    return TaxonomyMap.from_dict(data)

# SPDX-License-Identifier: Apache-2.0

"""Parsers for real training framework logs (Ultralytics results.csv & JSONL)."""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from pathlib import Path


@dataclass(slots=True)
class TrainingMetricPoint:
    epoch: int
    train_loss: float | None = None
    val_loss: float | None = None
    precision: float | None = None
    recall: float | None = None
    map50: float | None = None
    map50_95: float | None = None
    learning_rate: float | None = None
    elapsed_seconds: float | None = None


def _opt_float(row: dict[str, str], *keys: str) -> float | None:
    for k in keys:
        if k in row and row[k] != "":
            try:
                return float(row[k])
            except ValueError:
                continue
    return None


def parse_ultralytics_results_csv(csv_path: str | Path) -> list[TrainingMetricPoint]:
    """Parse Ultralytics `results.csv` into real TrainingMetricPoint records."""
    p = Path(csv_path)
    if not p.is_file():
        return []
    points: list[TrainingMetricPoint] = []
    with p.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for raw_row in reader:
            row = {
                k.strip(): v.strip() for k, v in raw_row.items() if k is not None and v is not None
            }
            if "epoch" not in row:
                continue
            try:
                epoch = int(float(row["epoch"]))
            except ValueError:
                continue
            train_box = _opt_float(row, "train/box_loss", "train/loss")
            train_cls = _opt_float(row, "train/cls_loss")
            train_loss = (
                (train_box or 0.0) + (train_cls or 0.0)
                if (train_box is not None or train_cls is not None)
                else None
            )
            val_box = _opt_float(row, "val/box_loss", "val/loss")
            val_cls = _opt_float(row, "val/cls_loss")
            val_loss = (
                (val_box or 0.0) + (val_cls or 0.0)
                if (val_box is not None or val_cls is not None)
                else None
            )
            points.append(
                TrainingMetricPoint(
                    epoch=epoch,
                    train_loss=train_loss,
                    val_loss=val_loss,
                    precision=_opt_float(row, "metrics/precision(B)", "precision"),
                    recall=_opt_float(row, "metrics/recall(B)", "recall"),
                    map50=_opt_float(row, "metrics/mAP50(B)", "map50"),
                    map50_95=_opt_float(row, "metrics/mAP50-95(B)", "map50_95"),
                    learning_rate=_opt_float(row, "lr/pg0", "lr"),
                    elapsed_seconds=_opt_float(row, "time"),
                )
            )
    return points


def parse_jsonl_metrics(jsonl_path: str | Path) -> list[TrainingMetricPoint]:
    """Parse line-delimited JSON metrics emitted by custom PyTorch training scripts."""
    p = Path(jsonl_path)
    if not p.is_file():
        return []
    points: list[TrainingMetricPoint] = []
    for line in p.read_text(encoding="utf-8").splitlines():
        text = line.strip()
        if not text:
            continue
        try:
            obj = json.loads(text)
        except json.JSONDecodeError:
            continue
        if not isinstance(obj, dict) or "epoch" not in obj:
            continue
        points.append(
            TrainingMetricPoint(
                epoch=int(obj["epoch"]),
                train_loss=float(obj["train_loss"]) if "train_loss" in obj else None,
                val_loss=float(obj["val_loss"]) if "val_loss" in obj else None,
                precision=float(obj["precision"]) if "precision" in obj else None,
                recall=float(obj["recall"]) if "recall" in obj else None,
                map50=float(obj["map50"]) if "map50" in obj else None,
                map50_95=float(obj["map50_95"]) if "map50_95" in obj else None,
                learning_rate=float(obj["learning_rate"]) if "learning_rate" in obj else None,
                elapsed_seconds=float(obj["elapsed_seconds"]) if "elapsed_seconds" in obj else None,
            )
        )
    return points

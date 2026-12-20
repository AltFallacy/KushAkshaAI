# SPDX-License-Identifier: Apache-2.0

"""JSON and CSV export with built-in csv fallback when pandas is not installed."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any


def _try_import_pandas() -> Any:
    try:
        import pandas as pd

        return pd
    except ImportError:
        return None


def _to_row_list(data: Any) -> list[dict[str, Any]]:
    if isinstance(data, list):
        return [dict(r) if isinstance(r, dict) else {"value": r} for r in data]
    if isinstance(data, dict):
        rows: list[dict[str, Any]] = []
        for k, v in data.items():
            if isinstance(v, dict):
                rows.append({"key": k, **v})
            else:
                rows.append({"key": k, "value": v})
        return rows
    return [{"value": data}]


def _write_csv_fallback(filepath: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        filepath.write_text("", encoding="utf-8")
        return
    fieldnames = list(dict.fromkeys(k for row in rows for k in row))
    flat_rows = [
        {k: str(v) if isinstance(v, (list, dict)) else v for k, v in row.items()} for row in rows
    ]
    with filepath.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(flat_rows)


def export_results(
    output_dir: str | Path,
    *,
    overall: dict[str, Any],
    per_video: dict[str, Any],
    per_class: dict[str, Any],
    temporal: list[dict[str, Any]],
    failure_events: list[dict[str, Any]],
) -> Path:
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    pd = _try_import_pandas()

    def _save(name: str, data: Any) -> None:
        (out / f"{name}.json").write_text(
            json.dumps(data, indent=2, default=str) + "\n", encoding="utf-8"
        )
        csv_path = out / f"{name}.csv"
        rows = _to_row_list(data)
        if pd is not None and rows:
            try:
                pd.DataFrame(rows).to_csv(csv_path, index=False)
                return
            except Exception:
                pass
        _write_csv_fallback(csv_path, rows)

    _save("metrics_overall", overall)
    _save("metrics_per_video", per_video)
    _save("metrics_per_class", per_class)
    _save("temporal_metrics", temporal)
    _save("failure_summary", failure_events)
    return out

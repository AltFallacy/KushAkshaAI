# SPDX-License-Identifier: Apache-2.0

"""Timecode formatting and parsing helpers (ported from Main.py & practice.py)."""

from __future__ import annotations


def format_timestamp(ms: float) -> str:
    """Format milliseconds as MM:SS."""
    total_seconds = max(0, int(ms / 1000.0))
    mins = total_seconds // 60
    secs = total_seconds % 60
    return f"{mins:02d}:{secs:02d}"


def parse_time_to_seconds(time_str: str) -> float | None:
    """Parse seconds, MM:SS, or HH:MM:SS strings into total seconds."""
    try:
        cleaned = time_str.replace(";", ":").strip()
        if not cleaned:
            return None
        parts = cleaned.split(":")
        if len(parts) == 1:
            return float(parts[0])
        if len(parts) == 2:
            return int(parts[0]) * 60 + float(parts[1])
        if len(parts) == 3:
            return int(parts[0]) * 3600 + int(parts[1]) * 60 + float(parts[2])
    except (ValueError, TypeError):
        return None
    return None

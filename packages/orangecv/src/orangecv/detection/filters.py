# SPDX-License-Identifier: Apache-2.0

"""Configurable detection filtering (migrated from detection_core.py)."""

from __future__ import annotations

from ..core.config import FilterConfig


def is_valid_detection(
    class_id: int,
    conf: float,
    width: float,
    height: float,
    *,
    filter_config: FilterConfig | None = None,
) -> bool:
    """Validate a single detection against optional configurable FilterConfig rules."""
    cfg = filter_config if filter_config is not None else FilterConfig()
    if conf < cfg.min_conf_for(class_id):
        return False

    rule = cfg.class_rules.get(class_id)
    if rule is None:
        return True

    if rule.min_height_px is not None and height < rule.min_height_px:
        return False
    if rule.min_width_px is not None and width < rule.min_width_px:
        return False
    if rule.min_size_px is not None and min(width, height) < rule.min_size_px:
        return False

    ar = (width / height) if height > 0 else 0.0
    if rule.min_aspect_ratio is not None and ar < rule.min_aspect_ratio:
        return False
    return not (rule.max_aspect_ratio is not None and ar > rule.max_aspect_ratio)

# SPDX-License-Identifier: Apache-2.0

"""Configurable detection filtering and validation presets (taxonomy-independent)."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(slots=True)
class ClassFilterRule:
    """Optional per-class geometry & confidence filter rule."""

    min_conf: float = 0.25
    min_height_px: float | None = None
    min_width_px: float | None = None
    min_size_px: float | None = None
    min_aspect_ratio: float | None = None  # w / h
    max_aspect_ratio: float | None = None  # w / h


@dataclass(slots=True)
class FilterConfig:
    """Configurable post-processing filter rules (no hardcoded project taxonomy)."""

    default_min_conf: float = 0.40
    class_rules: dict[int, ClassFilterRule] = field(default_factory=dict)

    def min_conf_for(self, class_id: int) -> float:
        rule = self.class_rules.get(class_id)
        return rule.min_conf if rule is not None else self.default_min_conf

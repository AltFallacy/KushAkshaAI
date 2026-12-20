# SPDX-License-Identifier: Apache-2.0

"""Dataset management utilities (zero deep learning dependencies)."""

from .ops import (
    DatasetOpResult,
    coco_json_to_yolo,
    conditional_sample_copy,
    contains_class,
    copy_images_and_labels,
    create_dataset_structure,
    filter_dataset,
    find_duplicate_images,
    merge_datasets,
    move_images_and_labels,
    remap_dataset_classes,
    remove_images_and_labels,
    reorganize_dataset_split,
    yolo_to_coco_json,
)
from .validator import DatasetHealthReport, validate_dataset
from .yaml_io import load_data_yaml, save_data_yaml

__all__ = [
    "DatasetHealthReport",
    "DatasetOpResult",
    "coco_json_to_yolo",
    "conditional_sample_copy",
    "contains_class",
    "copy_images_and_labels",
    "create_dataset_structure",
    "filter_dataset",
    "find_duplicate_images",
    "load_data_yaml",
    "merge_datasets",
    "move_images_and_labels",
    "remap_dataset_classes",
    "remove_images_and_labels",
    "reorganize_dataset_split",
    "save_data_yaml",
    "validate_dataset",
    "yolo_to_coco_json",
]

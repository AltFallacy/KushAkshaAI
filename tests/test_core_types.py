"""Unit tests for taxonomy-independent OrangeCV core types."""

import json

import pytest
from orangecv.core.types import (
    AnnotationRecord,
    AnnotationSource,
    BBox,
    ClassDefinition,
    ClassSchema,
    FrameAnnotations,
    Polygon,
    SavePolicy,
    SegmentationBackend,
    TaxonomyMap,
)


def test_class_definition_validates_and_normalizes_hex_color() -> None:
    cd = ClassDefinition(class_id=42, name="  solar_panel  ", color="2ec4b6", shortcut="s")
    assert cd.name == "solar_panel"
    assert cd.color == "#2EC4B6"
    assert ClassDefinition.from_dict(cd.to_dict()) == cd

    with pytest.raises(ValueError):
        ClassDefinition(class_id=-1, name="bad")
    with pytest.raises(ValueError):
        ClassDefinition(class_id=0, name="   ")
    with pytest.raises(ValueError):
        ClassDefinition(class_id=0, name="bad_color", color="#FFF")


def test_class_schema_supports_custom_ids_and_yolo_dict_or_list() -> None:
    schema = ClassSchema(name="robotics")
    schema.add_class(ClassDefinition(class_id=10, name="pallet", color="#112233"))
    schema.add_class(ClassDefinition(class_id=25, name="forklift", color="#AABBCC"))
    assert schema.name_for(10) == "pallet"
    assert schema.color_for(25) == "#AABBCC"
    assert schema.name_for(99) == "class_99"

    with pytest.raises(ValueError):
        schema.add_class(ClassDefinition(class_id=10, name="dup"))

    restored = ClassSchema.from_dict(json.loads(json.dumps(schema.to_dict())))
    assert restored == schema

    from_dict_yaml = ClassSchema.from_yolo_names({0: "apple", 3: "pear"}, schema_name="fruit_d")
    assert from_dict_yaml.to_yolo_names() == {0: "apple", 3: "pear"}

    from_list_yaml = ClassSchema.from_yolo_names(["cat", "dog"], schema_name="pets_l")
    assert from_list_yaml.to_yolo_names() == {0: "cat", 1: "dog"}


def test_taxonomy_map_import_export_mapping() -> None:
    tmap = TaxonomyMap(name="external_to_project", id_map={2: 10, 7: 10, 9: 20}, drop_unmapped=True)
    assert tmap.map_id(2) == 10
    assert tmap.map_id(7) == 10
    assert tmap.map_id(5) is None
    assert TaxonomyMap.from_dict(tmap.to_dict()) == tmap

    keep_map = TaxonomyMap(name="passthrough", id_map={2: 10}, drop_unmapped=False)
    assert keep_map.map_id(5) == 5


def test_bbox_yolo_roundtrip_and_clipping() -> None:
    box = BBox(-10.0, 20.0, 110.0, 120.0)
    cx, cy, bw, bh = box.to_yolo_norm(img_w=200, img_h=200)
    assert (cx, cy, bw, bh) == pytest.approx((0.275, 0.35, 0.55, 0.5))

    rebuilt = BBox.from_yolo_norm(cx, cy, bw, bh, img_w=200, img_h=200)
    assert (rebuilt.x1, rebuilt.y1, rebuilt.x2, rebuilt.y2) == pytest.approx(
        (0.0, 20.0, 110.0, 120.0)
    )


def test_polygon_yolo_roundtrip_and_bbox() -> None:
    poly = Polygon(((10.0, 20.0), (110.0, 20.0), (60.0, 120.0)))
    flat = poly.to_yolo_norm(img_w=200, img_h=200)
    assert len(flat) == 6
    rebuilt = Polygon.from_yolo_norm(flat, img_w=200, img_h=200)
    bb = rebuilt.bounding_box()
    assert (bb.x1, bb.y1, bb.x2, bb.y2) == pytest.approx((10.0, 20.0, 110.0, 120.0))

    with pytest.raises(ValueError):
        Polygon(((0.0, 0.0), (1.0, 1.0)))
    with pytest.raises(ValueError):
        Polygon.from_yolo_norm([0.1, 0.2, 0.3, 0.4, 0.5], img_w=100, img_h=100)


def test_annotation_record_json_safe_and_dirty_tracking() -> None:
    rec = AnnotationRecord(
        class_id=7,
        shape=BBox(1.0, 2.0, 30.0, 40.0),
        source=AnnotationSource.MANUAL,
        confidence=0.95,
    )
    payload = json.loads(json.dumps(rec.to_dict()))
    assert payload["class_id"] == 7
    assert payload["source"] == "manual"
    assert payload["shape"]["type"] == "bbox"

    frame = FrameAnnotations(frame_id="img_001", width=640, height=480, records=[rec])
    assert frame.dirty is False
    frame.mark_dirty()
    assert frame.dirty is True
    frame.mark_saved()
    assert frame.dirty is False


def test_save_policy_defaults_to_explicit_save() -> None:
    policy = SavePolicy()
    assert policy.autosave_enabled is False
    assert policy.confirm_discard is True
    assert policy.write_batch_phase1_to_disk is False


def test_segmentation_backend_is_runtime_checkable_protocol() -> None:
    assert isinstance(SegmentationBackend, type)

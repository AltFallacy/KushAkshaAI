# SPDX-License-Identifier: Apache-2.0

"""QGraphicsScene managing the native-resolution image pixmap and annotation items."""

from __future__ import annotations

import numpy as np
from orangecv.core.color import bgr_to_rgb
from orangecv.core.types import AnnotationRecord, BBox, ClassSchema, Polygon
from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QBrush, QColor, QImage, QPen, QPixmap, QPolygonF
from PySide6.QtWidgets import (
    QGraphicsLineItem,
    QGraphicsPixmapItem,
    QGraphicsPolygonItem,
    QGraphicsRectItem,
    QGraphicsScene,
)

from .items import BBoxItem, GeometryCommitFn, PolygonItem

AnnotationGraphicItem = BBoxItem | PolygonItem


def bgr_array_to_pixmap(frame_bgr: np.ndarray) -> QPixmap:
    """Convert an OpenCV BGR uint8 image into a QPixmap cleanly."""
    rgb = np.ascontiguousarray(bgr_to_rgb(frame_bgr))
    h, w, ch = rgb.shape
    qimg = QImage(rgb.data, w, h, ch * w, QImage.Format.Format_RGB888)
    # copy() detaches from numpy buffer so QPixmap never references freed memory
    return QPixmap.fromImage(qimg.copy())


class AnnotationScene(QGraphicsScene):
    """Scene holding one image in pixel coords (0..W, 0..H) and editable annotations."""

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setBackgroundBrush(QBrush(QColor("#0F1115")))
        self._pixmap_item = QGraphicsPixmapItem()
        self._pixmap_item.setZValue(0)
        self.addItem(self._pixmap_item)

        self.image_width = 0
        self.image_height = 0
        self._items: dict[str, AnnotationGraphicItem] = {}

        # Crosshair overlay (non-interactive)
        cross_pen = QPen(QColor(255, 255, 255, 145), 1.0, Qt.PenStyle.DashLine)
        cross_pen.setCosmetic(True)
        self._cross_h = QGraphicsLineItem()
        self._cross_v = QGraphicsLineItem()
        for ln in (self._cross_h, self._cross_v):
            ln.setPen(cross_pen)
            ln.setZValue(30)
            ln.setVisible(False)
            self.addItem(ln)

        # Rubber-band preview rect for BBox drawing
        rb_pen = QPen(QColor("#FF6B1A"), 2.0, Qt.PenStyle.DashLine)
        rb_pen.setCosmetic(True)
        self._rubber_band = QGraphicsRectItem()
        self._rubber_band.setPen(rb_pen)
        self._rubber_band.setBrush(QBrush(QColor(255, 107, 26, 35)))
        self._rubber_band.setZValue(25)
        self._rubber_band.setVisible(False)
        self.addItem(self._rubber_band)

        # Draft polygon preview
        self._draft_poly = QGraphicsPolygonItem()
        self._draft_poly.setZValue(25)
        self._draft_poly.setVisible(False)
        self.addItem(self._draft_poly)

    def set_image(self, frame_bgr: np.ndarray) -> None:
        pixmap = bgr_array_to_pixmap(frame_bgr)
        self._pixmap_item.setPixmap(pixmap)
        self.image_width = pixmap.width()
        self.image_height = pixmap.height()
        self.setSceneRect(QRectF(0, 0, self.image_width, self.image_height))

    def clear_image(self) -> None:
        self.clear_annotations()
        self._pixmap_item.setPixmap(QPixmap())
        self.image_width = 0
        self.image_height = 0
        self.setSceneRect(QRectF())

    def clear_annotations(self) -> None:
        for item in self._items.values():
            self.removeItem(item)
        self._items.clear()

    def sync_records(
        self,
        records: list[AnnotationRecord],
        schema: ClassSchema,
        *,
        show_labels: bool = True,
        editable: bool = True,
        on_geometry_commit: GeometryCommitFn | None = None,
    ) -> None:
        selected_ids = {rid for rid, it in self._items.items() if it.isSelected()}
        self.clear_annotations()
        for rec in records:
            label = schema.name_for(rec.class_id)
            color = schema.color_for(rec.class_id)
            item: AnnotationGraphicItem
            if isinstance(rec.shape, BBox):
                item = BBoxItem(
                    rec,
                    label=label,
                    color_hex=color,
                    img_w=self.image_width,
                    img_h=self.image_height,
                    show_label=show_labels,
                    on_geometry_commit=on_geometry_commit,
                )
            elif isinstance(rec.shape, Polygon):
                item = PolygonItem(
                    rec,
                    label=label,
                    color_hex=color,
                    img_w=self.image_width,
                    img_h=self.image_height,
                    show_label=show_labels,
                    on_geometry_commit=on_geometry_commit,
                )
            else:
                continue
            item.set_editable(editable)
            if rec.record_id in selected_ids and editable:
                item.setSelected(True)
            self._items[rec.record_id] = item
            self.addItem(item)

    def set_items_editable(self, editable: bool) -> None:
        for item in self._items.values():
            item.set_editable(editable)

    def item_for_record(self, record_id: str) -> AnnotationGraphicItem | None:
        return self._items.get(record_id)

    def selected_record_ids(self) -> list[str]:
        return [rid for rid, item in self._items.items() if item.isSelected()]

    def select_record(self, record_id: str) -> None:
        self.clearSelection()
        item = self._items.get(record_id)
        if item is not None:
            item.setSelected(True)

    def update_crosshair(self, scene_pos: QPointF | None, *, enabled: bool) -> None:
        if not enabled or scene_pos is None or self.image_width <= 0 or self.image_height <= 0:
            self._cross_h.setVisible(False)
            self._cross_v.setVisible(False)
            return
        x = max(0.0, min(float(self.image_width), scene_pos.x()))
        y = max(0.0, min(float(self.image_height), scene_pos.y()))
        self._cross_h.setLine(0.0, y, float(self.image_width), y)
        self._cross_v.setLine(x, 0.0, x, float(self.image_height))
        self._cross_h.setVisible(True)
        self._cross_v.setVisible(True)

    def show_rubber_band(self, rect: QRectF | None, color_hex: str = "#FF6B1A") -> None:
        if rect is None:
            self._rubber_band.setVisible(False)
            return
        color = QColor(color_hex)
        pen = QPen(color, 2.0, Qt.PenStyle.DashLine)
        pen.setCosmetic(True)
        fill = QColor(color)
        fill.setAlpha(40)
        self._rubber_band.setPen(pen)
        self._rubber_band.setBrush(QBrush(fill))
        self._rubber_band.setRect(rect.normalized())
        self._rubber_band.setVisible(True)

    def show_draft_polygon(
        self,
        points: list[tuple[float, float]],
        cursor_pos: QPointF | None = None,
        color_hex: str = "#FF6B1A",
    ) -> None:
        if not points:
            self._draft_poly.setVisible(False)
            return
        color = QColor(color_hex)
        pen = QPen(color, 2.0, Qt.PenStyle.DashLine)
        pen.setCosmetic(True)
        fill = QColor(color)
        fill.setAlpha(35)
        self._draft_poly.setPen(pen)
        self._draft_poly.setBrush(QBrush(fill))
        qpts = [QPointF(x, y) for x, y in points]
        if cursor_pos is not None:
            qpts.append(cursor_pos)
        self._draft_poly.setPolygon(QPolygonF(qpts))
        self._draft_poly.setVisible(True)

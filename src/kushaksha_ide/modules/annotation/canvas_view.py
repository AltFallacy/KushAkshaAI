# SPDX-License-Identifier: Apache-2.0

"""QGraphicsView annotation canvas with aspect-ratio zoom/pan and manual tools."""

from __future__ import annotations

from enum import StrEnum

from orangecv.core.types import BBox, Polygon
from PySide6.QtCore import QPoint, QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QKeyEvent, QMouseEvent, QPainter, QWheelEvent
from PySide6.QtWidgets import QGraphicsView

from .canvas_scene import AnnotationScene
from .items import BBoxItem, PolygonItem


class AnnotationTool(StrEnum):
    SELECT = "select"
    BBOX = "bbox"
    POLYGON = "polygon"


class AnnotationCanvasView(QGraphicsView):
    """Aspect-ratio-preserving canvas operating natively in image pixel coordinates."""

    bbox_created = Signal(object)  # BBox
    polygon_created = Signal(object)  # Polygon
    record_delete_requested = Signal(str)  # record_id
    cursor_moved = Signal(float, float, float)  # x, y, zoom_pct
    selection_changed_ids = Signal(list)

    def __init__(self, scene: AnnotationScene, parent=None) -> None:
        super().__init__(scene, parent)
        self._ann_scene = scene
        self.setRenderHints(
            QPainter.RenderHint.Antialiasing | QPainter.RenderHint.SmoothPixmapTransform
        )
        self.setTransformationAnchor(QGraphicsView.ViewportAnchor.AnchorUnderMouse)
        self.setResizeAnchor(QGraphicsView.ViewportAnchor.AnchorViewCenter)
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)

        self._tool = AnnotationTool.BBOX
        self._active_color = "#FF6B1A"
        self._show_crosshair = True
        self._right_click_delete = True

        self._drawing_bbox = False
        self._bbox_start: QPointF | None = None
        self._draft_poly_pts: list[tuple[float, float]] = []

        self._panning = False
        self._pan_last = QPoint()

        self._ann_scene.selectionChanged.connect(
            lambda: self.selection_changed_ids.emit(self._ann_scene.selected_record_ids())
        )
        self.set_tool(AnnotationTool.BBOX)

    @property
    def tool(self) -> AnnotationTool:
        return self._tool

    def set_tool(self, tool: AnnotationTool) -> None:
        self._tool = tool
        self._cancel_drafts()
        editable = tool == AnnotationTool.SELECT
        self._ann_scene.set_items_editable(editable)
        if tool == AnnotationTool.SELECT:
            self.viewport().setCursor(Qt.CursorShape.ArrowCursor)
        else:
            self.viewport().setCursor(Qt.CursorShape.CrossCursor)

    def set_active_color(self, hex_color: str) -> None:
        self._active_color = hex_color

    def set_show_crosshair(self, enabled: bool) -> None:
        self._show_crosshair = enabled
        if not enabled:
            self._ann_scene.update_crosshair(None, enabled=False)

    def set_right_click_delete(self, enabled: bool) -> None:
        self._right_click_delete = enabled

    def zoom_percent(self) -> float:
        return float(self.transform().m11() * 100.0)

    def zoom_by(self, factor: float) -> None:
        cur = self.transform().m11()
        target = max(0.05, min(20.0, cur * factor))
        if cur > 0:
            scale_step = target / cur
            self.scale(scale_step, scale_step)
        self.cursor_moved.emit(0.0, 0.0, self.zoom_percent())

    def fit_to_view(self) -> None:
        if self._ann_scene.image_width <= 0 or self._ann_scene.image_height <= 0:
            return
        self.resetTransform()
        self.fitInView(self._ann_scene.sceneRect(), Qt.AspectRatioMode.KeepAspectRatio)

    def _clamp_scene_pos(self, pos: QPointF) -> QPointF:
        w = float(max(0, self._ann_scene.image_width))
        h = float(max(0, self._ann_scene.image_height))
        return QPointF(max(0.0, min(w, pos.x())), max(0.0, min(h, pos.y())))

    def _cancel_drafts(self) -> None:
        self._drawing_bbox = False
        self._bbox_start = None
        self._draft_poly_pts.clear()
        self._ann_scene.show_rubber_band(None)
        self._ann_scene.show_draft_polygon([])

    def _finish_polygon(self) -> None:
        if len(self._draft_poly_pts) < 3:
            self._cancel_drafts()
            return
        poly = Polygon(tuple(self._draft_poly_pts)).clip_to(
            self._ann_scene.image_width, self._ann_scene.image_height
        )
        self._cancel_drafts()
        self.polygon_created.emit(poly)

    def _record_under_point(self, scene_pos: QPointF) -> str | None:
        for item in self._ann_scene.items(scene_pos):
            if isinstance(item, (BBoxItem, PolygonItem)):
                return item.record_id
        return None

    def wheelEvent(self, event: QWheelEvent) -> None:
        delta = event.angleDelta().y()
        if delta != 0:
            self.zoom_by(1.15 if delta > 0 else (1.0 / 1.15))
            event.accept()
            return
        super().wheelEvent(event)

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if self._ann_scene.image_width <= 0:
            super().mousePressEvent(event)
            return

        if event.button() == Qt.MouseButton.MiddleButton:
            self._panning = True
            self._pan_last = event.position().toPoint()
            self.viewport().setCursor(Qt.CursorShape.ClosedHandCursor)
            event.accept()
            return

        scene_pos = self._clamp_scene_pos(self.mapToScene(event.position().toPoint()))

        if event.button() == Qt.MouseButton.RightButton:
            if self._tool == AnnotationTool.POLYGON and self._draft_poly_pts:
                self._draft_poly_pts.pop()
                self._ann_scene.show_draft_polygon(
                    self._draft_poly_pts, scene_pos, self._active_color
                )
                event.accept()
                return
            if self._right_click_delete:
                rid = self._record_under_point(scene_pos)
                if rid is not None:
                    self.record_delete_requested.emit(rid)
                    event.accept()
                    return

        if event.button() == Qt.MouseButton.LeftButton:
            if self._tool == AnnotationTool.BBOX:
                self._drawing_bbox = True
                self._bbox_start = scene_pos
                self._ann_scene.show_rubber_band(QRectF(scene_pos, scene_pos), self._active_color)
                event.accept()
                return
            if self._tool == AnnotationTool.POLYGON:
                # Close if clicking close to first vertex
                if len(self._draft_poly_pts) >= 3:
                    fx, fy = self._draft_poly_pts[0]
                    dist = ((scene_pos.x() - fx) ** 2 + (scene_pos.y() - fy) ** 2) ** 0.5
                    tol = 10.0 / max(0.1, self.transform().m11())
                    if dist <= tol:
                        self._finish_polygon()
                        event.accept()
                        return
                self._draft_poly_pts.append((float(scene_pos.x()), float(scene_pos.y())))
                self._ann_scene.show_draft_polygon(
                    self._draft_poly_pts, scene_pos, self._active_color
                )
                event.accept()
                return

        super().mousePressEvent(event)

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        if self._panning:
            delta = event.position().toPoint() - self._pan_last
            self._pan_last = event.position().toPoint()
            self.horizontalScrollBar().setValue(self.horizontalScrollBar().value() - delta.x())
            self.verticalScrollBar().setValue(self.verticalScrollBar().value() - delta.y())
            event.accept()
            return

        scene_pos = self._clamp_scene_pos(self.mapToScene(event.position().toPoint()))
        self._ann_scene.update_crosshair(
            scene_pos, enabled=self._show_crosshair and self._tool != AnnotationTool.SELECT
        )
        self.cursor_moved.emit(scene_pos.x(), scene_pos.y(), self.zoom_percent())

        if self._drawing_bbox and self._bbox_start is not None:
            self._ann_scene.show_rubber_band(
                QRectF(self._bbox_start, scene_pos), self._active_color
            )
            event.accept()
            return
        if self._tool == AnnotationTool.POLYGON and self._draft_poly_pts:
            self._ann_scene.show_draft_polygon(self._draft_poly_pts, scene_pos, self._active_color)
            event.accept()
            return

        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.MiddleButton and self._panning:
            self._panning = False
            self.set_tool(self._tool)
            event.accept()
            return

        if event.button() == Qt.MouseButton.LeftButton and self._drawing_bbox:
            start = self._bbox_start
            end = self._clamp_scene_pos(self.mapToScene(event.position().toPoint()))
            self._drawing_bbox = False
            self._bbox_start = None
            self._ann_scene.show_rubber_band(None)
            if start is not None:
                box = BBox(start.x(), start.y(), end.x(), end.y()).clip_to(
                    self._ann_scene.image_width, self._ann_scene.image_height
                )
                if box.width >= 2.0 and box.height >= 2.0:
                    self.bbox_created.emit(box)
            event.accept()
            return

        super().mouseReleaseEvent(event)

    def mouseDoubleClickEvent(self, event: QMouseEvent) -> None:
        if self._tool == AnnotationTool.POLYGON and len(self._draft_poly_pts) >= 3:
            self._finish_polygon()
            event.accept()
            return
        super().mouseDoubleClickEvent(event)

    def keyPressEvent(self, event: QKeyEvent) -> None:
        key = event.key()
        if self._tool == AnnotationTool.POLYGON and self._draft_poly_pts:
            if key in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
                self._finish_polygon()
                event.accept()
                return
            if key == Qt.Key.Key_Escape:
                self._cancel_drafts()
                event.accept()
                return
            if key == Qt.Key.Key_Backspace:
                self._draft_poly_pts.pop()
                self._ann_scene.show_draft_polygon(self._draft_poly_pts, None, self._active_color)
                event.accept()
                return
        if key in (Qt.Key.Key_Delete, Qt.Key.Key_Backspace) and self._tool == AnnotationTool.SELECT:
            for rid in list(self._ann_scene.selected_record_ids()):
                self.record_delete_requested.emit(rid)
            event.accept()
            return
        super().keyPressEvent(event)

    def leaveEvent(self, event) -> None:  # type: ignore[override]
        self._ann_scene.update_crosshair(None, enabled=False)
        super().leaveEvent(event)

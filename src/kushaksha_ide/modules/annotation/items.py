# SPDX-License-Identifier: Apache-2.0

"""Interactive QGraphicsItems for bounding boxes and polygons."""

from __future__ import annotations

from collections.abc import Callable

from orangecv.core.types import AnnotationRecord, BBox, Polygon
from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QBrush, QColor, QFont, QPainter, QPen, QPolygonF
from PySide6.QtWidgets import (
    QGraphicsItem,
    QGraphicsObject,
    QGraphicsPolygonItem,
    QGraphicsRectItem,
    QGraphicsSceneMouseEvent,
    QStyleOptionGraphicsItem,
    QWidget,
)

HANDLE_SIZE = 8.0
MIN_BOX_SIZE = 2.0


def _qcolor(hex_color: str, alpha: int = 255) -> QColor:
    c = QColor(hex_color)
    if not c.isValid():
        c = QColor("#FF6B35")
    c.setAlpha(alpha)
    return c


class _LabelBadgeHelper:
    """Paints a compact, non-clipped class label badge above or inside a shape."""

    @staticmethod
    def paint_badge(
        painter: QPainter,
        anchor_x: float,
        anchor_y: float,
        text: str,
        color: QColor,
        *,
        scene_top: float = 0.0,
    ) -> None:
        if not text:
            return
        font = QFont()
        font.setPointSize(9)
        font.setBold(True)
        painter.setFont(font)
        fm = painter.fontMetrics()
        tw = fm.horizontalAdvance(text) + 8
        th = fm.height() + 4

        y = anchor_y - th if anchor_y - th >= scene_top else anchor_y
        bg = QColor(color)
        bg.setAlpha(215)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QBrush(bg))
        painter.drawRect(QRectF(anchor_x, y, tw, th))

        luminance = 0.299 * bg.red() + 0.587 * bg.green() + 0.114 * bg.blue()
        text_color = QColor("#111111") if luminance > 155 else QColor("#FFFFFF")
        painter.setPen(QPen(text_color))
        painter.drawText(QRectF(anchor_x + 4, y, tw - 4, th), Qt.AlignmentFlag.AlignVCenter, text)


class _ResizeHandle(QGraphicsRectItem):
    """Corner or edge handle attached to a BBoxItem."""

    def __init__(self, handle_id: str, owner: BBoxItem) -> None:
        half = HANDLE_SIZE / 2.0
        super().__init__(-half, -half, HANDLE_SIZE, HANDLE_SIZE, owner)
        self.handle_id = handle_id
        self.owner = owner
        self.setFlag(QGraphicsItem.GraphicsItemFlag.ItemIgnoresTransformations, True)
        self.setBrush(QBrush(QColor("#FFFFFF")))
        self.setPen(QPen(QColor("#111111"), 1.0))
        self.setCursor(self._cursor_for(handle_id))
        self.setZValue(10)

    @staticmethod
    def _cursor_for(handle_id: str) -> Qt.CursorShape:
        mapping = {
            "tl": Qt.CursorShape.SizeFDiagCursor,
            "br": Qt.CursorShape.SizeFDiagCursor,
            "tr": Qt.CursorShape.SizeBDiagCursor,
            "bl": Qt.CursorShape.SizeBDiagCursor,
            "t": Qt.CursorShape.SizeVerCursor,
            "b": Qt.CursorShape.SizeVerCursor,
            "l": Qt.CursorShape.SizeHorCursor,
            "r": Qt.CursorShape.SizeHorCursor,
        }
        return mapping.get(handle_id, Qt.CursorShape.ArrowCursor)

    def mousePressEvent(self, event: QGraphicsSceneMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self.owner.begin_geometry_edit()
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event: QGraphicsSceneMouseEvent) -> None:
        self.owner.drag_handle(self.handle_id, event.scenePos())
        event.accept()

    def mouseReleaseEvent(self, event: QGraphicsSceneMouseEvent) -> None:
        self.owner.end_geometry_edit()
        event.accept()


class _VertexHandle(QGraphicsRectItem):
    """Draggable vertex handle attached to a PolygonItem."""

    def __init__(self, vertex_index: int, owner: PolygonItem) -> None:
        half = HANDLE_SIZE / 2.0
        super().__init__(-half, -half, HANDLE_SIZE, HANDLE_SIZE, owner)
        self.vertex_index = vertex_index
        self.owner = owner
        self.setFlag(QGraphicsItem.GraphicsItemFlag.ItemIgnoresTransformations, True)
        self.setBrush(QBrush(QColor("#FFFFFF")))
        self.setPen(QPen(QColor("#111111"), 1.0))
        self.setCursor(Qt.CursorShape.CrossCursor)
        self.setZValue(10)

    def mousePressEvent(self, event: QGraphicsSceneMouseEvent) -> None:
        if event.button() == Qt.MouseButton.RightButton:
            self.owner.remove_vertex(self.vertex_index)
            event.accept()
            return
        if event.button() == Qt.MouseButton.LeftButton:
            self.owner.begin_geometry_edit()
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event: QGraphicsSceneMouseEvent) -> None:
        self.owner.move_vertex(self.vertex_index, event.scenePos())
        event.accept()

    def mouseReleaseEvent(self, event: QGraphicsSceneMouseEvent) -> None:
        self.owner.end_geometry_edit()
        event.accept()


GeometryCommitFn = Callable[[str, BBox | Polygon, BBox | Polygon], None]


class BBoxItem(QGraphicsObject):
    """Editable axis-aligned bounding-box graphics item in image pixel coordinates."""

    _HANDLE_IDS = ("tl", "t", "tr", "r", "br", "b", "bl", "l")

    def __init__(
        self,
        record: AnnotationRecord,
        *,
        label: str,
        color_hex: str,
        img_w: int,
        img_h: int,
        show_label: bool = True,
        on_geometry_commit: GeometryCommitFn | None = None,
    ) -> None:
        super().__init__()
        if not isinstance(record.shape, BBox):
            raise TypeError("BBoxItem requires a record with a BBox shape")
        self.record_id = record.record_id
        self.class_id = record.class_id
        self._label = label
        self._color = _qcolor(color_hex)
        self._img_w = img_w
        self._img_h = img_h
        self._show_label = show_label
        self._on_commit = on_geometry_commit

        b = record.shape.normalized()
        self._rect = QRectF(b.x1, b.y1, b.width, b.height)
        self._edit_start_box: BBox | None = None

        self.setFlags(
            QGraphicsItem.GraphicsItemFlag.ItemIsSelectable
            | QGraphicsItem.GraphicsItemFlag.ItemIsMovable
            | QGraphicsItem.GraphicsItemFlag.ItemSendsGeometryChanges
        )
        self.setAcceptHoverEvents(True)
        self.setZValue(2)

        self._handles: dict[str, _ResizeHandle] = {
            hid: _ResizeHandle(hid, self) for hid in self._HANDLE_IDS
        }
        self._update_handles()

    def current_bbox(self) -> BBox:
        r = self._rect.translated(self.pos()).normalized()
        return BBox(r.left(), r.top(), r.right(), r.bottom()).clip_to(self._img_w, self._img_h)

    def set_appearance(self, label: str, color_hex: str, show_label: bool) -> None:
        self._label = label
        self._color = _qcolor(color_hex)
        self._show_label = show_label
        self.update()

    def set_bbox(self, box: BBox) -> None:
        self.prepareGeometryChange()
        b = box.normalized()
        self.setPos(0.0, 0.0)
        self._rect = QRectF(b.x1, b.y1, b.width, b.height)
        self._update_handles()
        self.update()

    def set_editable(self, enabled: bool) -> None:
        self.setFlag(QGraphicsItem.GraphicsItemFlag.ItemIsMovable, enabled)
        self.setFlag(QGraphicsItem.GraphicsItemFlag.ItemIsSelectable, enabled)
        if not enabled:
            self.setSelected(False)
        self._update_handles()

    def begin_geometry_edit(self) -> None:
        self._edit_start_box = self.current_bbox()

    def end_geometry_edit(self) -> None:
        old = self._edit_start_box
        self._edit_start_box = None
        if old is None:
            return
        new = self.current_bbox()
        self.set_bbox(new)
        if new != old and self._on_commit is not None:
            self._on_commit(self.record_id, old, new)

    def drag_handle(self, handle_id: str, scene_pos: QPointF) -> None:
        self.prepareGeometryChange()
        p = self.mapFromScene(scene_pos)
        left, top, right, bottom = (
            self._rect.left(),
            self._rect.top(),
            self._rect.right(),
            self._rect.bottom(),
        )
        # Clamp handle inside image bounds in local coordinates
        pos_x, pos_y = self.pos().x(), self.pos().y()
        lx = max(-pos_x, min(self._img_w - pos_x, p.x()))
        ly = max(-pos_y, min(self._img_h - pos_y, p.y()))

        if "l" in handle_id:
            left = min(lx, right - MIN_BOX_SIZE)
        if "r" in handle_id:
            right = max(lx, left + MIN_BOX_SIZE)
        if "t" in handle_id:
            top = min(ly, bottom - MIN_BOX_SIZE)
        if "b" in handle_id:
            bottom = max(ly, top + MIN_BOX_SIZE)

        self._rect = QRectF(left, top, right - left, bottom - top)
        self._update_handles()
        self.update()

    def _update_handles(self) -> None:
        visible = self.isSelected()
        r = self._rect
        positions = {
            "tl": (r.left(), r.top()),
            "t": (r.center().x(), r.top()),
            "tr": (r.right(), r.top()),
            "r": (r.right(), r.center().y()),
            "br": (r.right(), r.bottom()),
            "b": (r.center().x(), r.bottom()),
            "bl": (r.left(), r.bottom()),
            "l": (r.left(), r.center().y()),
        }
        for hid, h_item in self._handles.items():
            h_item.setVisible(visible)
            h_item.setPos(*positions[hid])

    def boundingRect(self) -> QRectF:
        return self._rect.adjusted(-12, -26, 220, 12)

    def shape(self):  # type: ignore[override]
        from PySide6.QtGui import QPainterPath

        path = QPainterPath()
        path.addRect(self._rect.adjusted(-3, -3, 3, 3))
        return path

    def paint(
        self,
        painter: QPainter,
        _option: QStyleOptionGraphicsItem,
        _widget: QWidget | None = None,
    ) -> None:
        pen_w = 2.5 if self.isSelected() else 2.0
        pen = QPen(self._color, pen_w)
        pen.setCosmetic(True)
        fill = QColor(self._color)
        fill.setAlpha(45 if self.isSelected() else 24)
        painter.setPen(pen)
        painter.setBrush(QBrush(fill))
        painter.drawRect(self._rect)

        if self._show_label:
            _LabelBadgeHelper.paint_badge(
                painter,
                self._rect.left(),
                self._rect.top(),
                self._label,
                self._color,
                scene_top=-self.pos().y(),
            )

    def itemChange(self, change: QGraphicsItem.GraphicsItemChange, value):  # type: ignore[override]
        if change == QGraphicsItem.GraphicsItemChange.ItemSelectedHasChanged:
            self._update_handles()
            self.setZValue(5 if value else 2)
        return super().itemChange(change, value)

    def mousePressEvent(self, event: QGraphicsSceneMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self._edit_start_box = self.current_bbox()
        super().mousePressEvent(event)

    def mouseReleaseEvent(self, event: QGraphicsSceneMouseEvent) -> None:
        super().mouseReleaseEvent(event)
        if event.button() == Qt.MouseButton.LeftButton:
            self.end_geometry_edit()


class PolygonItem(QGraphicsObject):
    """Editable closed polygon item with draggable vertices."""

    def __init__(
        self,
        record: AnnotationRecord,
        *,
        label: str,
        color_hex: str,
        img_w: int,
        img_h: int,
        show_label: bool = True,
        on_geometry_commit: GeometryCommitFn | None = None,
    ) -> None:
        super().__init__()
        if not isinstance(record.shape, Polygon):
            raise TypeError("PolygonItem requires a record with a Polygon shape")
        self.record_id = record.record_id
        self.class_id = record.class_id
        self._label = label
        self._color = _qcolor(color_hex)
        self._img_w = img_w
        self._img_h = img_h
        self._show_label = show_label
        self._on_commit = on_geometry_commit
        self._points: list[tuple[float, float]] = list(record.shape.points)
        self._edit_start_poly: Polygon | None = None
        self._handles: list[_VertexHandle] = []

        self.setFlags(
            QGraphicsItem.GraphicsItemFlag.ItemIsSelectable
            | QGraphicsItem.GraphicsItemFlag.ItemIsMovable
            | QGraphicsItem.GraphicsItemFlag.ItemSendsGeometryChanges
        )
        self.setZValue(2)
        self._rebuild_handles()

    def current_polygon(self) -> Polygon:
        dx, dy = self.pos().x(), self.pos().y()
        return Polygon(tuple((x + dx, y + dy) for x, y in self._points)).clip_to(
            self._img_w, self._img_h
        )

    def set_appearance(self, label: str, color_hex: str, show_label: bool) -> None:
        self._label = label
        self._color = _qcolor(color_hex)
        self._show_label = show_label
        self.update()

    def set_polygon(self, poly: Polygon) -> None:
        self.prepareGeometryChange()
        self.setPos(0.0, 0.0)
        self._points = list(poly.points)
        self._rebuild_handles()
        self.update()

    def set_editable(self, enabled: bool) -> None:
        self.setFlag(QGraphicsItem.GraphicsItemFlag.ItemIsMovable, enabled)
        self.setFlag(QGraphicsItem.GraphicsItemFlag.ItemIsSelectable, enabled)
        if not enabled:
            self.setSelected(False)
        for h in self._handles:
            h.setVisible(self.isSelected())

    def begin_geometry_edit(self) -> None:
        self._edit_start_poly = self.current_polygon()

    def end_geometry_edit(self) -> None:
        old = self._edit_start_poly
        self._edit_start_poly = None
        if old is None:
            return
        new = self.current_polygon()
        self.set_polygon(new)
        if new != old and self._on_commit is not None:
            self._on_commit(self.record_id, old, new)

    def move_vertex(self, index: int, scene_pos: QPointF) -> None:
        if not (0 <= index < len(self._points)):
            return
        self.prepareGeometryChange()
        p = self.mapFromScene(scene_pos)
        pos_x, pos_y = self.pos().x(), self.pos().y()
        nx = max(-pos_x, min(self._img_w - pos_x, p.x()))
        ny = max(-pos_y, min(self._img_h - pos_y, p.y()))
        self._points[index] = (nx, ny)
        self._handles[index].setPos(nx, ny)
        self.update()

    def remove_vertex(self, index: int) -> None:
        if len(self._points) <= 3 or not (0 <= index < len(self._points)):
            return
        old = self.current_polygon()
        self.prepareGeometryChange()
        self._points.pop(index)
        new = self.current_polygon()
        self.set_polygon(new)
        if self._on_commit is not None:
            self._on_commit(self.record_id, old, new)

    def _rebuild_handles(self) -> None:
        for h in self._handles:
            if h.scene() is not None:
                h.scene().removeItem(h)
        self._handles = []
        visible = self.isSelected()
        for idx, (x, y) in enumerate(self._points):
            handle = _VertexHandle(idx, self)
            handle.setPos(x, y)
            handle.setVisible(visible)
            self._handles.append(handle)

    def _qpolygon(self) -> QPolygonF:
        return QPolygonF([QPointF(x, y) for x, y in self._points])

    def boundingRect(self) -> QRectF:
        return self._qpolygon().boundingRect().adjusted(-12, -26, 220, 12)

    def shape(self):  # type: ignore[override]
        from PySide6.QtGui import QPainterPath

        path = QPainterPath()
        path.addPolygon(self._qpolygon())
        path.closeSubpath()
        return path

    def paint(
        self,
        painter: QPainter,
        _option: QStyleOptionGraphicsItem,
        _widget: QWidget | None = None,
    ) -> None:
        poly = self._qpolygon()
        pen = QPen(self._color, 2.5 if self.isSelected() else 2.0)
        pen.setCosmetic(True)
        fill = QColor(self._color)
        fill.setAlpha(60 if self.isSelected() else 36)
        painter.setPen(pen)
        painter.setBrush(QBrush(fill))
        painter.drawPolygon(poly)

        if self._show_label and self._points:
            rect = poly.boundingRect()
            _LabelBadgeHelper.paint_badge(
                painter,
                rect.left(),
                rect.top(),
                self._label,
                self._color,
                scene_top=-self.pos().y(),
            )

    def itemChange(self, change: QGraphicsItem.GraphicsItemChange, value):  # type: ignore[override]
        if change == QGraphicsItem.GraphicsItemChange.ItemSelectedHasChanged:
            for h in self._handles:
                h.setVisible(bool(value))
            self.setZValue(5 if value else 2)
        return super().itemChange(change, value)

    def mousePressEvent(self, event: QGraphicsSceneMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self._edit_start_poly = self.current_polygon()
        super().mousePressEvent(event)

    def mouseReleaseEvent(self, event: QGraphicsSceneMouseEvent) -> None:
        super().mouseReleaseEvent(event)
        if event.button() == Qt.MouseButton.LeftButton:
            self.end_geometry_edit()


def build_draft_polygon_item(
    points: list[tuple[float, float]], color_hex: str
) -> QGraphicsPolygonItem:
    """Transient visual item while user is clicking polygon vertices."""
    item = QGraphicsPolygonItem(QPolygonF([QPointF(x, y) for x, y in points]))
    pen = QPen(_qcolor(color_hex), 2.0, Qt.PenStyle.DashLine)
    pen.setCosmetic(True)
    item.setPen(pen)
    fill = _qcolor(color_hex, alpha=35)
    item.setBrush(QBrush(fill))
    item.setZValue(20)
    return item

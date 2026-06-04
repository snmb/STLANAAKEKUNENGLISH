from __future__ import annotations

from dataclasses import dataclass
from math import cos, pi, sin

import numpy as np
from PySide6.QtCore import QPointF, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QImage, QPainter, QPen, QPolygonF
from PySide6.QtWidgets import QWidget

from stl_hole_tool.mesh import Mesh, normalize, triangle_areas, triangle_normals
from stl_hole_tool.gui.performance import RaycastCache


CAMERA_POLE_EPSILON = 0.02
MAX_CAMERA_PITCH = (pi / 2.0) - CAMERA_POLE_EPSILON
CAMERA_ROTATION_SPEED = 0.012


@dataclass
class PickResult:
    point: tuple[float, float, float]
    face_normal: tuple[float, float, float]
    ray_origin: tuple[float, float, float]
    ray_direction: tuple[float, float, float]
    face_index: int


class MeshViewport(QWidget):
    selection_changed = Signal(object)

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setMinimumSize(520, 420)
        self.setMouseTracking(True)
        self.setAttribute(Qt.WidgetAttribute.WA_OpaquePaintEvent, True)
        self.mesh: Mesh | None = None
        self.display_triangles: np.ndarray | None = None
        self.display_smooth_normals: np.ndarray | None = None
        self.raycast_cache: RaycastCache | None = None
        self.preview_triangles: np.ndarray | None = None
        self.marker_point: np.ndarray | None = None
        self.marker_face_normal: np.ndarray | None = None
        self.marker_cut_direction: np.ndarray | None = None
        self.marker_cutter_center: np.ndarray | None = None
        self.center = np.zeros(3, dtype=float)
        self.model_center = np.zeros(3, dtype=float)
        self.diagonal = 1.0
        self.yaw = 0.65
        self.pitch = -0.45
        self.zoom = 1.0
        self.pan = np.zeros(2, dtype=float)
        self._press_pos = None
        self._last_pos = None
        self._dragged = False
        self.display_triangle_limit = 30000
        self.interactive_triangle_limit = 60000
        self.render_resolution_scale = 0.7
        self.interactive_render_resolution_scale = 0.35
        self.depth_buffer_display = False
        self.depth_buffer_triangle_limit = 10000
        self.smooth_shading = True
        self.enable_debug_overlays = False
        self.last_paint_ms = 0.0
        self._interactive = False

    def set_mesh(self, mesh: Mesh | None) -> None:
        self.set_scene(mesh, None)

    def set_scene(self, display_mesh: Mesh | None, raycast_cache: RaycastCache | None, preserve_camera: bool = False) -> None:
        self.mesh = display_mesh
        self.raycast_cache = raycast_cache
        self.display_triangles = None if display_mesh is None else display_mesh.triangles.astype(float, copy=True)
        self.display_smooth_normals = None if display_mesh is None else self._build_smooth_triangle_normals(display_mesh)
        self.preview_triangles = None
        self.marker_point = None
        self.marker_face_normal = None
        self.marker_cut_direction = None
        self.marker_cutter_center = None
        if display_mesh is not None and len(display_mesh.vertices):
            lo, hi = display_mesh.bounds()
            self.model_center = (lo + hi) * 0.5
            self.diagonal = max(float(np.linalg.norm(hi - lo)), 1.0)
            if not preserve_camera:
                self.center = self.model_center.copy()
                self.pan[:] = 0.0
                self.zoom = 1.0
        self.update()

    def set_preview_triangles(self, triangles: np.ndarray | None) -> None:
        self.preview_triangles = triangles
        self.update()

    def clear_preview(self) -> None:
        self.preview_triangles = None
        self.update()

    def set_marker(self, point: tuple[float, float, float], normal: tuple[float, float, float]) -> None:
        self.set_selection_debug(point, normal, tuple(float(v) for v in -normalize(normal)), None)

    def set_selection_debug(
        self,
        point: tuple[float, float, float],
        face_normal: tuple[float, float, float],
        cut_direction: tuple[float, float, float],
        cutter_center: tuple[float, float, float] | None = None,
    ) -> None:
        self.marker_point = np.array(point, dtype=float)
        self.marker_face_normal = normalize(face_normal)
        self.marker_cut_direction = normalize(cut_direction)
        self.marker_cutter_center = None if cutter_center is None else np.array(cutter_center, dtype=float)
        self.update()

    def paintEvent(self, event) -> None:  # noqa: N802 - Qt override
        from time import perf_counter

        start = perf_counter()
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, not self._interactive)
        painter.fillRect(self.rect(), QColor(31, 34, 38))

        if self.display_triangles is None:
            painter.setPen(QColor(210, 215, 220))
            painter.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, "STLを開いてください")
            self.last_paint_ms = (perf_counter() - start) * 1000.0
            return

        model_smooth_normals = None if self._interactive else self.display_smooth_normals
        if self._use_depth_buffer_for_model():
            self._draw_depth_buffered_triangles(painter, self.display_triangles, QColor(172, 188, 204), alpha=255, smooth_normals=model_smooth_normals)
        else:
            self._draw_triangles(painter, self.display_triangles, QColor(172, 188, 204), QColor(70, 76, 84), alpha=255, smooth_normals=model_smooth_normals)
        if self.preview_triangles is not None and len(self.preview_triangles):
            self._draw_triangles(painter, self.preview_triangles, QColor(255, 158, 71), QColor(255, 220, 160), alpha=110)
        self._draw_marker(painter)
        self._draw_axes(painter)
        self.last_paint_ms = (perf_counter() - start) * 1000.0

    def mousePressEvent(self, event) -> None:  # noqa: N802 - Qt override
        self._press_pos = event.position()
        self._last_pos = event.position()
        self._dragged = False

    def mouseMoveEvent(self, event) -> None:  # noqa: N802 - Qt override
        if self._last_pos is None:
            return
        delta = event.position() - self._last_pos
        buttons = event.buttons()
        modifiers = event.modifiers()
        pan_requested = bool(buttons & Qt.MouseButton.MiddleButton) or bool((buttons & Qt.MouseButton.LeftButton) and (modifiers & Qt.KeyboardModifier.ShiftModifier))
        rotate_requested = bool(buttons & Qt.MouseButton.RightButton) or bool(buttons & Qt.MouseButton.LeftButton)
        if pan_requested:
            self._interactive = True
            self._pan_view(float(delta.x()), float(delta.y()))
            self._dragged = True
            self.update()
        elif rotate_requested:
            self._interactive = True
            self._orbit_view(float(delta.x()), float(delta.y()))
            self._dragged = True
            self.update()
        self._last_pos = event.position()

    def mouseReleaseEvent(self, event) -> None:  # noqa: N802 - Qt override
        if event.button() == Qt.MouseButton.LeftButton and self._press_pos is not None:
            moved = event.position() - self._press_pos
            if not self._dragged or (abs(moved.x()) < 4 and abs(moved.y()) < 4):
                pick = self.pick(event.position())
                if pick is not None:
                    cut_direction = tuple(float(v) for v in -np.array(pick.face_normal, dtype=float))
                    self.set_selection_debug(pick.point, pick.face_normal, cut_direction)
                    self.selection_changed.emit(pick)
        self._press_pos = None
        self._last_pos = None
        self._interactive = False
        self.update()

    def wheelEvent(self, event) -> None:  # noqa: N802 - Qt override
        self._interactive = True
        delta = event.angleDelta().y()
        factor = 1.15 if delta > 0 else 1.0 / 1.15
        before = self._screen_to_world_on_view_plane(float(event.position().x()), float(event.position().y()))
        self.zoom = max(0.05, min(40.0, self.zoom * factor))
        after = self._screen_to_world_on_view_plane(float(event.position().x()), float(event.position().y()))
        self.center += before - after
        self.update()
        QTimer.singleShot(120, self._finish_interaction)

    def fit_view(self) -> None:
        self.center = self.model_center.copy()
        self.pan[:] = 0.0
        self.zoom = 1.0
        self._interactive = False
        self.update()

    def set_camera_preset(self, preset: str) -> None:
        if preset == "iso":
            self.yaw = 0.65
            self.pitch = -0.55
        elif preset == "top":
            self.yaw = 0.0
            self.pitch = -MAX_CAMERA_PITCH
        elif preset == "front":
            self.yaw = 0.0
            self.pitch = 0.0
        elif preset == "back":
            self.yaw = pi
            self.pitch = 0.0
        elif preset == "right":
            self.yaw = -pi / 2.0
            self.pitch = 0.0
        else:
            raise ValueError(f"unknown camera preset: {preset}")
        self.fit_view()

    def pick(self, pos) -> PickResult | None:
        if self.raycast_cache is None or self.raycast_cache.triangle_count == 0:
            return None
        origin, direction = self._screen_ray(float(pos.x()), float(pos.y()))
        hit = self.raycast_cache.pick(origin, direction)
        if hit is None:
            return None
        face_index, point, normal = hit
        return PickResult(
            tuple(float(v) for v in point),
            tuple(float(v) for v in normal),
            tuple(float(v) for v in origin),
            tuple(float(v) for v in direction),
            face_index,
        )

    def _draw_triangles(
        self,
        painter: QPainter,
        triangles: np.ndarray,
        base: QColor,
        edge: QColor,
        alpha: int,
        smooth_normals: np.ndarray | None = None,
    ) -> None:
        if len(triangles) == 0:
            return
        triangles_to_draw = triangles
        normals_to_draw = self._matching_smooth_normals(triangles, smooth_normals)
        limit = self.interactive_triangle_limit if self._interactive else self.display_triangle_limit
        if len(triangles_to_draw) > limit:
            step = max(1, len(triangles_to_draw) // limit)
            triangles_to_draw = triangles_to_draw[::step]
            normals_to_draw = None if normals_to_draw is None else normals_to_draw[::step]

        rot = self._rotation_matrix()
        projected = self._project(triangles_to_draw.reshape((-1, 3))).reshape((-1, 3, 3))
        view = ((triangles_to_draw.reshape((-1, 3)) - self.center) @ rot.T).reshape((-1, 3, 3))
        normals = np.cross(view[:, 1] - view[:, 0], view[:, 2] - view[:, 0])
        smooth_view_normals = None if normals_to_draw is None else (normals_to_draw.reshape((-1, 3)) @ rot.T).reshape((-1, 3, 3))
        depths = view[:, :, 2].mean(axis=1)
        depth_min = float(depths.min()) if len(depths) else 0.0
        depth_span = max(float(depths.max()) - depth_min, 1e-9) if len(depths) else 1.0
        # Camera rays travel from negative view-Z toward positive view-Z.
        # Draw farther triangles first so the visual surface matches ray picking.
        order = np.argsort(depths)[::-1]
        draw_edges = False
        if draw_edges:
            painter.setPen(QPen(edge, 1))
        else:
            painter.setPen(Qt.PenStyle.NoPen)
        for idx in order:
            pts = projected[idx]
            polygon = QPolygonF([QPointF(float(pts[0, 0]), float(pts[0, 1])), QPointF(float(pts[1, 0]), float(pts[1, 1])), QPointF(float(pts[2, 0]), float(pts[2, 1]))])
            if smooth_view_normals is not None:
                normal_shade = self._smooth_triangle_shade(smooth_view_normals[idx])
            else:
                nz = abs(float(normals[idx, 2]))
                norm_len = max(float(np.linalg.norm(normals[idx])), 1e-9)
                normal_shade = 0.48 + 0.52 * (nz / norm_len)
            depth_shade = 1.05 - 0.35 * ((float(depths[idx]) - depth_min) / depth_span)
            shade = max(0.25, min(1.1, normal_shade * depth_shade))
            color = QColor(
                min(255, int(base.red() * shade)),
                min(255, int(base.green() * shade)),
                min(255, int(base.blue() * shade)),
                alpha,
            )
            painter.setBrush(color)
            painter.drawPolygon(polygon)

    def _draw_depth_buffered_triangles(
        self,
        painter: QPainter,
        triangles: np.ndarray,
        base: QColor,
        alpha: int,
        smooth_normals: np.ndarray | None = None,
    ) -> None:
        if len(triangles) == 0:
            return
        triangles_to_draw = triangles
        normals_to_draw = self._matching_smooth_normals(triangles, smooth_normals)
        limit = self.interactive_triangle_limit if self._interactive else self.display_triangle_limit
        if len(triangles_to_draw) > limit:
            step = max(1, len(triangles_to_draw) // limit)
            triangles_to_draw = triangles_to_draw[::step]
            normals_to_draw = None if normals_to_draw is None else normals_to_draw[::step]

        render_scale = self.interactive_render_resolution_scale if self._interactive else self.render_resolution_scale
        render_scale = max(0.25, min(1.0, float(render_scale)))
        width = max(1, int(self.width() * render_scale))
        height = max(1, int(self.height() * render_scale))
        if width <= 1 or height <= 1:
            return

        rot = self._rotation_matrix()
        projected = self._project(triangles_to_draw.reshape((-1, 3))).reshape((-1, 3, 3))
        projected[:, :, :2] *= render_scale
        view = ((triangles_to_draw.reshape((-1, 3)) - self.center) @ rot.T).reshape((-1, 3, 3))
        normals = np.cross(view[:, 1] - view[:, 0], view[:, 2] - view[:, 0])
        smooth_view_normals = None if normals_to_draw is None else (normals_to_draw.reshape((-1, 3)) @ rot.T).reshape((-1, 3, 3))
        depths = view[:, :, 2].mean(axis=1)
        depth_min = float(depths.min()) if len(depths) else 0.0
        depth_span = max(float(depths.max()) - depth_min, 1e-9) if len(depths) else 1.0

        z_buffer = np.full((height, width), np.inf, dtype=np.float32)
        image = np.zeros((height, width, 4), dtype=np.uint8)

        for idx, pts in enumerate(projected):
            x0, y0, z0 = (float(v) for v in pts[0])
            x1, y1, z1 = (float(v) for v in pts[1])
            x2, y2, z2 = (float(v) for v in pts[2])
            min_x = max(0, int(np.floor(min(x0, x1, x2))))
            max_x = min(width - 1, int(np.ceil(max(x0, x1, x2))))
            min_y = max(0, int(np.floor(min(y0, y1, y2))))
            max_y = min(height - 1, int(np.ceil(max(y0, y1, y2))))
            if min_x > max_x or min_y > max_y:
                continue

            denom = (y1 - y2) * (x0 - x2) + (x2 - x1) * (y0 - y2)
            if abs(denom) <= 1e-9:
                continue

            xs = np.arange(min_x, max_x + 1, dtype=np.float32) + 0.5
            ys = np.arange(min_y, max_y + 1, dtype=np.float32) + 0.5
            px, py = np.meshgrid(xs, ys)
            w0 = ((y1 - y2) * (px - x2) + (x2 - x1) * (py - y2)) / denom
            w1 = ((y2 - y0) * (px - x2) + (x0 - x2) * (py - y2)) / denom
            w2 = 1.0 - w0 - w1
            inside = (w0 >= -1e-4) & (w1 >= -1e-4) & (w2 >= -1e-4)
            if not bool(np.any(inside)):
                continue

            z_values = w0 * z0 + w1 * z1 + w2 * z2
            region = z_buffer[min_y : max_y + 1, min_x : max_x + 1]
            mask = inside & (z_values < region)
            if not bool(np.any(mask)):
                continue

            depth_shade = 1.05 - 0.35 * ((float(depths[idx]) - depth_min) / depth_span)
            if smooth_view_normals is not None:
                vertex_shades = self._smooth_vertex_shades(smooth_view_normals[idx])
                shade_values = (w0 * vertex_shades[0] + w1 * vertex_shades[1] + w2 * vertex_shades[2]) * depth_shade
                shade_values = np.clip(shade_values, 0.25, 1.1)
            else:
                nz = abs(float(normals[idx, 2]))
                norm_len = max(float(np.linalg.norm(normals[idx])), 1e-9)
                normal_shade = 0.48 + 0.52 * (nz / norm_len)
                shade = max(0.25, min(1.1, normal_shade * depth_shade))
                shade_values = np.full_like(z_values, shade, dtype=np.float32)
            region[mask] = z_values[mask]
            image_region = image[min_y : max_y + 1, min_x : max_x + 1]
            image_region[..., 0][mask] = np.minimum(255, base.red() * shade_values[mask]).astype(np.uint8)
            image_region[..., 1][mask] = np.minimum(255, base.green() * shade_values[mask]).astype(np.uint8)
            image_region[..., 2][mask] = np.minimum(255, base.blue() * shade_values[mask]).astype(np.uint8)
            image_region[..., 3][mask] = int(alpha)

        qimage = QImage(
            np.ascontiguousarray(image).data,
            width,
            height,
            width * 4,
            QImage.Format.Format_RGBA8888,
        ).copy()
        painter.drawImage(self.rect(), qimage)

    def _finish_interaction(self) -> None:
        if self._last_pos is None:
            self._interactive = False
            self.update()

    def _use_depth_buffer_for_model(self) -> bool:
        triangle_count = 0 if self.display_triangles is None else len(self.display_triangles)
        return self.depth_buffer_display and not self._interactive and triangle_count <= self.depth_buffer_triangle_limit

    def _build_smooth_triangle_normals(self, mesh: Mesh, crease_angle_degrees: float = 40.0) -> np.ndarray | None:
        if not self.smooth_shading or len(mesh.faces) == 0:
            return None
        triangles = mesh.triangles
        face_normals = triangle_normals(triangles)
        areas = triangle_areas(triangles)
        if len(face_normals) != len(mesh.faces):
            return None

        edge_faces: dict[tuple[int, int], list[int]] = {}
        face_corner_edges: list[list[tuple[tuple[int, int], tuple[int, int]]]] = []
        for face_index, face in enumerate(mesh.faces):
            a, b, c = (int(v) for v in face)
            for edge in (_edge_key(a, b), _edge_key(b, c), _edge_key(c, a)):
                edge_faces.setdefault(edge, []).append(face_index)
            face_corner_edges.append(
                [
                    (_edge_key(a, c), _edge_key(a, b)),
                    (_edge_key(b, a), _edge_key(b, c)),
                    (_edge_key(c, b), _edge_key(c, a)),
                ]
            )

        crease_cos = float(np.cos(np.deg2rad(crease_angle_degrees)))
        smooth = np.zeros((len(mesh.faces), 3, 3), dtype=float)
        for face_index, face in enumerate(mesh.faces):
            face_normal = face_normals[face_index]
            for corner, vertex_index in enumerate(face):
                selected = _edge_connected_smooth_faces(
                    int(vertex_index),
                    face_index,
                    face_normal,
                    face_corner_edges,
                    edge_faces,
                    face_normals,
                    crease_cos,
                    mesh.faces,
                )
                weighted = face_normals[selected] * areas[selected, None]
                normal = weighted.sum(axis=0)
                length = float(np.linalg.norm(normal))
                smooth[face_index, corner] = face_normal if length <= 1e-12 else normal / length
        return smooth

    def _matching_smooth_normals(self, triangles: np.ndarray, smooth_normals: np.ndarray | None) -> np.ndarray | None:
        if smooth_normals is None or not self.smooth_shading:
            return None
        if len(smooth_normals) != len(triangles):
            return None
        return smooth_normals

    def _smooth_vertex_shades(self, view_normals: np.ndarray) -> np.ndarray:
        lengths = np.linalg.norm(view_normals, axis=1)
        lengths = np.maximum(lengths, 1e-9)
        return 0.48 + 0.52 * (np.abs(view_normals[:, 2]) / lengths)

    def _smooth_triangle_shade(self, view_normals: np.ndarray) -> float:
        return float(np.mean(self._smooth_vertex_shades(view_normals)))

    def _draw_marker(self, painter: QPainter) -> None:
        if self.marker_point is None:
            return
        marker_screen = self._project(self.marker_point.reshape((1, 3)))[0]
        marker = QPointF(float(marker_screen[0]), float(marker_screen[1]))
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setPen(QPen(QColor(20, 20, 20, 210), 4))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawEllipse(marker, 9, 9)
        painter.setPen(QPen(QColor(255, 245, 120), 2))
        painter.setBrush(QColor(255, 245, 120, 210))
        painter.drawEllipse(marker, 7, 7)
        painter.drawLine(QPointF(marker.x() - 12, marker.y()), QPointF(marker.x() + 12, marker.y()))
        painter.drawLine(QPointF(marker.x(), marker.y() - 12), QPointF(marker.x(), marker.y() + 12))
        length = max(2.0, self.diagonal * 0.08)
        if self.enable_debug_overlays and self.marker_face_normal is not None:
            end = self.marker_point + self.marker_face_normal * length
            arrow = self._project(np.vstack([self.marker_point, end]))
            painter.setPen(QPen(QColor(100, 180, 255), 2))
            painter.drawLine(QPointF(float(arrow[0, 0]), float(arrow[0, 1])), QPointF(float(arrow[1, 0]), float(arrow[1, 1])))
        if self.enable_debug_overlays and self.marker_cut_direction is not None:
            end = self.marker_point + self.marker_cut_direction * length
            arrow = self._project(np.vstack([self.marker_point, end]))
            painter.setPen(QPen(QColor(255, 190, 60), 2))
            painter.drawLine(QPointF(float(arrow[0, 0]), float(arrow[0, 1])), QPointF(float(arrow[1, 0]), float(arrow[1, 1])))
        if self.enable_debug_overlays and self.marker_cutter_center is not None:
            center_screen = self._project(self.marker_cutter_center.reshape((1, 3)))[0]
            painter.setPen(QPen(QColor(255, 120, 220), 2))
            painter.setBrush(QColor(255, 120, 220, 180))
            painter.drawEllipse(QPointF(float(center_screen[0]), float(center_screen[1])), 4, 4)

    def _draw_axes(self, painter: QPainter) -> None:
        origin = np.array([[-0.45, -0.42, 0.0]], dtype=float)
        size = min(self.width(), self.height()) * 0.12
        base_x = 56.0
        base_y = float(self.height()) - 56.0
        rot = self._rotation_matrix()
        axes = [
            (np.array([1.0, 0.0, 0.0]) @ rot.T, QColor(220, 90, 90), "X"),
            (np.array([0.0, 1.0, 0.0]) @ rot.T, QColor(100, 210, 120), "Y"),
            (np.array([0.0, 0.0, 1.0]) @ rot.T, QColor(100, 150, 240), "Z"),
        ]
        for vector, color, label in axes:
            end_x = base_x + vector[0] * size
            end_y = base_y - vector[1] * size
            painter.setPen(QPen(color, 2))
            painter.drawLine(QPointF(base_x, base_y), QPointF(float(end_x), float(end_y)))
            painter.drawText(QPointF(float(end_x + 4), float(end_y - 4)), label)

    def _project(self, points: np.ndarray) -> np.ndarray:
        rot = self._rotation_matrix()
        view = (points - self.center) @ rot.T
        scale = self._screen_scale()
        x = view[:, 0] * scale + self.width() * 0.5
        y = -view[:, 1] * scale + self.height() * 0.5
        return np.column_stack([x, y, view[:, 2]])

    def _screen_ray(self, x: float, y: float) -> tuple[np.ndarray, np.ndarray]:
        rot = self._rotation_matrix()
        scale = self._screen_scale()
        vx = (x - self.width() * 0.5) / scale
        vy = -(y - self.height() * 0.5) / scale
        distance = self.diagonal * 3.0
        origin_view = np.array([vx, vy, -distance], dtype=float)
        direction_view = np.array([0.0, 0.0, 1.0], dtype=float)
        origin = self.center + origin_view @ rot
        direction = normalize(direction_view @ rot)
        return origin, direction

    def _pan_view(self, dx: float, dy: float) -> None:
        rot = self._rotation_matrix()
        scale = self._screen_scale()
        if scale <= 1e-9:
            return
        right = rot[0]
        up = rot[1]
        self.center += right * (-dx / scale) + up * (dy / scale)

    def _screen_to_world_on_view_plane(self, x: float, y: float) -> np.ndarray:
        rot = self._rotation_matrix()
        scale = self._screen_scale()
        vx = (x - self.width() * 0.5) / scale
        vy = -(y - self.height() * 0.5) / scale
        return self.center + np.array([vx, vy, 0.0], dtype=float) @ rot

    def _screen_scale(self) -> float:
        return min(self.width(), self.height()) * 0.72 / max(self.diagonal, 1e-9) * self.zoom

    def _orbit_view(self, dx: float, dy: float) -> None:
        self.yaw += dx * CAMERA_ROTATION_SPEED
        self.pitch += dy * CAMERA_ROTATION_SPEED
        self._normalize_camera_angles()

    def _rotation_matrix(self) -> np.ndarray:
        yaw, pitch = self._normalized_camera_angles(self.yaw, self.pitch)
        cy = cos(yaw)
        sy = sin(yaw)
        cp = cos(pitch)
        sp = sin(pitch)
        forward = normalize([sy * cp, cy * cp, sp])
        world_up = np.array([0.0, 0.0, 1.0], dtype=float)
        right = np.cross(forward, world_up)
        if float(np.linalg.norm(right)) <= 1e-9:
            right = np.array([cy, -sy, 0.0], dtype=float)
        right = normalize(right)
        up = normalize(np.cross(right, forward))
        return np.vstack([right, up, forward])

    def _normalize_camera_angles(self) -> None:
        self.yaw, self.pitch = self._normalized_camera_angles(self.yaw, self.pitch)

    def _normalized_camera_angles(self, yaw: float, pitch: float) -> tuple[float, float]:
        yaw = float(yaw)
        pitch = float(pitch)
        half_pi = pi / 2.0
        while pitch > half_pi:
            pitch = pi - pitch
            yaw += pi
        while pitch < -half_pi:
            pitch = -pi - pitch
            yaw += pi
        pitch = max(-MAX_CAMERA_PITCH, min(MAX_CAMERA_PITCH, pitch))
        yaw = ((yaw + pi) % (2.0 * pi)) - pi
        return yaw, pitch


def _ray_triangle_intersection(origin: np.ndarray, direction: np.ndarray, tri: np.ndarray) -> tuple[float, np.ndarray] | None:
    eps = 1e-9
    v0, v1, v2 = tri
    edge1 = v1 - v0
    edge2 = v2 - v0
    h = np.cross(direction, edge2)
    a = float(np.dot(edge1, h))
    if -eps < a < eps:
        return None
    f = 1.0 / a
    s = origin - v0
    u = f * float(np.dot(s, h))
    if u < -eps or u > 1.0 + eps:
        return None
    q = np.cross(s, edge1)
    v = f * float(np.dot(direction, q))
    if v < -eps or u + v > 1.0 + eps:
        return None
    t = f * float(np.dot(edge2, q))
    if t < eps:
        return None
    return t, origin + direction * t


def _edge_key(a: int, b: int) -> tuple[int, int]:
    return (a, b) if a < b else (b, a)


def _edge_connected_smooth_faces(
    vertex_index: int,
    start_face: int,
    start_normal: np.ndarray,
    face_corner_edges: list[list[tuple[tuple[int, int], tuple[int, int]]]],
    edge_faces: dict[tuple[int, int], list[int]],
    face_normals: np.ndarray,
    crease_cos: float,
    faces: np.ndarray,
) -> np.ndarray:
    selected: list[int] = []
    visited = {int(start_face)}
    stack = [int(start_face)]

    while stack:
        face_index = stack.pop()
        selected.append(face_index)
        face = faces[face_index]
        corners = np.flatnonzero(face == vertex_index)
        for corner in corners:
            for edge in face_corner_edges[face_index][int(corner)]:
                for neighbor in edge_faces.get(edge, []):
                    neighbor = int(neighbor)
                    if neighbor in visited:
                        continue
                    if float(np.dot(face_normals[neighbor], start_normal)) < crease_cos:
                        continue
                    visited.add(neighbor)
                    stack.append(neighbor)

    return np.asarray(selected, dtype=np.int64)

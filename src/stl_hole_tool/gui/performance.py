from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter

import numpy as np

from stl_hole_tool.mesh import Mesh, normalize, triangle_normals
from stl_hole_tool.shapes import Cutter


@dataclass(frozen=True)
class GuiPerformanceSettings:
    display_triangle_limit: int = 30000
    interactive_triangle_limit: int = 60000
    raycast_triangle_limit: int = 200000
    preview_segments: int = 32
    execution_segments: int = 96
    execution_segments_per_turn: int = 32
    thread_execution_segments_per_turn: int = 12
    thread_display_triangle_limit: int = 60000
    render_resolution_scale: float = 0.7
    interactive_render_resolution_scale: float = 0.35
    depth_buffer_triangle_limit: int = 10000
    execution_max_subdivisions: int = 5
    max_boolean_seconds: float = 120.0
    max_memory_gb: float = 4.0
    enable_debug_overlays: bool = False
    enable_detailed_diagnostics: bool = False
    log_max_lines: int = 500


class PerfTimer:
    def __init__(self) -> None:
        self.start = perf_counter()

    def ms(self) -> float:
        return (perf_counter() - self.start) * 1000.0


def quick_mesh_summary(mesh: Mesh) -> dict[str, object]:
    lo, hi = mesh.bounds()
    size = hi - lo
    return {
        "vertices": int(len(mesh.vertices)),
        "triangles": int(len(mesh.faces)),
        "bbox_min_mm": [float(v) for v in lo],
        "bbox_max_mm": [float(v) for v in hi],
        "bbox_size_mm": [float(v) for v in size],
        "estimated_size_mm": float(np.max(size)) if len(size) else 0.0,
    }


def downsample_mesh_faces(mesh: Mesh, limit: int, priority_faces: np.ndarray | None = None) -> tuple[Mesh, bool]:
    face_count = len(mesh.faces)
    if face_count <= limit:
        return mesh, False
    if priority_faces is None:
        indices = _sample_indices(np.arange(face_count, dtype=np.int64), limit)
    else:
        priority = np.flatnonzero(np.asarray(priority_faces, dtype=bool))
        if len(priority) == 0:
            indices = _sample_indices(np.arange(face_count, dtype=np.int64), limit)
        else:
            remaining = np.setdiff1d(np.arange(face_count, dtype=np.int64), priority, assume_unique=True)
            priority_budget = min(len(priority), max(1, int(limit * 0.65)))
            if len(priority) <= max(1, int(limit * 0.35)):
                priority_budget = len(priority)
            global_budget = max(0, limit - priority_budget)
            priority_sample = _sample_indices(priority, priority_budget)
            global_sample = _sample_indices(remaining, global_budget) if len(remaining) else np.zeros(0, dtype=np.int64)
            indices = np.unique(np.concatenate([priority_sample, global_sample]))
            if len(indices) < limit:
                unused = np.setdiff1d(np.arange(face_count, dtype=np.int64), indices, assume_unique=False)
                fill = _sample_indices(unused, limit - len(indices)) if len(unused) else np.zeros(0, dtype=np.int64)
                indices = np.unique(np.concatenate([indices, fill]))
            if len(indices) > limit:
                indices = _sample_indices(np.sort(indices), limit)
            indices = np.sort(indices)
    display = Mesh(mesh.vertices, mesh.faces[indices].copy())
    return display, True


def _sample_indices(indices: np.ndarray, count: int) -> np.ndarray:
    if count <= 0 or len(indices) == 0:
        return np.zeros(0, dtype=np.int64)
    if len(indices) <= count:
        return np.asarray(indices, dtype=np.int64)
    positions = np.linspace(0, len(indices) - 1, count, dtype=np.int64)
    return np.asarray(indices, dtype=np.int64)[positions]


def cutter_priority_faces(mesh: Mesh, cutter: Cutter) -> np.ndarray:
    if len(mesh.faces) == 0:
        return np.zeros(0, dtype=bool)
    centroids = mesh.vertices[mesh.faces].mean(axis=1)
    distances = np.abs(cutter.signed_distance_points(centroids))
    margin = _cutter_priority_margin(cutter)
    return distances <= margin


def _cutter_priority_margin(cutter: Cutter) -> float:
    summary = cutter.summary()
    width = 1.0
    for key in ("diameter_mm", "major_diameter_mm", "across_flats_mm"):
        if key in summary:
            width = max(width, float(summary[key]))
            break
    return max(0.8, width * 0.6)


class RaycastCache:
    def __init__(self, mesh: Mesh, limit: int) -> None:
        face_count = len(mesh.faces)
        if face_count > limit:
            self.face_indices = np.linspace(0, face_count - 1, limit, dtype=np.int64)
        else:
            self.face_indices = np.arange(face_count, dtype=np.int64)
        self.triangles = mesh.vertices[mesh.faces[self.face_indices]].astype(float, copy=True)
        self.normals = triangle_normals(self.triangles)
        self.bounds_min = self.triangles.min(axis=1)
        self.bounds_max = self.triangles.max(axis=1)

    @property
    def triangle_count(self) -> int:
        return int(len(self.triangles))

    def pick(self, origin: np.ndarray, direction: np.ndarray) -> tuple[int, np.ndarray, np.ndarray] | None:
        if len(self.triangles) == 0:
            return None
        direction = normalize(direction)
        best_t = np.inf
        best_local = -1
        chunk = 65536

        for start in range(0, len(self.triangles), chunk):
            stop = min(start + chunk, len(self.triangles))
            tri = self.triangles[start:stop]
            hit_indices, hits_t = _ray_triangle_hits_vectorized(origin, direction, tri)
            if hits_t.size == 0:
                continue
            local_min = int(np.argmin(hits_t))
            t = float(hits_t[local_min])
            if t < best_t:
                best_t = t
                best_local = start + int(hit_indices[local_min])

        if best_local < 0 or not np.isfinite(best_t):
            return None
        point = origin + direction * best_t
        normal = self.normals[best_local]
        if float(np.linalg.norm(normal)) <= 1e-12:
            return None
        if float(np.dot(normal, direction)) > 0.0:
            normal = -normal
        return int(self.face_indices[best_local]), point, normal


def _ray_triangle_hits_vectorized(origin: np.ndarray, direction: np.ndarray, tri: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    eps = 1e-9
    v0 = tri[:, 0]
    edge1 = tri[:, 1] - v0
    edge2 = tri[:, 2] - v0
    h = np.cross(np.broadcast_to(direction, edge2.shape), edge2)
    a = np.einsum("ij,ij->i", edge1, h)
    valid = np.abs(a) > eps
    f = np.zeros_like(a)
    f[valid] = 1.0 / a[valid]
    s = origin - v0
    u = f * np.einsum("ij,ij->i", s, h)
    q = np.cross(s, edge1)
    v = f * np.einsum("j,ij->i", direction, q)
    t = f * np.einsum("ij,ij->i", edge2, q)
    mask = valid & (u >= -eps) & (u <= 1.0 + eps) & (v >= -eps) & ((u + v) <= 1.0 + eps) & (t > eps)
    hit_indices = np.flatnonzero(mask)
    return hit_indices, t[hit_indices]

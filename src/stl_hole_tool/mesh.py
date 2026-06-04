from __future__ import annotations

from dataclasses import dataclass
from math import sqrt
from typing import Iterable

import numpy as np


EPS = 1e-9


@dataclass
class Mesh:
    vertices: np.ndarray
    faces: np.ndarray

    def __post_init__(self) -> None:
        self.vertices = np.asarray(self.vertices, dtype=float)
        self.faces = np.asarray(self.faces, dtype=np.int64)
        if self.vertices.ndim != 2 or self.vertices.shape[1] != 3:
            raise ValueError("vertices must have shape (n, 3)")
        if self.faces.ndim != 2 or self.faces.shape[1] != 3:
            raise ValueError("faces must have shape (m, 3)")

    @property
    def triangles(self) -> np.ndarray:
        return self.vertices[self.faces]

    def scaled(self, factor: float) -> "Mesh":
        return Mesh(self.vertices * float(factor), self.faces.copy())

    def bounds(self) -> tuple[np.ndarray, np.ndarray]:
        if len(self.vertices) == 0:
            zero = np.zeros(3, dtype=float)
            return zero, zero
        return self.vertices.min(axis=0), self.vertices.max(axis=0)

    def diagonal_length(self) -> float:
        lo, hi = self.bounds()
        return float(np.linalg.norm(hi - lo))

    @classmethod
    def from_triangles(cls, triangles: np.ndarray, merge_tol: float = 1e-8) -> "Mesh":
        triangles = np.asarray(triangles, dtype=float)
        if triangles.size == 0:
            return cls(np.zeros((0, 3), dtype=float), np.zeros((0, 3), dtype=np.int64))
        if triangles.ndim != 3 or triangles.shape[1:] != (3, 3):
            raise ValueError("triangles must have shape (n, 3, 3)")

        vertices: list[np.ndarray] = []
        faces: list[list[int]] = []
        index: dict[tuple[int, int, int], int] = {}
        inv_tol = 1.0 / merge_tol

        for tri in triangles:
            face: list[int] = []
            for point in tri:
                key = tuple(np.round(point * inv_tol).astype(np.int64).tolist())
                existing = index.get(key)
                if existing is None:
                    existing = len(vertices)
                    index[key] = existing
                    vertices.append(np.array(point, dtype=float))
                face.append(existing)
            if face[0] != face[1] and face[1] != face[2] and face[2] != face[0]:
                faces.append(face)

        return cls(np.array(vertices, dtype=float), np.array(faces, dtype=np.int64))


def normalize(vector: Iterable[float]) -> np.ndarray:
    arr = np.asarray(vector, dtype=float)
    norm = float(np.linalg.norm(arr))
    if norm < EPS:
        raise ValueError("zero-length vector is not allowed")
    return arr / norm


def triangle_normals(triangles: np.ndarray) -> np.ndarray:
    edges_a = triangles[:, 1] - triangles[:, 0]
    edges_b = triangles[:, 2] - triangles[:, 0]
    normals = np.cross(edges_a, edges_b)
    lengths = np.linalg.norm(normals, axis=1)
    good = lengths > EPS
    result = np.zeros_like(normals)
    result[good] = normals[good] / lengths[good, None]
    return result


def triangle_areas(triangles: np.ndarray) -> np.ndarray:
    edges_a = triangles[:, 1] - triangles[:, 0]
    edges_b = triangles[:, 2] - triangles[:, 0]
    return 0.5 * np.linalg.norm(np.cross(edges_a, edges_b), axis=1)


def mesh_diagnostics(mesh: Mesh) -> dict[str, object]:
    triangles = mesh.triangles
    areas = triangle_areas(triangles) if len(triangles) else np.array([], dtype=float)
    lo, hi = mesh.bounds()
    edge_counts: dict[tuple[int, int], int] = {}
    oriented_counts: dict[tuple[int, int], int] = {}

    for face in mesh.faces:
        for a, b in ((face[0], face[1]), (face[1], face[2]), (face[2], face[0])):
            key = (int(min(a, b)), int(max(a, b)))
            edge_counts[key] = edge_counts.get(key, 0) + 1
            oriented_counts[(int(a), int(b))] = oriented_counts.get((int(a), int(b)), 0) + 1

    boundary_edges = sum(1 for count in edge_counts.values() if count == 1)
    nonmanifold_edges = sum(1 for count in edge_counts.values() if count > 2)
    duplicated_oriented_edges = sum(1 for count in oriented_counts.values() if count > 1)

    return {
        "vertices": int(len(mesh.vertices)),
        "triangles": int(len(mesh.faces)),
        "surface_area_mm2": float(areas.sum()),
        "degenerate_triangles": int(np.count_nonzero(areas <= EPS)),
        "boundary_edges": int(boundary_edges),
        "nonmanifold_edges": int(nonmanifold_edges),
        "duplicated_oriented_edges": int(duplicated_oriented_edges),
        "bbox_min_mm": [float(v) for v in lo],
        "bbox_max_mm": [float(v) for v in hi],
        "bbox_size_mm": [float(v) for v in (hi - lo)],
    }


def points_inside_mesh(points: np.ndarray, mesh_triangles: np.ndarray) -> np.ndarray:
    points = np.asarray(points, dtype=float)
    triangles = np.asarray(mesh_triangles, dtype=float)
    if len(points) == 0:
        return np.zeros(0, dtype=bool)
    if len(triangles) == 0:
        return np.zeros(len(points), dtype=bool)

    direction = normalize([1.0, 0.371390676354, 0.12731948912])
    v0 = triangles[:, 0]
    e1 = triangles[:, 1] - v0
    e2 = triangles[:, 2] - v0
    h = np.cross(np.broadcast_to(direction, e2.shape), e2)
    a = np.einsum("ij,ij->i", e1, h)
    valid_a = np.abs(a) > 1e-10
    inside = np.zeros(len(points), dtype=bool)

    for index, point in enumerate(points):
        s = point - v0
        f = np.zeros_like(a)
        f[valid_a] = 1.0 / a[valid_a]
        u = f * np.einsum("ij,ij->i", s, h)
        q = np.cross(s, e1)
        v = f * np.einsum("j,ij->i", direction, q)
        t = f * np.einsum("ij,ij->i", e2, q)
        hits = valid_a & (u >= -1e-9) & (v >= -1e-9) & ((u + v) <= 1.0 + 1e-9) & (t > 1e-9)
        inside[index] = (int(np.count_nonzero(hits)) % 2) == 1

    return inside


def cube_mesh(size_mm: float = 20.0) -> Mesh:
    half = size_mm / 2.0
    vertices = np.array(
        [
            [-half, -half, -half],
            [half, -half, -half],
            [half, half, -half],
            [-half, half, -half],
            [-half, -half, half],
            [half, -half, half],
            [half, half, half],
            [-half, half, half],
        ],
        dtype=float,
    )
    faces = np.array(
        [
            [0, 2, 1],
            [0, 3, 2],
            [4, 5, 6],
            [4, 6, 7],
            [0, 1, 5],
            [0, 5, 4],
            [1, 2, 6],
            [1, 6, 5],
            [2, 3, 7],
            [2, 7, 6],
            [3, 0, 4],
            [3, 4, 7],
        ],
        dtype=np.int64,
    )
    return Mesh(vertices, faces)


def sphere_mesh(radius_mm: float = 15.0, lat_steps: int = 18, lon_steps: int = 36) -> Mesh:
    vertices: list[list[float]] = [[0.0, 0.0, radius_mm], [0.0, 0.0, -radius_mm]]
    for i in range(1, lat_steps):
        phi = np.pi * i / lat_steps
        z = radius_mm * np.cos(phi)
        r = radius_mm * np.sin(phi)
        for j in range(lon_steps):
            theta = 2.0 * np.pi * j / lon_steps
            vertices.append([r * np.cos(theta), r * np.sin(theta), z])

    faces: list[list[int]] = []
    north = 0
    south = 1

    def ring_index(i: int, j: int) -> int:
        return 2 + (i - 1) * lon_steps + (j % lon_steps)

    for j in range(lon_steps):
        faces.append([north, ring_index(1, j), ring_index(1, j + 1)])
    for i in range(1, lat_steps - 1):
        for j in range(lon_steps):
            a = ring_index(i, j)
            b = ring_index(i, j + 1)
            c = ring_index(i + 1, j + 1)
            d = ring_index(i + 1, j)
            faces.append([a, d, c])
            faces.append([a, c, b])
    last = lat_steps - 1
    for j in range(lon_steps):
        faces.append([south, ring_index(last, j + 1), ring_index(last, j)])

    return Mesh(np.array(vertices, dtype=float), np.array(faces, dtype=np.int64))


def remove_degenerate_triangles(triangles: np.ndarray, area_tol: float = 1e-8) -> np.ndarray:
    if len(triangles) == 0:
        return triangles.reshape((0, 3, 3))
    areas = triangle_areas(triangles)
    return triangles[areas > area_tol]


def regular_ngon_points(radius: float, count: int, start_angle: float = 0.0) -> np.ndarray:
    angles = start_angle + np.arange(count, dtype=float) * 2.0 * np.pi / count
    return np.column_stack([radius * np.cos(angles), radius * np.sin(angles)])


def vector_sqrt3() -> float:
    return sqrt(3.0)

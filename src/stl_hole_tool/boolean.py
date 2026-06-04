from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .mesh import Mesh, points_inside_mesh, remove_degenerate_triangles
from .shapes import Cutter


@dataclass
class BooleanResult:
    mesh: Mesh
    summary: dict[str, object]


def subtract_cutter(
    mesh: Mesh,
    cutter: Cutter,
    max_edge_mm: float | None = None,
    max_subdivisions: int = 6,
) -> BooleanResult:
    input_triangles = mesh.triangles
    target_edge = float(max_edge_mm) if max_edge_mm else _auto_target_edge(cutter)
    target_edge = max(0.05, target_edge)

    if len(input_triangles):
        initial_max_edges = _max_edge_lengths(input_triangles)
        near_mask = _near_cutter_mask(input_triangles, cutter, initial_max_edges)
        far_triangles = input_triangles[~near_mask]
        refined_triangles = _refine_triangles(input_triangles[near_mask], cutter, target_edge, max_subdivisions)
    else:
        far_triangles = np.zeros((0, 3, 3), dtype=float)
        refined_triangles = np.zeros((0, 3, 3), dtype=float)
    kept: list[np.ndarray] = []
    clipped_count = 0
    removed_count = 0

    for tri in refined_triangles:
        clipped = _clip_triangle_outside(tri, cutter)
        if not clipped:
            removed_count += 1
            continue
        if len(clipped) != 1 or not np.allclose(clipped[0], tri):
            clipped_count += 1
        kept.extend(clipped)

    near_kept_triangles = np.array(kept, dtype=float).reshape((-1, 3, 3)) if kept else np.zeros((0, 3, 3), dtype=float)
    kept_triangles = np.concatenate([far_triangles, near_kept_triangles], axis=0)
    kept_triangles = remove_degenerate_triangles(kept_triangles)

    cutter_surface = cutter.surface_triangles()
    added_surface = _select_cutter_surface_inside_original(cutter_surface, input_triangles, cutter)
    if len(added_surface):
        added_surface = added_surface[:, [0, 2, 1], :]

    output_triangles = np.concatenate([kept_triangles, added_surface], axis=0)
    output_triangles = remove_degenerate_triangles(output_triangles)
    output_mesh = Mesh.from_triangles(output_triangles)

    return BooleanResult(
        output_mesh,
        {
            "input_triangles": int(len(input_triangles)),
            "refined_triangles": int(len(far_triangles) + len(refined_triangles)),
            "clipped_or_changed_triangles": int(clipped_count),
            "removed_triangles": int(removed_count),
            "added_cutter_surface_triangles": int(len(added_surface)),
            "output_triangles": int(len(output_mesh.faces)),
            "target_edge_mm": float(target_edge),
            "max_subdivisions": int(max_subdivisions),
        },
    )


def _select_cutter_surface_inside_original(cutter_surface: np.ndarray, input_triangles: np.ndarray, cutter: Cutter) -> np.ndarray:
    if len(cutter_surface) == 0:
        return np.zeros((0, 3, 3), dtype=float)
    if cutter.summary().get("type") == "hex-nut":
        vertex_inside = points_inside_mesh(cutter_surface.reshape((-1, 3)), input_triangles).reshape((-1, 3))
        return cutter_surface[vertex_inside.all(axis=1)]
    centroids = cutter_surface.mean(axis=1)
    inside_original = points_inside_mesh(centroids, input_triangles)
    return cutter_surface[inside_original]


def _auto_target_edge(cutter: Cutter) -> float:
    summary = cutter.summary()
    if "pitch_mm" in summary:
        return max(0.08, float(summary["pitch_mm"]) / 3.0)
    if "diameter_mm" in summary:
        return max(0.1, float(summary["diameter_mm"]) / 10.0)
    if "across_flats_mm" in summary:
        return max(0.1, float(summary["across_flats_mm"]) / 10.0)
    return 0.5


def _refine_triangles(
    triangles: np.ndarray,
    cutter: Cutter,
    target_edge_mm: float,
    max_subdivisions: int,
) -> np.ndarray:
    refined: list[np.ndarray] = []
    stack: list[tuple[np.ndarray, int]] = [(tri, 0) for tri in triangles]

    while stack:
        tri, depth = stack.pop()
        max_edge = _max_edge_length(tri)
        if depth >= max_subdivisions or max_edge <= target_edge_mm or not _near_cutter(tri, cutter, max_edge):
            refined.append(tri)
            continue
        stack.extend((child, depth + 1) for child in _split_triangle(tri))

    return np.array(refined, dtype=float).reshape((-1, 3, 3)) if refined else np.zeros((0, 3, 3), dtype=float)


def _near_cutter(tri: np.ndarray, cutter: Cutter, max_edge: float) -> bool:
    centroid = tri.mean(axis=0)
    midpoints = np.array([(tri[0] + tri[1]) * 0.5, (tri[1] + tri[2]) * 0.5, (tri[2] + tri[0]) * 0.5])
    samples = np.vstack([tri, centroid, midpoints])
    distances = cutter.signed_distance_points(samples)
    if np.any(distances <= 0.0):
        return True
    return float(distances.min()) <= max_edge * 0.75


def _near_cutter_mask(triangles: np.ndarray, cutter: Cutter, max_edges: np.ndarray) -> np.ndarray:
    if len(triangles) == 0:
        return np.zeros(0, dtype=bool)
    centroids = triangles.mean(axis=1)
    midpoints = np.stack(
        [
            (triangles[:, 0] + triangles[:, 1]) * 0.5,
            (triangles[:, 1] + triangles[:, 2]) * 0.5,
            (triangles[:, 2] + triangles[:, 0]) * 0.5,
        ],
        axis=1,
    )
    samples = np.concatenate([triangles, centroids[:, None, :], midpoints], axis=1)
    distances = cutter.signed_distance_points(samples.reshape((-1, 3))).reshape((len(triangles), -1))
    return np.any(distances <= 0.0, axis=1) | (distances.min(axis=1) <= max_edges * 0.75)


def _split_triangle(tri: np.ndarray) -> list[np.ndarray]:
    a, b, c = tri
    ab = (a + b) * 0.5
    bc = (b + c) * 0.5
    ca = (c + a) * 0.5
    return [
        np.array([a, ab, ca], dtype=float),
        np.array([ab, b, bc], dtype=float),
        np.array([ca, bc, c], dtype=float),
        np.array([ab, bc, ca], dtype=float),
    ]


def _max_edge_length(tri: np.ndarray) -> float:
    return float(
        max(
            np.linalg.norm(tri[1] - tri[0]),
            np.linalg.norm(tri[2] - tri[1]),
            np.linalg.norm(tri[0] - tri[2]),
        )
    )


def _max_edge_lengths(triangles: np.ndarray) -> np.ndarray:
    if len(triangles) == 0:
        return np.zeros(0, dtype=float)
    edge01 = np.linalg.norm(triangles[:, 1] - triangles[:, 0], axis=1)
    edge12 = np.linalg.norm(triangles[:, 2] - triangles[:, 1], axis=1)
    edge20 = np.linalg.norm(triangles[:, 0] - triangles[:, 2], axis=1)
    return np.maximum.reduce([edge01, edge12, edge20])


def _clip_triangle_outside(tri: np.ndarray, cutter: Cutter) -> list[np.ndarray]:
    distances = cutter.signed_distance_points(tri)
    outside = distances > 1e-9
    if np.all(outside):
        return [tri]
    if not np.any(outside):
        return []

    polygon = [tri[0], tri[1], tri[2]]
    values = [float(distances[0]), float(distances[1]), float(distances[2])]
    clipped: list[np.ndarray] = []

    for i in range(len(polygon)):
        current = polygon[i]
        previous = polygon[i - 1]
        current_d = values[i]
        previous_d = values[i - 1]
        current_out = current_d > 1e-9
        previous_out = previous_d > 1e-9

        if current_out != previous_out:
            denom = previous_d - current_d
            t = 0.5 if abs(denom) < 1e-12 else previous_d / denom
            t = min(1.0, max(0.0, t))
            clipped.append(previous + t * (current - previous))
        if current_out:
            clipped.append(current)

    if len(clipped) < 3:
        return []

    triangles: list[np.ndarray] = []
    anchor = clipped[0]
    for i in range(1, len(clipped) - 1):
        triangles.append(np.array([anchor, clipped[i], clipped[i + 1]], dtype=float))
    return triangles

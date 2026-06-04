from __future__ import annotations

from dataclasses import dataclass
from math import ceil, cos, pi, sin, sqrt

import numpy as np

from .mesh import normalize


@dataclass(frozen=True)
class Frame:
    origin: np.ndarray
    x_axis: np.ndarray
    y_axis: np.ndarray
    z_axis: np.ndarray

    @classmethod
    def from_origin_axis(cls, origin: np.ndarray, axis: np.ndarray) -> "Frame":
        z_axis = normalize(axis)
        helper = np.array([0.0, 0.0, 1.0], dtype=float)
        if abs(float(np.dot(helper, z_axis))) > 0.9:
            helper = np.array([0.0, 1.0, 0.0], dtype=float)
        x_axis = normalize(np.cross(helper, z_axis))
        y_axis = normalize(np.cross(z_axis, x_axis))
        return cls(np.asarray(origin, dtype=float), x_axis, y_axis, z_axis)

    def to_local(self, points: np.ndarray) -> np.ndarray:
        points = np.asarray(points, dtype=float)
        delta = points - self.origin
        return np.column_stack(
            [
                delta @ self.x_axis,
                delta @ self.y_axis,
                delta @ self.z_axis,
            ]
        )

    def to_world(self, local_points: np.ndarray) -> np.ndarray:
        local_points = np.asarray(local_points, dtype=float)
        return (
            self.origin
            + local_points[:, [0]] * self.x_axis
            + local_points[:, [1]] * self.y_axis
            + local_points[:, [2]] * self.z_axis
        )


class Cutter:
    label: str

    def signed_distance_points(self, points: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def surface_triangles(self) -> np.ndarray:
        raise NotImplementedError

    def summary(self) -> dict[str, object]:
        raise NotImplementedError


@dataclass
class CylinderCutter(Cutter):
    label: str
    frame: Frame
    radius_mm: float
    length_mm: float
    segments: int = 96
    include_bottom: bool = True
    length_segments: int = 1

    def signed_distance_points(self, points: np.ndarray) -> np.ndarray:
        local = self.frame.to_local(points)
        radial = np.linalg.norm(local[:, :2], axis=1)
        return np.maximum.reduce([radial - self.radius_mm, -local[:, 2], local[:, 2] - self.length_mm])

    def surface_triangles(self) -> np.ndarray:
        segments = max(12, int(self.segments))
        z_steps = max(1, int(self.length_segments))
        z_values = np.linspace(0.0, self.length_mm, z_steps + 1)
        rings = [_circle_ring(self.radius_mm, float(z), segments) for z in z_values]
        triangles: list[np.ndarray] = []
        for zi in range(z_steps):
            ring0 = rings[zi]
            ring1 = rings[zi + 1]
            for i in range(segments):
                j = (i + 1) % segments
                triangles.append(np.array([ring0[i], ring0[j], ring1[j]], dtype=float))
                triangles.append(np.array([ring0[i], ring1[j], ring1[i]], dtype=float))
        if self.include_bottom:
            center = np.array([0.0, 0.0, self.length_mm], dtype=float)
            ring1 = rings[-1]
            for i in range(segments):
                j = (i + 1) % segments
                triangles.append(np.array([center, ring1[i], ring1[j]], dtype=float))
        return self.frame.to_world(np.array(triangles, dtype=float).reshape((-1, 3))).reshape((-1, 3, 3))

    def summary(self) -> dict[str, object]:
        return {
            "type": self.label,
            "diameter_mm": 2.0 * self.radius_mm,
            "length_mm": self.length_mm,
            "segments": int(self.segments),
            "include_bottom": bool(self.include_bottom),
        }


@dataclass
class HexPrismCutter(Cutter):
    label: str
    frame: Frame
    across_flats_mm: float
    length_mm: float
    segments: int = 6
    include_bottom: bool = True
    rotation_deg: float = 30.0
    length_segments: int = 1

    def signed_distance_points(self, points: np.ndarray) -> np.ndarray:
        local = self.frame.to_local(points)
        apothem = self.across_flats_mm / 2.0
        angles = np.arange(6, dtype=float) * pi / 3.0
        normals = np.column_stack([np.cos(angles), np.sin(angles)])
        side_dist = np.max(local[:, :2] @ normals.T - apothem, axis=1)
        return np.maximum.reduce([side_dist, -local[:, 2], local[:, 2] - self.length_mm])

    def surface_triangles(self) -> np.ndarray:
        radius = (self.across_flats_mm / 2.0) / cos(pi / 6.0)
        start = self.rotation_deg * pi / 180.0
        poly = np.array([[radius * cos(start + i * pi / 3.0), radius * sin(start + i * pi / 3.0)] for i in range(6)])
        z_steps = max(1, int(self.length_segments))
        z_values = np.linspace(0.0, self.length_mm, z_steps + 1)
        rings = [np.column_stack([poly, np.full(6, z_value)]) for z_value in z_values]
        triangles: list[np.ndarray] = []
        for zi in range(z_steps):
            ring0 = rings[zi]
            ring1 = rings[zi + 1]
            for i in range(6):
                j = (i + 1) % 6
                triangles.append(np.array([ring0[i], ring0[j], ring1[j]], dtype=float))
                triangles.append(np.array([ring0[i], ring1[j], ring1[i]], dtype=float))
        if self.include_bottom:
            center = np.array([0.0, 0.0, self.length_mm], dtype=float)
            ring1 = rings[-1]
            for i in range(6):
                j = (i + 1) % 6
                triangles.append(np.array([center, ring1[i], ring1[j]], dtype=float))
        return self.frame.to_world(np.array(triangles, dtype=float).reshape((-1, 3))).reshape((-1, 3, 3))

    def summary(self) -> dict[str, object]:
        return {
            "type": self.label,
            "across_flats_mm": self.across_flats_mm,
            "length_mm": self.length_mm,
            "include_bottom": bool(self.include_bottom),
            "length_segments": int(self.length_segments),
        }


@dataclass
class ThreadCutter(Cutter):
    label: str
    frame: Frame
    major_diameter_mm: float
    pitch_mm: float
    length_mm: float
    radial_offset_mm: float = 0.15
    segments_per_turn: int = 32
    include_bottom: bool = True

    @property
    def major_radius_mm(self) -> float:
        return self.major_diameter_mm / 2.0 + self.radial_offset_mm

    @property
    def minor_radius_mm(self) -> float:
        thread_height = sqrt(3.0) * 0.5 * self.pitch_mm
        minor_diameter = max(self.major_diameter_mm - 1.25 * thread_height, self.major_diameter_mm * 0.35)
        return minor_diameter / 2.0 + self.radial_offset_mm

    def _boundary_radius(self, theta: np.ndarray, z_values: np.ndarray) -> np.ndarray:
        phase = np.mod((z_values / self.pitch_mm) - (theta / (2.0 * pi)), 1.0)
        triangular = 1.0 - np.abs(2.0 * phase - 1.0)
        return self.minor_radius_mm + (self.major_radius_mm - self.minor_radius_mm) * triangular

    def signed_distance_points(self, points: np.ndarray) -> np.ndarray:
        local = self.frame.to_local(points)
        theta = np.arctan2(local[:, 1], local[:, 0])
        radial = np.linalg.norm(local[:, :2], axis=1)
        boundary = self._boundary_radius(theta, local[:, 2])
        return np.maximum.reduce([radial - boundary, -local[:, 2], local[:, 2] - self.length_mm])

    def surface_triangles(self) -> np.ndarray:
        turns = max(1.0, self.length_mm / self.pitch_mm)
        z_steps = max(2, int(ceil(turns * max(12, self.segments_per_turn))))
        theta_steps = max(12, int(self.segments_per_turn))
        z_values = np.linspace(0.0, self.length_mm, z_steps + 1)
        theta_values = np.linspace(0.0, 2.0 * pi, theta_steps + 1)

        grid: list[list[np.ndarray]] = []
        for z in z_values:
            row: list[np.ndarray] = []
            for theta in theta_values[:-1]:
                radius = float(self._boundary_radius(np.array([theta]), np.array([z]))[0])
                row.append(np.array([radius * cos(theta), radius * sin(theta), z], dtype=float))
            grid.append(row)

        triangles: list[np.ndarray] = []
        for zi in range(z_steps):
            for ti in range(theta_steps):
                tj = (ti + 1) % theta_steps
                p00 = grid[zi][ti]
                p01 = grid[zi][tj]
                p10 = grid[zi + 1][ti]
                p11 = grid[zi + 1][tj]
                triangles.append(np.array([p00, p01, p11], dtype=float))
                triangles.append(np.array([p00, p11, p10], dtype=float))

        if self.include_bottom:
            center = np.array([0.0, 0.0, self.length_mm], dtype=float)
            bottom = grid[-1]
            for ti in range(theta_steps):
                tj = (ti + 1) % theta_steps
                triangles.append(np.array([center, bottom[ti], bottom[tj]], dtype=float))

        return self.frame.to_world(np.array(triangles, dtype=float).reshape((-1, 3))).reshape((-1, 3, 3))

    def summary(self) -> dict[str, object]:
        return {
            "type": self.label,
            "major_diameter_mm": self.major_diameter_mm,
            "pitch_mm": self.pitch_mm,
            "length_mm": self.length_mm,
            "radial_offset_mm": self.radial_offset_mm,
            "segments_per_turn": int(self.segments_per_turn),
            "minor_diameter_estimate_mm": 2.0 * self.minor_radius_mm,
        }


def _circle_ring(radius: float, z_value: float, segments: int) -> np.ndarray:
    angles = np.arange(segments, dtype=float) * 2.0 * pi / segments
    return np.column_stack(
        [
            radius * np.cos(angles),
            radius * np.sin(angles),
            np.full(segments, z_value, dtype=float),
        ]
    )

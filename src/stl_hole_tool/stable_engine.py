from __future__ import annotations

from dataclasses import dataclass
from math import ceil, cos, pi, sin, sqrt
import multiprocessing as mp
import queue
from pathlib import Path
from typing import Any

import numpy as np
import trimesh


THREADS_MM: dict[str, tuple[float, float]] = {
    "M1": (1.0, 0.25),
    "M1.2": (1.2, 0.25),
    "M1.4": (1.4, 0.30),
    "M1.6": (1.6, 0.35),
    "M2": (2.0, 0.40),
    "M2.5": (2.5, 0.45),
    "M3": (3.0, 0.50),
    "M4": (4.0, 0.70),
    "M5": (5.0, 0.80),
    "M6": (6.0, 1.00),
    "M8": (8.0, 1.25),
    "M10": (10.0, 1.50),
}


HEX_NUTS_MM: dict[str, tuple[float, float]] = {
    "M2": (4.0, 1.6),
    "M3": (5.5, 2.4),
    "M4": (7.0, 3.2),
    "M5": (8.0, 4.0),
    "M6": (10.0, 5.0),
    "M8": (13.0, 6.5),
}


@dataclass
class StableBooleanResult:
    mesh: trimesh.Trimesh
    summary: dict[str, Any]


def load_stl(path: str | Path) -> trimesh.Trimesh:
    loaded = trimesh.load_mesh(str(path), force="mesh", process=False)
    mesh = _as_mesh(loaded)
    if len(mesh.faces) == 0:
        raise ValueError("The STL contains no triangles.")
    return _repair_mesh(mesh, fill=True)


def save_stl(path: str | Path, mesh: trimesh.Trimesh) -> None:
    mesh.export(str(path), file_type="stl")


def mesh_summary(mesh: trimesh.Trimesh) -> dict[str, Any]:
    bounds = np.asarray(mesh.bounds, dtype=float)
    extents = np.asarray(mesh.extents, dtype=float)
    return {
        "vertices": int(len(mesh.vertices)),
        "faces": int(len(mesh.faces)),
        "bounds": bounds.tolist(),
        "extents": extents.tolist(),
        "diag": float(np.linalg.norm(extents)),
        "watertight": bool(getattr(mesh, "is_watertight", False)),
        "winding": bool(getattr(mesh, "is_winding_consistent", False)),
    }


def mesh_payload(mesh: trimesh.Trimesh, triangle_limit: int = 120_000) -> dict[str, Any]:
    faces = np.asarray(mesh.faces, dtype=np.int64)
    if len(faces) > triangle_limit:
        indices = np.linspace(0, len(faces) - 1, triangle_limit, dtype=np.int64)
        faces = faces[indices]
        reduced = True
    else:
        reduced = False
    triangles = np.asarray(mesh.vertices, dtype=np.float32)[faces].reshape((-1, 3))
    normals = _triangle_normals(triangles.reshape((-1, 3, 3))).astype(np.float32)
    normals = np.repeat(normals, 3, axis=0)
    return {
        "positions": np.round(triangles, 5).reshape(-1).tolist(),
        "normals": np.round(normals, 5).reshape(-1).tolist(),
        "triangleCount": int(len(faces)),
        "sourceTriangleCount": int(len(mesh.faces)),
        "reduced": reduced,
        "summary": mesh_summary(mesh),
    }


def cutter_payload(mesh: trimesh.Trimesh, spec: dict[str, Any], preview: bool = True) -> dict[str, Any]:
    cutter, summary = build_cutter(mesh, spec, preview=preview)
    payload = mesh_payload(cutter, triangle_limit=80_000)
    payload["cutterSummary"] = summary
    return payload


def apply_hole_in_process(mesh: trimesh.Trimesh, spec: dict[str, Any], timeout_seconds: float = 180.0) -> StableBooleanResult:
    ctx = mp.get_context("spawn")
    output = ctx.Queue()
    process = ctx.Process(
        target=_boolean_worker,
        args=(
            np.asarray(mesh.vertices, dtype=np.float64),
            np.asarray(mesh.faces, dtype=np.int64),
            dict(spec),
            output,
        ),
    )
    process.start()
    try:
        status, payload = output.get(timeout=float(timeout_seconds))
    except queue.Empty as exc:
        process.terminate()
        process.join(2.0)
        if process.is_alive():
            process.kill()
        raise TimeoutError(f"Boolean operation timed out after {timeout_seconds:.0f} seconds.") from exc
    finally:
        process.join(2.0)

    if status != "ok":
        raise RuntimeError(str(payload))
    vertices, faces, summary = payload
    result = trimesh.Trimesh(vertices=np.asarray(vertices, dtype=float), faces=np.asarray(faces, dtype=np.int64), process=False)
    return StableBooleanResult(_repair_mesh(result, fill=False), summary)


def apply_hole(mesh: trimesh.Trimesh, spec: dict[str, Any]) -> StableBooleanResult:
    before = mesh_summary(mesh)
    repaired_input = _repair_mesh(mesh.copy(), fill=True)
    cutter, cutter_summary = build_cutter(repaired_input, spec, preview=False)
    fallback_reason = None
    engine = "trimesh.boolean.manifold"
    try:
        result = _run_boolean_difference(repaired_input, cutter)
        result = _repair_mesh(result, fill=False)
        if len(result.faces) == 0:
            raise RuntimeError("manifold returned an empty mesh")
    except Exception as exc:
        fallback_reason = str(exc)
        result = _fallback_local_clip(mesh, spec)
        engine = "fallback.local-sdf"
    after = mesh_summary(result)
    if len(result.faces) == 0:
        raise RuntimeError("The processed mesh became empty, so the operation was rolled back.")
    return StableBooleanResult(
        result,
        {
            "engine": engine,
            "fallbackReason": fallback_reason,
            "before": before,
            "after": after,
            "cutter": cutter_summary,
        },
    )


def build_cutter(mesh: trimesh.Trimesh, spec: dict[str, Any], preview: bool = False) -> tuple[trimesh.Trimesh, dict[str, Any]]:
    hole_type = str(spec.get("holeType", "round"))
    point = _vec(spec.get("point"), "click position")
    normal = _safe_unit(_vec(spec.get("normal"), "normal"), np.array([0.0, 0.0, 1.0]))
    axis = _safe_unit(-normal, np.array([0.0, 0.0, -1.0]))
    through = bool(spec.get("through", False))
    clearance = float(spec.get("clearance", 0.0))
    depth = max(0.01, float(spec.get("depth", 8.0)))
    diag = max(float(np.linalg.norm(mesh.extents)), 1.0)

    if hole_type == "hex-nut":
        size = str(spec.get("size", "M3"))
        nominal_flat, default_depth = HEX_NUTS_MM.get(size, HEX_NUTS_MM["M3"])
        flat_to_flat = max(0.1, float(spec.get("flatToFlat", nominal_flat)) + clearance)
        depth = max(0.01, float(spec.get("depth", default_depth)))
        radius = flat_to_flat / sqrt(3.0)
        sections = 6
        label = f"{size} hex nut pocket"
        cutter = _cylinder_cutter(point, axis, radius, depth, diag, through, sections, rotate_degrees=30.0)
        summary = {"type": hole_type, "label": label, "flatToFlat": flat_to_flat, "depth": depth, "sections": sections}
    elif hole_type == "metric-thread":
        size = str(spec.get("size", "M3"))
        major, pitch = THREADS_MM.get(size, THREADS_MM["M3"])
        radial = max(0.0, float(spec.get("threadRadialOffset", clearance if clearance else 0.10)))
        if preview:
            radius = max(0.05, major / 2.0 + radial)
            cutter = _cylinder_cutter(point, axis, radius, depth, diag, through, 48)
            summary = {"type": hole_type, "label": f"{size} thread preview", "major": major, "pitch": pitch, "radialOffset": radial, "preview": "simple-cylinder"}
        else:
            length, center = _feature_length_center(point, axis, depth, diag, major, through)
            cutter = _thread_cutter(size, length, radial)
            cutter.apply_transform(_orient_transform(center, axis))
            summary = {"type": hole_type, "label": f"{size} thread hole", "major": major, "pitch": pitch, "radialOffset": radial, "length": length}
    elif hole_type == "magnet":
        diameter = max(0.1, float(spec.get("diameter", 6.0)) + clearance)
        cutter = _cylinder_cutter(point, axis, diameter / 2.0, depth, diag, through, 72)
        summary = {"type": hole_type, "label": "magnet pocket", "diameter": diameter, "depth": depth}
    else:
        diameter = max(0.1, float(spec.get("diameter", 4.0)) + clearance)
        cutter = _cylinder_cutter(point, axis, diameter / 2.0, depth, diag, through, 72)
        summary = {"type": "round", "label": "round hole", "diameter": diameter, "depth": depth}
    return _repair_mesh(cutter, fill=False), summary


def _boolean_worker(vertices: np.ndarray, faces: np.ndarray, spec: dict[str, Any], output: Any) -> None:
    try:
        mesh = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
        result = apply_hole(mesh, spec)
        output.put(("ok", (np.asarray(result.mesh.vertices), np.asarray(result.mesh.faces), result.summary)))
    except Exception as exc:
        output.put(("error", str(exc)))


def _run_boolean_difference(mesh: trimesh.Trimesh, cutter: trimesh.Trimesh) -> trimesh.Trimesh:
    left = _repair_mesh(mesh, fill=True)
    right = _repair_mesh(cutter, fill=True)
    if not bool(getattr(left, "is_volume", False)) or not bool(getattr(right, "is_volume", False)):
        raise ValueError("Not all meshes are volumes after automatic repair.")
    result = trimesh.boolean.difference([left, right], engine="manifold", check_volume=True)
    return _as_mesh(result)


def _fallback_local_clip(mesh: trimesh.Trimesh, spec: dict[str, Any]) -> trimesh.Trimesh:
    from .engine import HoleSpec, apply_hole as apply_local_hole
    from .mesh import Mesh

    point = _vec(spec.get("point"), "click position")
    normal = _safe_unit(_vec(spec.get("normal"), "normal"), np.array([0.0, 0.0, 1.0]))
    axis = -normal
    hole_type = str(spec.get("holeType", "round"))
    local_type = {
        "round": "round",
        "hex-nut": "hex-nut",
        "metric-thread": "metric-thread",
        "magnet": "magnet",
    }.get(hole_type, "round")
    pitch = None
    size = str(spec.get("size", "M3"))
    if local_type == "metric-thread":
        _major, pitch = THREADS_MM.get(size, THREADS_MM["M3"])

    local_mesh = Mesh(np.asarray(mesh.vertices, dtype=float), np.asarray(mesh.faces, dtype=np.int64))
    local_spec = HoleSpec(
        hole_type=local_type,
        point=tuple(float(v) for v in point),
        normal=tuple(float(v) for v in axis),
        diameter_mm=float(spec.get("diameter", 4.0)),
        depth_mm=float(spec.get("depth", 8.0)),
        through=bool(spec.get("through", False)),
        size=size,
        pitch_mm=pitch,
        clearance_mm=float(spec.get("clearance", 0.0)),
        radial_offset_mm=float(spec.get("threadRadialOffset", 0.10)) if local_type == "metric-thread" else None,
        segments=72,
        segments_per_turn=16,
        max_subdivisions=5,
        through_from_entry=True,
        thread_geometry_mode="thread",
    )
    result = apply_local_hole(local_mesh, local_spec, run_diagnostics=False)
    fallback_mesh = trimesh.Trimesh(
        vertices=np.asarray(result.mesh.vertices, dtype=float),
        faces=np.asarray(result.mesh.faces, dtype=np.int64),
        process=False,
    )
    return _repair_mesh(fallback_mesh, fill=False)


def _as_mesh(value: Any) -> trimesh.Trimesh:
    if isinstance(value, trimesh.Scene):
        meshes = [geom for geom in value.geometry.values() if isinstance(geom, trimesh.Trimesh) and len(geom.faces)]
        if not meshes:
            return trimesh.Trimesh(vertices=np.zeros((0, 3)), faces=np.zeros((0, 3), dtype=np.int64), process=False)
        return trimesh.util.concatenate(meshes)
    if isinstance(value, trimesh.Trimesh):
        return value
    raise TypeError("The file could not be loaded as a mesh.")


def _repair_mesh(mesh: trimesh.Trimesh, fill: bool) -> trimesh.Trimesh:
    repaired = mesh.copy()
    for call in (
        lambda: repaired.process(validate=True),
        lambda: repaired.remove_unreferenced_vertices(),
        lambda: repaired.merge_vertices(),
        lambda: repaired.update_faces(repaired.nondegenerate_faces()) if hasattr(repaired, "nondegenerate_faces") else None,
        lambda: trimesh.repair.fix_normals(repaired),
        lambda: trimesh.repair.fix_inversion(repaired),
    ):
        try:
            call()
        except Exception:
            pass
    if fill:
        try:
            trimesh.repair.fill_holes(repaired)
        except Exception:
            pass
    try:
        if float(repaired.volume) < 0.0:
            repaired.invert()
    except Exception:
        pass
    return repaired


def _feature_length_center(
    point: np.ndarray,
    axis: np.ndarray,
    depth: float,
    diag: float,
    width: float,
    through: bool,
) -> tuple[float, np.ndarray]:
    overcut = max(0.6, float(width) * 0.55)
    if through:
        length = max(diag * 2.2, width * 4.0, depth) + overcut
        center = point + axis * (length * 0.5 - overcut)
    else:
        length = depth + overcut
        center = point + axis * (depth * 0.5 - overcut * 0.5)
    return float(length), center


def _cylinder_cutter(
    point: np.ndarray,
    axis: np.ndarray,
    radius: float,
    depth: float,
    diag: float,
    through: bool,
    sections: int,
    rotate_degrees: float = 0.0,
) -> trimesh.Trimesh:
    length, center = _feature_length_center(point, axis, depth, diag, radius * 2.0, through)
    cutter = trimesh.creation.cylinder(radius=float(radius), height=float(length), sections=max(6, int(sections)))
    if rotate_degrees:
        cutter.apply_transform(trimesh.transformations.rotation_matrix(np.deg2rad(rotate_degrees), [0, 0, 1]))
    cutter.apply_transform(_orient_transform(center, axis))
    return cutter


def _thread_cutter(size: str, length: float, radial_offset: float) -> trimesh.Trimesh:
    major, pitch = THREADS_MM.get(size, THREADS_MM["M3"])
    major_radius = major * 0.5 + radial_offset
    thread_height = sqrt(3.0) * 0.5 * pitch
    minor_radius = max(major - 1.25 * thread_height, major * 0.35) * 0.5 + radial_offset
    turns = max(1.0, length / pitch)
    z_steps = max(32, min(180, int(ceil(turns * 12))))
    theta_steps = 48
    vertices: list[list[float]] = []
    faces: list[list[int]] = []
    for zi in range(z_steps + 1):
        z = -length * 0.5 + length * zi / z_steps
        z_phase = (z + length * 0.5) / pitch
        for ti in range(theta_steps):
            theta = 2.0 * pi * ti / theta_steps
            phase = (z_phase - theta / (2.0 * pi)) % 1.0
            triangular = 1.0 - abs(2.0 * phase - 1.0)
            radius = minor_radius + (major_radius - minor_radius) * triangular
            vertices.append([radius * cos(theta), radius * sin(theta), z])
    for zi in range(z_steps):
        for ti in range(theta_steps):
            a = zi * theta_steps + ti
            b = zi * theta_steps + (ti + 1) % theta_steps
            c = (zi + 1) * theta_steps + (ti + 1) % theta_steps
            d = (zi + 1) * theta_steps + ti
            faces.append([a, b, c])
            faces.append([a, c, d])
    bottom_center = len(vertices)
    vertices.append([0.0, 0.0, -length * 0.5])
    top_center = len(vertices)
    vertices.append([0.0, 0.0, length * 0.5])
    for ti in range(theta_steps):
        nxt = (ti + 1) % theta_steps
        faces.append([bottom_center, nxt, ti])
        top_a = z_steps * theta_steps + ti
        top_b = z_steps * theta_steps + nxt
        faces.append([top_center, top_a, top_b])
    mesh = trimesh.Trimesh(vertices=np.asarray(vertices), faces=np.asarray(faces), process=False)
    return _repair_mesh(mesh, fill=False)


def _orient_transform(center: np.ndarray, axis: np.ndarray) -> np.ndarray:
    z_axis = _safe_unit(axis, np.array([0.0, 0.0, 1.0]))
    helper = np.array([0.0, 0.0, 1.0], dtype=float)
    if abs(float(np.dot(helper, z_axis))) > 0.9:
        helper = np.array([0.0, 1.0, 0.0], dtype=float)
    x_axis = _safe_unit(np.cross(helper, z_axis), np.array([1.0, 0.0, 0.0]))
    y_axis = _safe_unit(np.cross(z_axis, x_axis), np.array([0.0, 1.0, 0.0]))
    matrix = np.eye(4, dtype=float)
    matrix[:3, 0] = x_axis
    matrix[:3, 1] = y_axis
    matrix[:3, 2] = z_axis
    matrix[:3, 3] = center
    return matrix


def _vec(value: Any, label: str) -> np.ndarray:
    arr = np.asarray(value, dtype=float).reshape(-1)
    if len(arr) != 3 or not np.all(np.isfinite(arr)):
        raise ValueError(f"{label} is invalid.")
    return arr


def _safe_unit(vector: np.ndarray, fallback: np.ndarray) -> np.ndarray:
    arr = np.asarray(vector, dtype=float)
    length = float(np.linalg.norm(arr))
    if length <= 1e-12 or not np.isfinite(length):
        return np.asarray(fallback, dtype=float)
    return arr / length


def _triangle_normals(triangles: np.ndarray) -> np.ndarray:
    normals = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    lengths = np.linalg.norm(normals, axis=1)
    good = lengths > 1e-12
    result = np.zeros_like(normals)
    result[good] = normals[good] / lengths[good, None]
    return result

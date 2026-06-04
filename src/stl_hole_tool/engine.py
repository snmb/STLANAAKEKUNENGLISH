from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np

from .boolean import BooleanResult, subtract_cutter
from .data import load_table, table_choices, table_item
from .mesh import Mesh, mesh_diagnostics, normalize
from .shapes import Cutter, CylinderCutter, Frame, HexPrismCutter, ThreadCutter
from .stl_io import read_stl, write_binary_stl


HoleType = Literal["round", "metric-thread", "inch-thread", "hex-nut", "magnet"]
UnitMode = Literal["mm", "inch", "custom"]


@dataclass
class HoleSpec:
    hole_type: HoleType
    point: tuple[float, float, float]
    normal: tuple[float, float, float] = (0.0, 0.0, 1.0)
    diameter_mm: float | None = None
    depth_mm: float | None = None
    through: bool = False
    size: str | None = None
    preset: str | None = None
    pitch_mm: float | None = None
    clearance_mm: float | None = None
    radial_offset_mm: float | None = None
    printer_profile: str = "FDM_default"
    segments: int = 96
    segments_per_turn: int = 32
    max_edge_mm: float | None = None
    max_subdivisions: int = 6
    min_bottom_thickness_mm: float = 0.6
    through_from_entry: bool = False
    thread_geometry_mode: str = "thread"


@dataclass
class HoleOperationResult:
    mesh: Mesh
    cutter: Cutter
    boolean: BooleanResult
    warnings: list[str]
    diagnostics_before: dict[str, object]
    diagnostics_after: dict[str, object]

    def report(self) -> dict[str, object]:
        return {
            "cutter": self.cutter.summary(),
            "boolean": self.boolean.summary,
            "diagnostics_before": self.diagnostics_before,
            "diagnostics_after": self.diagnostics_after,
            "warnings": self.warnings,
        }


def load_mesh_file(path: str | Path, unit_mode: UnitMode = "mm", scale: float = 1.0) -> Mesh:
    mesh = read_stl(path)
    factor = unit_scale_to_mm(unit_mode, scale)
    if factor != 1.0:
        return mesh.scaled(factor)
    return mesh


def save_mesh_file(path: str | Path, mesh: Mesh) -> None:
    write_binary_stl(path, mesh)


def diagnose_mesh(mesh: Mesh) -> dict[str, object]:
    return mesh_diagnostics(mesh)


def unit_scale_to_mm(unit_mode: UnitMode, scale: float = 1.0) -> float:
    if unit_mode == "mm":
        return 1.0
    if unit_mode == "inch":
        return 25.4
    if unit_mode == "custom":
        if scale <= 0.0:
            raise ValueError("scale must be positive")
        return float(scale)
    raise ValueError(f"unsupported unit mode: {unit_mode}")


def build_cutter(mesh: Mesh, spec: HoleSpec) -> tuple[Cutter, list[str], HoleSpec]:
    point = np.array(spec.point, dtype=float)
    axis = normalize(spec.normal)
    profile = _printer_profile(spec.printer_profile)
    warnings: list[str] = []
    resolved = HoleSpec(**spec.__dict__)

    if spec.hole_type == "round":
        diameter = _round_diameter(spec, profile)
        origin, length, include_bottom = _feature_extent(spec, mesh, point, axis, diameter)
        cutter = CylinderCutter(
            "round",
            Frame.from_origin_axis(origin, axis),
            diameter / 2.0,
            length,
            spec.segments,
            include_bottom,
            _cylinder_length_segments(spec, diameter, length),
        )
    elif spec.hole_type == "magnet":
        diameter, depth = _magnet_diameter_depth(spec, profile)
        resolved.depth_mm = depth
        origin, length, include_bottom = _feature_extent(resolved, mesh, point, axis, diameter)
        cutter = CylinderCutter(
            "magnet",
            Frame.from_origin_axis(origin, axis),
            diameter / 2.0,
            length,
            spec.segments,
            include_bottom,
            _cylinder_length_segments(resolved, diameter, length),
        )
    elif spec.hole_type == "hex-nut":
        across_flats, depth, warning = _hex_nut_size(spec, profile)
        if warning:
            warnings.append(warning)
        resolved.depth_mm = depth
        origin, length, include_bottom = _feature_extent(resolved, mesh, point, axis, across_flats)
        cutter = HexPrismCutter(
            "hex-nut",
            Frame.from_origin_axis(origin, axis),
            across_flats,
            length,
            include_bottom=include_bottom,
            length_segments=_cylinder_length_segments(resolved, across_flats, length),
        )
    elif spec.hole_type == "metric-thread":
        major, pitch, radial_offset = _metric_thread_size(spec, profile)
        if spec.thread_geometry_mode == "tap-drill":
            diameter = _tap_drill_diameter(major, pitch, radial_offset)
            origin, length, include_bottom = _feature_extent(spec, mesh, point, axis, diameter)
            cutter = CylinderCutter(
                "metric-thread-tap-drill",
                Frame.from_origin_axis(origin, axis),
                diameter / 2.0,
                length,
                spec.segments,
                include_bottom,
                _cylinder_length_segments(spec, diameter, length),
            )
            warnings.append("GUI thread execution simplified: cutting tap-drill cylinder; full thread geometry is not generated.")
        else:
            origin, length, include_bottom = _feature_extent(spec, mesh, point, axis, major)
            cutter = ThreadCutter(
                "metric-thread",
                Frame.from_origin_axis(origin, axis),
                major,
                pitch,
                length,
                radial_offset_mm=radial_offset,
                segments_per_turn=spec.segments_per_turn,
                include_bottom=include_bottom,
            )
    elif spec.hole_type == "inch-thread":
        major, pitch, radial_offset = _inch_thread_size(spec, profile)
        if spec.thread_geometry_mode == "tap-drill":
            diameter = _tap_drill_diameter(major, pitch, radial_offset)
            origin, length, include_bottom = _feature_extent(spec, mesh, point, axis, diameter)
            cutter = CylinderCutter(
                "inch-thread-tap-drill",
                Frame.from_origin_axis(origin, axis),
                diameter / 2.0,
                length,
                spec.segments,
                include_bottom,
                _cylinder_length_segments(spec, diameter, length),
            )
            warnings.append("GUI thread execution simplified: cutting tap-drill cylinder; full thread geometry is not generated.")
        else:
            origin, length, include_bottom = _feature_extent(spec, mesh, point, axis, major)
            cutter = ThreadCutter(
                "inch-thread",
                Frame.from_origin_axis(origin, axis),
                major,
                pitch,
                length,
                radial_offset_mm=radial_offset,
                segments_per_turn=spec.segments_per_turn,
                include_bottom=include_bottom,
            )
    else:
        raise ValueError(f"unsupported hole type: {spec.hole_type}")

    warnings.extend(_blind_depth_warnings(resolved, mesh, point, axis))
    if spec.hole_type in {"metric-thread", "inch-thread"} and spec.thread_geometry_mode != "tap-drill":
        warnings.append("Thread geometry is a printable 60-degree helical approximation in this MVP, not a certified tolerance model.")
    warnings.append("MVP boolean is local SDF clipping plus cutter-surface insertion; use robust boolean/SDF fallback before production use.")
    return cutter, warnings, resolved


def build_preview_cutter(mesh: Mesh, spec: HoleSpec, preview_segments: int = 32) -> tuple[Cutter, list[str], HoleSpec]:
    preview_spec = HoleSpec(**spec.__dict__)
    preview_spec.segments = max(8, int(preview_segments))
    if spec.hole_type not in {"metric-thread", "inch-thread"}:
        return build_cutter(mesh, preview_spec)

    point = np.array(spec.point, dtype=float)
    axis = normalize(spec.normal)
    profile = _printer_profile(spec.printer_profile)
    if spec.hole_type == "metric-thread":
        major, _pitch, radial_offset = _metric_thread_size(spec, profile)
        pitch = _pitch
    else:
        major, _pitch, radial_offset = _inch_thread_size(spec, profile)
        pitch = _pitch
    diameter = _tap_drill_diameter(major, pitch, radial_offset)
    origin, length, include_bottom = _feature_extent(spec, mesh, point, axis, diameter)
    cutter = CylinderCutter(
        f"{spec.hole_type}-preview",
        Frame.from_origin_axis(origin, axis),
        diameter / 2.0,
        length,
        preview_spec.segments,
        include_bottom,
        _cylinder_length_segments(spec, diameter, length),
    )
    warnings = [
        "thread preview simplified: showing tap-drill cylinder; full thread geometry is not shown.",
        "MVP boolean is local SDF clipping plus cutter-surface insertion; use robust boolean/SDF fallback before production use.",
    ]
    return cutter, warnings, preview_spec


def apply_hole(mesh: Mesh, spec: HoleSpec, run_diagnostics: bool = True) -> HoleOperationResult:
    before = diagnose_mesh(mesh) if run_diagnostics else _quick_diagnostics(mesh)
    cutter, warnings, resolved = build_cutter(mesh, spec)
    boolean = subtract_cutter(mesh, cutter, max_edge_mm=resolved.max_edge_mm, max_subdivisions=resolved.max_subdivisions)
    after = diagnose_mesh(boolean.mesh) if run_diagnostics else _quick_diagnostics(boolean.mesh)
    return HoleOperationResult(boolean.mesh, cutter, boolean, warnings, before, after)


def _quick_diagnostics(mesh: Mesh) -> dict[str, object]:
    lo, hi = mesh.bounds()
    return {
        "vertices": int(len(mesh.vertices)),
        "triangles": int(len(mesh.faces)),
        "bbox_min_mm": [float(v) for v in lo],
        "bbox_max_mm": [float(v) for v in hi],
        "bbox_size_mm": [float(v) for v in (hi - lo)],
        "diagnostics": "quick",
    }


def _printer_profile(name: str) -> dict[str, float]:
    profiles = load_table("printer_profiles.json")
    if name not in profiles:
        choices = ", ".join(sorted(k for k in profiles if not k.startswith("_")))
        raise KeyError(f"printer profile {name!r} not found; choices: {choices}")
    return profiles[name]


def _round_diameter(spec: HoleSpec, profile: dict[str, float]) -> float:
    clearance = _clearance(spec, profile.get("hole_clearance_mm", 0.0))
    if spec.diameter_mm is not None:
        return _positive(spec.diameter_mm + clearance, "diameter + clearance")
    if not spec.size:
        raise ValueError("round holes require diameter_mm or size")
    item = table_item("metric_clearance_holes.json", spec.size)
    return _positive(float(item["diameter_mm"]) + clearance, "preset diameter + clearance")


def _magnet_diameter_depth(spec: HoleSpec, profile: dict[str, float]) -> tuple[float, float]:
    diameter = spec.diameter_mm
    depth = spec.depth_mm
    if spec.preset:
        item = table_item("magnet_presets.json", spec.preset)
        diameter = float(item["diameter_mm"]) if diameter is None else diameter
        depth = float(item["depth_mm"]) if depth is None else depth
    if diameter is None or depth is None:
        choices = ", ".join(table_choices("magnet_presets.json"))
        raise ValueError(f"magnet pockets require diameter_mm and depth_mm, or preset. Presets: {choices}")
    clearance = _clearance(spec, profile.get("magnet_clearance_mm", 0.0))
    return _positive(diameter + clearance, "magnet diameter + clearance"), _positive(depth, "magnet depth")


def _hex_nut_size(spec: HoleSpec, profile: dict[str, float]) -> tuple[float, float, str | None]:
    if not spec.size:
        raise ValueError("hex-nut pockets require size, such as M3")
    item = table_item("hex_nuts.json", spec.size)
    clearance = _clearance(spec, profile.get("nut_pocket_clearance_mm", 0.0))
    across_flats = _positive(float(item["across_flats_mm"]) + clearance, "across-flats + clearance")
    depth = _positive(spec.depth_mm if spec.depth_mm is not None else float(item["nominal_thickness_mm"]), "hex pocket depth")
    warning = None
    if item.get("requires_verification"):
        warning = f"{spec.size} hex nut data is marked requires_verification in hex_nuts.json."
    return across_flats, depth, warning


def _metric_thread_size(spec: HoleSpec, profile: dict[str, float]) -> tuple[float, float, float]:
    if not spec.size:
        raise ValueError("metric-thread holes require size, such as M3")
    if spec.depth_mm is None and not spec.through:
        raise ValueError("metric-thread blind holes require depth_mm, or use through")
    item = table_item("metric_threads.json", spec.size)
    major = _positive(float(item["major_diameter_mm"]), "thread major diameter")
    pitch = _positive(spec.pitch_mm if spec.pitch_mm is not None else float(item["default_pitch_mm"]), "thread pitch")
    radial_offset = _thread_offset(spec, profile)
    return major, pitch, radial_offset


def _inch_thread_size(spec: HoleSpec, profile: dict[str, float]) -> tuple[float, float, float]:
    if not spec.size:
        raise ValueError("inch-thread holes require size, such as '#6-32 UNC'")
    if spec.depth_mm is None and not spec.through:
        raise ValueError("inch-thread blind holes require depth_mm, or use through")
    item = table_item("inch_threads.json", spec.size)
    major = _positive(float(item["major_diameter_in"]) * 25.4, "inch thread major diameter converted to mm")
    pitch = _positive(25.4 / float(item["tpi"]), "inch thread pitch converted to mm")
    radial_offset = _thread_offset(spec, profile)
    return major, pitch, radial_offset


def _feature_extent(
    spec: HoleSpec,
    mesh: Mesh,
    point: np.ndarray,
    axis: np.ndarray,
    feature_width_mm: float,
) -> tuple[np.ndarray, float, bool]:
    if spec.through:
        if spec.through_from_entry:
            overshoot = _entry_overshoot(feature_width_mm)
            length = max(mesh.diagonal_length() * 2.0, feature_width_mm * 2.0, 1.0)
            return point - axis * overshoot, _positive(length + overshoot, "through length"), False
        projections = mesh.vertices @ axis
        point_projection = float(point @ axis)
        margin = max(mesh.diagonal_length() * 0.05, feature_width_mm, 1.0)
        start = float(projections.min()) - margin
        end = float(projections.max()) + margin
        origin = point + axis * (start - point_projection)
        return origin, _positive(end - start, "through length"), False

    if spec.depth_mm is None:
        raise ValueError("blind holes require depth_mm, or use through")
    if spec.through_from_entry:
        overshoot = _entry_overshoot(feature_width_mm)
        return point - axis * overshoot, _positive(spec.depth_mm + overshoot, "depth"), True
    return point, _positive(spec.depth_mm, "depth"), True


def _entry_overshoot(feature_width_mm: float) -> float:
    return max(0.5, float(feature_width_mm) * 0.5)


def _cylinder_length_segments(spec: HoleSpec, diameter_mm: float, length_mm: float) -> int:
    if not spec.through_from_entry:
        return 1
    radius = max(float(diameter_mm) / 2.0, 1e-6)
    target = max(0.35, radius * 0.35)
    return max(1, min(64, int(np.ceil(float(length_mm) / target))))


def _blind_depth_warnings(spec: HoleSpec, mesh: Mesh, point: np.ndarray, axis: np.ndarray) -> list[str]:
    if spec.through or spec.depth_mm is None:
        return []
    projections = mesh.vertices @ axis
    bottom_projection = float(point @ axis) + float(spec.depth_mm)
    remaining = float(projections.max()) - bottom_projection
    if remaining < -1e-6:
        return ["This blind feature appears to pass through the model along the selected direction."]
    if remaining < spec.min_bottom_thickness_mm:
        return [
            f"Bottom thickness is approximately {remaining:.3f} mm, below min bottom thickness "
            f"{spec.min_bottom_thickness_mm:.3f} mm."
        ]
    return []


def _clearance(spec: HoleSpec, default: float) -> float:
    value = default if spec.clearance_mm is None else spec.clearance_mm
    return float(value)


def _thread_offset(spec: HoleSpec, profile: dict[str, float]) -> float:
    if spec.radial_offset_mm is not None:
        return float(spec.radial_offset_mm)
    if spec.clearance_mm is not None:
        return float(spec.clearance_mm)
    return float(profile.get("thread_radial_offset_mm", 0.0))


def _tap_drill_diameter(major_diameter_mm: float, pitch_mm: float, radial_offset_mm: float) -> float:
    return _positive(max(float(major_diameter_mm) - float(pitch_mm), float(major_diameter_mm) * 0.35) + 2.0 * float(radial_offset_mm), "tap drill diameter")


def _positive(value: float, label: str) -> float:
    value = float(value)
    if value <= 0.0:
        raise ValueError(f"{label} must be positive")
    return value

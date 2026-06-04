from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
from PySide6.QtGui import QImage
from PySide6.QtWidgets import QApplication

from stl_hole_tool.engine import HoleSpec, apply_hole, build_preview_cutter, load_mesh_file
from stl_hole_tool.gui.performance import (
    GuiPerformanceSettings,
    RaycastCache,
    cutter_priority_faces,
    downsample_mesh_faces,
    quick_mesh_summary,
)
from stl_hole_tool.gui.viewer import MeshViewport


def main() -> None:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    model_arg = os.environ.get("STLANAAKEKUN_TEST_MODELS") or (sys.argv[1] if len(sys.argv) > 1 else "samples")
    model_dir = Path(model_arg).expanduser()
    model_paths = _test_model_paths(model_dir)
    if not model_paths:
        raise SystemExit(
            "No STL test models found. Pass a model directory as the first argument "
            "or set STLANAAKEKUN_TEST_MODELS."
        )
    output_dir = Path("test_renders")
    output_dir.mkdir(parents=True, exist_ok=True)

    app = QApplication.instance() or QApplication([])
    settings = GuiPerformanceSettings()
    report: list[dict[str, object]] = []

    for model_path in model_paths:
        entry: dict[str, object] = {"file": str(model_path)}
        try:
            load_start = perf_counter()
            mesh = load_mesh_file(model_path)
            entry["load_ms"] = (perf_counter() - load_start) * 1000.0
            entry["before_summary"] = quick_mesh_summary(mesh)

            raycast_cache = RaycastCache(mesh, settings.raycast_triangle_limit)
            hit = _pick_top_surface(mesh, raycast_cache)
            if hit is None:
                raise RuntimeError("top-surface raycast did not hit the model")
            face_index, point, face_normal = hit
            cut_direction = -face_normal / np.linalg.norm(face_normal)
            depth = _thread_depth(mesh)
            spec = HoleSpec(
                hole_type="metric-thread",
                point=tuple(float(v) for v in point),
                normal=tuple(float(v) for v in cut_direction),
                size="M3",
                depth_mm=depth,
                through=False,
                clearance_mm=0.1,
                segments=48,
                segments_per_turn=settings.thread_execution_segments_per_turn,
                max_subdivisions=settings.execution_max_subdivisions,
                through_from_entry=True,
                thread_geometry_mode="thread",
            )
            entry["pick"] = {
                "face_index": int(face_index),
                "point": [float(v) for v in point],
                "face_normal": [float(v) for v in face_normal],
                "cut_direction": [float(v) for v in cut_direction],
                "depth_mm": depth,
            }

            display_mesh, display_lightened = downsample_mesh_faces(mesh, settings.display_triangle_limit)
            viewer = _viewer_for(display_mesh, raycast_cache, settings)
            preview_cutter, _, _ = build_preview_cutter(mesh, spec, settings.preview_segments)
            viewer.set_preview_triangles(preview_cutter.surface_triangles())
            viewer.set_selection_debug(spec.point, tuple(float(v) for v in face_normal), spec.normal, _cutter_center(preview_cutter))
            entry["before_preview_png"] = _render(viewer, output_dir / f"{model_path.stem}_before_preview.png")

            viewer._interactive = True
            viewer._orbit_view(42.0, 18.0)
            entry["before_move_png"] = _render(viewer, output_dir / f"{model_path.stem}_before_move.png")
            viewer._interactive = False

            boolean_start = perf_counter()
            result = apply_hole(mesh, spec, run_diagnostics=False)
            entry["boolean_ms"] = (perf_counter() - boolean_start) * 1000.0
            entry["after_summary"] = quick_mesh_summary(result.mesh)
            entry["boolean_summary"] = result.boolean.summary

            priority = cutter_priority_faces(result.mesh, result.cutter)
            after_display_mesh, after_lightened = downsample_mesh_faces(
                result.mesh,
                max(settings.display_triangle_limit, settings.thread_display_triangle_limit),
                priority,
            )
            after_viewer = _viewer_for(after_display_mesh, RaycastCache(result.mesh, settings.raycast_triangle_limit), settings)
            after_viewer.yaw = viewer.yaw
            after_viewer.pitch = viewer.pitch
            after_viewer.zoom = viewer.zoom
            after_viewer.center = viewer.center.copy()
            after_viewer.set_selection_debug(spec.point, tuple(float(v) for v in face_normal), spec.normal, _cutter_center(result.cutter))
            entry["after_png"] = _render(after_viewer, output_dir / f"{model_path.stem}_after.png")

            after_viewer._interactive = True
            after_viewer._orbit_view(36.0, -12.0)
            entry["after_move_png"] = _render(after_viewer, output_dir / f"{model_path.stem}_after_move.png")
            after_viewer._interactive = False
            entry["display_lightened"] = bool(display_lightened)
            entry["after_display_lightened"] = bool(after_lightened)
            entry["status"] = "ok"
        except Exception as exc:  # noqa: BLE001
            entry["status"] = "failed"
            entry["error"] = str(exc)
        report.append(entry)

    report_path = output_dir / "gui_model_render_report.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(report_path)


def _test_model_paths(model_dir: Path) -> list[Path]:
    preferred = [
        "Short+-+large+.stl",
        "TETETETETE.stl",
        "figurine-7f16c862-90ab-4003-96ff-2ceaa3bc0d60.stl",
    ]
    paths: list[Path] = []
    for name in preferred:
        path = model_dir / name
        if path.exists():
            paths.append(path)
    paths.extend(sorted(model_dir.glob("obj_1_*.stl")))
    paths.extend(sorted(model_dir.glob("obj_1_*.STL")))
    if paths:
        return list(dict.fromkeys(paths))
    return sorted(model_dir.glob("*.stl")) + sorted(model_dir.glob("*.STL"))


def _viewer_for(display_mesh, raycast_cache, settings: GuiPerformanceSettings) -> MeshViewport:
    viewer = MeshViewport()
    viewer.resize(900, 650)
    viewer.display_triangle_limit = settings.display_triangle_limit
    viewer.interactive_triangle_limit = settings.interactive_triangle_limit
    viewer.render_resolution_scale = settings.render_resolution_scale
    viewer.interactive_render_resolution_scale = settings.interactive_render_resolution_scale
    viewer.depth_buffer_display = True
    viewer.set_scene(display_mesh, raycast_cache, preserve_camera=False)
    viewer.set_camera_preset("iso")
    return viewer


def _pick_top_surface(mesh, raycast_cache: RaycastCache):
    lo, hi = mesh.bounds()
    center = (lo + hi) * 0.5
    direction = np.array([0.0, 0.0, -1.0], dtype=float)
    offsets = [
        np.array([0.0, 0.0, 0.0]),
        np.array([0.15, 0.0, 0.0]) * (hi - lo),
        np.array([-0.15, 0.0, 0.0]) * (hi - lo),
        np.array([0.0, 0.15, 0.0]) * (hi - lo),
        np.array([0.0, -0.15, 0.0]) * (hi - lo),
    ]
    for offset in offsets:
        origin = center + offset + np.array([0.0, 0.0, max(float(np.linalg.norm(hi - lo)), 1.0) * 2.0])
        hit = raycast_cache.pick(origin, direction)
        if hit is not None:
            return hit
    return None


def _thread_depth(mesh) -> float:
    lo, hi = mesh.bounds()
    size = hi - lo
    return max(3.0, min(8.0, float(np.max(size)) * 0.18))


def _render(viewer: MeshViewport, path: Path) -> dict[str, object]:
    image = QImage(viewer.size(), QImage.Format.Format_ARGB32)
    image.fill(0)
    start = perf_counter()
    viewer.render(image)
    render_ms = (perf_counter() - start) * 1000.0
    image.save(str(path))
    return {"path": str(path), "render_ms": render_ms, "paint_ms": viewer.last_paint_ms}


def _cutter_center(cutter) -> tuple[float, float, float]:
    origin = np.array(cutter.frame.origin, dtype=float)
    axis = np.array(cutter.frame.z_axis, dtype=float)
    length = float(cutter.summary().get("length_mm", 0.0))
    return tuple(float(v) for v in origin + axis * (length * 0.5))


if __name__ == "__main__":
    main()

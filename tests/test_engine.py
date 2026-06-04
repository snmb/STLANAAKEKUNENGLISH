from __future__ import annotations

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from stl_hole_tool.engine import HoleSpec, apply_hole, build_cutter, diagnose_mesh, load_mesh_file, save_mesh_file
from stl_hole_tool.mesh import cube_mesh, points_inside_mesh
from stl_hole_tool.gui.performance import RaycastCache
from stl_hole_tool.stl_io import write_binary_stl


class EngineTests(unittest.TestCase):
    def test_engine_round_hole_and_save(self) -> None:
        with TemporaryDirectory() as directory:
            input_path = Path(directory) / "cube.stl"
            output_path = Path(directory) / "output.stl"
            write_binary_stl(input_path, cube_mesh(20.0))
            mesh = load_mesh_file(input_path)
            spec = HoleSpec(
                hole_type="round",
                point=(0.0, 0.0, 10.0),
                normal=(0.0, 0.0, -1.0),
                diameter_mm=4.0,
                depth_mm=8.0,
                clearance_mm=0.0,
                max_edge_mm=0.8,
            )
            result = apply_hole(mesh, spec)
            save_mesh_file(output_path, result.mesh)
            self.assertTrue(output_path.exists())
            self.assertGreater(diagnose_mesh(result.mesh)["triangles"], 12)

    def test_engine_hex_preview_cutter(self) -> None:
        mesh = cube_mesh(20.0)
        spec = HoleSpec(
            hole_type="hex-nut",
            point=(0.0, 0.0, 10.0),
            normal=(0.0, 0.0, -1.0),
            depth_mm=3.0,
            size="M3",
            clearance_mm=0.1,
        )
        cutter, warnings, _ = build_cutter(mesh, spec)
        self.assertEqual(cutter.summary()["type"], "hex-nut")
        self.assertGreater(len(cutter.surface_triangles()), 0)
        self.assertTrue(warnings)

    def test_gui_entry_direction_top_bottom_side_blind(self) -> None:
        mesh = cube_mesh(20.0)
        cases = [
            ((0.0, 0.0, 10.0), (0.0, 0.0, 1.0), (0.0, 0.0, -1.0)),
            ((0.0, 0.0, -10.0), (0.0, 0.0, -1.0), (0.0, 0.0, 1.0)),
            ((10.0, 0.0, 0.0), (1.0, 0.0, 0.0), (-1.0, 0.0, 0.0)),
        ]
        for entry, outward_normal, cut_direction in cases:
            spec = HoleSpec(
                hole_type="round",
                point=entry,
                normal=cut_direction,
                diameter_mm=4.0,
                depth_mm=5.0,
                clearance_mm=0.0,
                max_edge_mm=1.0,
                through_from_entry=True,
            )
            cutter, _, _ = build_cutter(mesh, spec)
            expected_origin = tuple(round(entry[i] - cut_direction[i] * 2.0, 6) for i in range(3))
            expected_bottom = tuple(round(entry[i] + cut_direction[i] * 5.0, 6) for i in range(3))
            actual_bottom = tuple(round(float(v), 6) for v in cutter.frame.origin + cutter.frame.z_axis * cutter.length_mm)
            self.assertEqual(tuple(round(float(v), 6) for v in cutter.frame.origin), expected_origin)
            self.assertEqual(actual_bottom, expected_bottom)
            self.assertEqual(tuple(round(v, 6) for v in cutter.frame.z_axis), cut_direction)
            result = apply_hole(mesh, spec)
            self.assertGreater(diagnose_mesh(result.mesh)["triangles"], 12)
            self.assertEqual(tuple(-v for v in outward_normal), cut_direction)

    def test_gui_through_hole_uses_clicked_entry(self) -> None:
        mesh = cube_mesh(20.0)
        entry = (0.0, 0.0, 10.0)
        cut_direction = (0.0, 0.0, -1.0)
        spec = HoleSpec(
            hole_type="round",
            point=entry,
            normal=cut_direction,
            diameter_mm=4.0,
            through=True,
            clearance_mm=0.0,
            max_edge_mm=1.0,
            through_from_entry=True,
        )
        cutter, _, _ = build_cutter(mesh, spec)
        self.assertEqual(tuple(round(v, 6) for v in cutter.frame.origin), (0.0, 0.0, 12.0))
        self.assertAlmostEqual(cutter.length_mm, mesh.diagonal_length() * 2.0 + 2.0)
        result = apply_hole(mesh, spec)
        self.assertGreater(diagnose_mesh(result.mesh)["triangles"], 12)

    def test_gui_metric_thread_m3_uses_clicked_entry(self) -> None:
        mesh = cube_mesh(20.0)
        spec = HoleSpec(
            hole_type="metric-thread",
            point=(0.0, 0.0, 10.0),
            normal=(0.0, 0.0, -1.0),
            size="M3",
            pitch_mm=0.5,
            depth_mm=5.0,
            clearance_mm=0.15,
            segments_per_turn=16,
            max_edge_mm=1.0,
            max_subdivisions=5,
            through_from_entry=True,
        )
        cutter, _, _ = build_cutter(mesh, spec)
        self.assertEqual(cutter.summary()["type"], "metric-thread")
        self.assertEqual(tuple(round(v, 6) for v in cutter.frame.origin), (0.0, 0.0, 11.5))
        self.assertEqual(tuple(round(v, 6) for v in cutter.frame.z_axis), (0.0, 0.0, -1.0))
        result = apply_hole(mesh, spec)
        self.assertGreater(diagnose_mesh(result.mesh)["triangles"], 12)

    def test_gui_metric_thread_tap_drill_mode_uses_cylinder(self) -> None:
        mesh = cube_mesh(20.0)
        spec = HoleSpec(
            hole_type="metric-thread",
            point=(0.0, 0.0, 10.0),
            normal=(0.0, 0.0, -1.0),
            size="M1.6",
            pitch_mm=0.35,
            depth_mm=5.0,
            clearance_mm=0.0,
            segments=64,
            max_subdivisions=6,
            through_from_entry=True,
            thread_geometry_mode="tap-drill",
        )
        cutter, warnings, _ = build_cutter(mesh, spec)
        summary = cutter.summary()
        self.assertEqual(summary["type"], "metric-thread-tap-drill")
        self.assertAlmostEqual(summary["diameter_mm"], 1.25)
        self.assertTrue(any("tap-drill" in warning for warning in warnings))
        result = apply_hole(mesh, spec, run_diagnostics=False)
        self.assertGreater(result.diagnostics_after["triangles"], 12)
        self.assertLess(result.diagnostics_after["triangles"], 12000)

    def test_gui_curved_side_hole_opens_full_entry(self) -> None:
        mesh = _cylinder_mesh(radius=10.0, height=20.0, segments=48)
        entry = (0.0, -10.0, 10.0)
        cut_direction = (0.0, 1.0, 0.0)
        spec = HoleSpec(
            hole_type="round",
            point=entry,
            normal=cut_direction,
            diameter_mm=4.0,
            depth_mm=8.0,
            clearance_mm=0.0,
            segments=64,
            max_subdivisions=6,
            through_from_entry=True,
        )
        result = apply_hole(mesh, spec, run_diagnostics=False)
        cutter = result.cutter
        cache = RaycastCache(result.mesh, 100000)
        entry_point = np.array(entry, dtype=float)
        direction = cutter.frame.z_axis
        origin_base = entry_point - direction * 25.0

        for x_offset in [-1.0, 0.0, 1.0]:
            for y_offset in [-1.0, 0.0, 1.0]:
                offset = cutter.frame.x_axis * x_offset + cutter.frame.y_axis * y_offset
                hit = cache.pick(origin_base + offset, direction)
                self.assertIsNotNone(hit)
                _face_index, point, _normal = hit
                local = cutter.frame.to_local(np.array(point).reshape((1, 3)))[0]
                self.assertGreater(local[2], 7.5)

    def test_gui_curved_side_hex_nut_does_not_insert_outer_cutter_faces(self) -> None:
        mesh = _cylinder_mesh(radius=10.0, height=20.0, segments=48)
        entry = np.array([0.0, -10.0, 10.0], dtype=float)
        spec = HoleSpec(
            hole_type="hex-nut",
            point=tuple(float(v) for v in entry),
            normal=(0.0, 1.0, 0.0),
            depth_mm=5.0,
            size="M3",
            clearance_mm=0.1,
            max_subdivisions=6,
            through_from_entry=True,
        )

        cutter, _, _ = build_cutter(mesh, spec)
        self.assertGreater(cutter.summary()["length_segments"], 1)

        cutter_surface = cutter.surface_triangles()
        centroids = cutter_surface.mean(axis=1)
        added_surface = cutter_surface[points_inside_mesh(centroids, mesh.triangles)]
        local_added = cutter.frame.to_local(added_surface.reshape((-1, 3))).reshape((-1, 3, 3))
        entry_z = cutter.frame.to_local(entry.reshape((1, 3)))[0, 2]
        all_inside = points_inside_mesh(cutter_surface.reshape((-1, 3)), mesh.triangles).reshape((-1, 3)).all(axis=1)

        self.assertGreaterEqual(float(local_added[:, :, 2].min()), float(entry_z) - 0.25)

        result = apply_hole(mesh, spec, run_diagnostics=False)
        self.assertEqual(result.boolean.summary["added_cutter_surface_triangles"], int(np.count_nonzero(all_inside)))
        self.assertGreater(result.diagnostics_after["triangles"], len(mesh.faces))

    def test_gui_can_skip_heavy_diagnostics(self) -> None:
        mesh = cube_mesh(20.0)
        spec = HoleSpec(
            hole_type="round",
            point=(0.0, 0.0, 10.0),
            normal=(0.0, 0.0, -1.0),
            diameter_mm=4.0,
            depth_mm=5.0,
            clearance_mm=0.0,
            max_edge_mm=1.0,
            through_from_entry=True,
        )
        result = apply_hole(mesh, spec, run_diagnostics=False)
        self.assertEqual(result.diagnostics_before["diagnostics"], "quick")
        self.assertEqual(result.diagnostics_after["diagnostics"], "quick")
        self.assertGreater(result.diagnostics_after["triangles"], 12)


def _cylinder_mesh(radius: float, height: float, segments: int):
    vertices = []
    for z in [0.0, height]:
        for index in range(segments):
            angle = 2.0 * np.pi * index / segments
            vertices.append([radius * np.cos(angle), radius * np.sin(angle), z])
    bottom_center = len(vertices)
    vertices.append([0.0, 0.0, 0.0])
    top_center = len(vertices)
    vertices.append([0.0, 0.0, height])

    faces = []
    for index in range(segments):
        nxt = (index + 1) % segments
        bottom0 = index
        bottom1 = nxt
        top0 = segments + index
        top1 = segments + nxt
        faces.append([bottom0, bottom1, top1])
        faces.append([bottom0, top1, top0])
        faces.append([bottom_center, bottom1, bottom0])
        faces.append([top_center, top0, top1])
    from stl_hole_tool.mesh import Mesh

    return Mesh(np.array(vertices, dtype=float), np.array(faces, dtype=np.int64))


if __name__ == "__main__":
    unittest.main()

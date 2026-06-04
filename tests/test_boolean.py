from __future__ import annotations

import unittest

import numpy as np

from stl_hole_tool.boolean import subtract_cutter
from stl_hole_tool.mesh import cube_mesh, mesh_diagnostics
from stl_hole_tool.shapes import CylinderCutter, Frame, HexPrismCutter, ThreadCutter


class BooleanTests(unittest.TestCase):
    def test_round_blind_hole_changes_cube_mesh(self) -> None:
        cube = cube_mesh(20.0)
        frame = Frame.from_origin_axis(np.array([0.0, 0.0, 10.0]), np.array([0.0, 0.0, -1.0]))
        cutter = CylinderCutter("round", frame, radius_mm=2.0, length_mm=8.0, segments=48, include_bottom=True)
        result = subtract_cutter(cube, cutter, max_edge_mm=0.8, max_subdivisions=6)
        stats = mesh_diagnostics(result.mesh)
        self.assertGreater(stats["triangles"], 12)
        self.assertGreater(result.summary["added_cutter_surface_triangles"], 0)
        changed = result.summary["clipped_or_changed_triangles"] + result.summary["removed_triangles"]
        self.assertGreater(changed, 0)
        self.assertEqual(stats["bbox_size_mm"], [20.0, 20.0, 20.0])

    def test_hex_pocket_adds_cutter_surface(self) -> None:
        cube = cube_mesh(20.0)
        frame = Frame.from_origin_axis(np.array([0.0, 0.0, 10.0]), np.array([0.0, 0.0, -1.0]))
        cutter = HexPrismCutter("hex-nut", frame, across_flats_mm=6.0, length_mm=3.0, include_bottom=True)
        result = subtract_cutter(cube, cutter, max_edge_mm=1.0, max_subdivisions=5)
        self.assertGreaterEqual(result.summary["added_cutter_surface_triangles"], 6)

    def test_thread_cutter_generates_surface(self) -> None:
        frame = Frame.from_origin_axis(np.array([0.0, 0.0, 10.0]), np.array([0.0, 0.0, -1.0]))
        cutter = ThreadCutter(
            "metric-thread",
            frame,
            major_diameter_mm=3.0,
            pitch_mm=0.5,
            length_mm=5.0,
            radial_offset_mm=0.15,
            segments_per_turn=16,
        )
        triangles = cutter.surface_triangles()
        self.assertGreater(triangles.shape[0], 100)


if __name__ == "__main__":
    unittest.main()

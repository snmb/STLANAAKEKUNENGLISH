from __future__ import annotations

import unittest

import numpy as np

from stl_hole_tool.gui.performance import RaycastCache, downsample_mesh_faces, quick_mesh_summary
from stl_hole_tool.mesh import Mesh, cube_mesh


class GuiPerformanceTests(unittest.TestCase):
    def test_display_mesh_downsample_keeps_processing_mesh_intact(self) -> None:
        base = cube_mesh(20.0)
        faces = np.tile(base.faces, (20, 1))
        mesh = Mesh(base.vertices, faces)
        display, lightened = downsample_mesh_faces(mesh, 30)
        self.assertTrue(lightened)
        self.assertEqual(len(mesh.faces), 240)
        self.assertEqual(len(display.faces), 30)

    def test_display_downsample_keeps_priority_faces(self) -> None:
        vertices = []
        faces = []
        for index in range(40):
            base = float(index * 10)
            vertices.extend([[base, 0.0, 0.0], [base + 1.0, 0.0, 0.0], [base, 1.0, 0.0]])
            faces.append([index * 3, index * 3 + 1, index * 3 + 2])
        mesh = Mesh(np.array(vertices, dtype=float), np.array(faces, dtype=np.int64))
        priority = np.zeros(len(mesh.faces), dtype=bool)
        priority[[5, 17, 31]] = True

        display, lightened = downsample_mesh_faces(mesh, 10, priority)

        self.assertTrue(lightened)
        self.assertEqual(len(display.faces), 10)
        display_faces = {tuple(face) for face in display.faces.tolist()}
        for face_index in [5, 17, 31]:
            self.assertIn(tuple(mesh.faces[face_index].tolist()), display_faces)

    def test_display_downsample_does_not_show_only_priority_faces(self) -> None:
        vertices = []
        faces = []
        for index in range(100):
            base = float(index * 10)
            vertices.extend([[base, 0.0, 0.0], [base + 1.0, 0.0, 0.0], [base, 1.0, 0.0]])
            faces.append([index * 3, index * 3 + 1, index * 3 + 2])
        mesh = Mesh(np.array(vertices, dtype=float), np.array(faces, dtype=np.int64))
        priority = np.zeros(len(mesh.faces), dtype=bool)
        priority[:80] = True

        display, lightened = downsample_mesh_faces(mesh, 20, priority)

        self.assertTrue(lightened)
        self.assertEqual(len(display.faces), 20)
        displayed_indices = {int(face[0] // 3) for face in display.faces}
        self.assertTrue(any(index < 80 for index in displayed_indices))
        self.assertTrue(any(index >= 80 for index in displayed_indices))

    def test_raycast_cache_picks_cube_front_face(self) -> None:
        mesh = cube_mesh(20.0)
        cache = RaycastCache(mesh, 1000)
        hit = cache.pick(np.array([0.0, 0.0, 40.0]), np.array([0.0, 0.0, -1.0]))
        self.assertIsNotNone(hit)
        _face_index, point, normal = hit
        self.assertAlmostEqual(float(point[2]), 10.0)
        self.assertEqual(tuple(round(float(v), 6) for v in normal), (0.0, 0.0, 1.0))

    def test_quick_summary_avoids_heavy_diagnostics(self) -> None:
        stats = quick_mesh_summary(cube_mesh(20.0))
        self.assertEqual(stats["triangles"], 12)
        self.assertEqual(stats["bbox_size_mm"], [20.0, 20.0, 20.0])


if __name__ == "__main__":
    unittest.main()

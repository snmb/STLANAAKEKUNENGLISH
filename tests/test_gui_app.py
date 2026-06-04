from __future__ import annotations

import unittest
import os

import numpy as np

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from PySide6.QtWidgets import QApplication

from stl_hole_tool.mesh import cube_mesh, sphere_mesh, triangle_normals
from stl_hole_tool.gui.app import MainWindow
from stl_hole_tool.gui.viewer import CAMERA_ROTATION_SPEED, MeshViewport


class GuiAppTests(unittest.TestCase):
    def test_metric_thread_defaults_to_point_two_mm_diameter_clearance(self) -> None:
        app = QApplication.instance() or QApplication([])
        _ = app
        window = MainWindow()

        window.hole_type_combo.setCurrentIndex(window.hole_type_combo.findData("metric-thread"))

        self.assertAlmostEqual(window.clearance_spin.value(), 0.1)

    def test_manual_clearance_is_not_overwritten_by_hole_type_change(self) -> None:
        app = QApplication.instance() or QApplication([])
        _ = app
        window = MainWindow()
        window.clearance_spin.setValue(0.25)

        window.hole_type_combo.setCurrentIndex(window.hole_type_combo.findData("metric-thread"))

        self.assertAlmostEqual(window.clearance_spin.value(), 0.25)

    def test_viewer_pan_moves_camera_target_and_fit_resets_it(self) -> None:
        app = QApplication.instance() or QApplication([])
        _ = app
        viewer = MeshViewport()
        viewer.resize(800, 600)
        viewer.set_scene(cube_mesh(20.0), None, preserve_camera=False)
        initial_center = viewer.center.copy()

        viewer._pan_view(100.0, 40.0)

        self.assertFalse(np.allclose(viewer.center, initial_center))
        self.assertTrue(np.allclose(viewer.model_center, initial_center))

        viewer.fit_view()

        self.assertTrue(np.allclose(viewer.center, initial_center))

    def test_viewer_back_preset_uses_horizontal_z_up_orbit(self) -> None:
        app = QApplication.instance() or QApplication([])
        _ = app
        viewer = MeshViewport()
        viewer.set_scene(cube_mesh(20.0), None, preserve_camera=False)

        viewer.set_camera_preset("front")
        front_forward = viewer._rotation_matrix()[2]
        viewer.set_camera_preset("back")
        back_forward = viewer._rotation_matrix()[2]

        self.assertTrue(np.allclose(front_forward, [0.0, 1.0, 0.0], atol=1e-6))
        self.assertTrue(np.allclose(back_forward, [0.0, -1.0, 0.0], atol=1e-6))

    def test_viewer_horizontal_drag_changes_yaw_not_pitch_only(self) -> None:
        app = QApplication.instance() or QApplication([])
        _ = app
        viewer = MeshViewport()
        viewer.set_scene(cube_mesh(20.0), None, preserve_camera=False)
        viewer.set_camera_preset("front")

        viewer.yaw += np.pi
        forward = viewer._rotation_matrix()[2]

        self.assertTrue(np.allclose(forward, [0.0, -1.0, 0.0], atol=1e-6))

    def test_viewer_pitch_is_normalized_before_camera_can_flip_upside_down(self) -> None:
        app = QApplication.instance() or QApplication([])
        _ = app
        viewer = MeshViewport()
        viewer.set_scene(cube_mesh(20.0), None, preserve_camera=False)

        for yaw in [0.0, np.pi / 2.0, np.pi, -np.pi / 2.0]:
            for pitch in [-10.0, 10.0]:
                viewer.yaw = yaw
                viewer.pitch = pitch
                up = viewer._rotation_matrix()[1]

                self.assertGreater(float(np.dot(up, [0.0, 0.0, 1.0])), 0.0)

    def test_viewer_vertical_drag_crosses_pole_to_back_without_flipping(self) -> None:
        app = QApplication.instance() or QApplication([])
        _ = app
        viewer = MeshViewport()
        viewer.set_scene(cube_mesh(20.0), None, preserve_camera=False)
        viewer.set_camera_preset("front")

        viewer._orbit_view(0.0, np.pi / CAMERA_ROTATION_SPEED)
        forward = viewer._rotation_matrix()[2]
        up = viewer._rotation_matrix()[1]

        self.assertTrue(np.allclose(forward, [0.0, -1.0, 0.0], atol=1e-6))
        self.assertGreater(float(np.dot(up, [0.0, 0.0, 1.0])), 0.99)

    def test_viewer_builds_smooth_display_normals_for_curved_meshes(self) -> None:
        app = QApplication.instance() or QApplication([])
        _ = app
        viewer = MeshViewport()
        mesh = sphere_mesh(10.0, lat_steps=8, lon_steps=16)

        viewer.set_scene(mesh, None, preserve_camera=False)

        self.assertIsNotNone(viewer.display_smooth_normals)
        assert viewer.display_smooth_normals is not None
        self.assertEqual(viewer.display_smooth_normals.shape, mesh.triangles.shape)
        face_normals = triangle_normals(mesh.triangles)
        dots = np.einsum("ijk,ik->ij", viewer.display_smooth_normals, face_normals)
        self.assertLess(float(np.min(dots)), 0.999)

    def test_viewer_smooth_normals_keep_cube_edges_crisp(self) -> None:
        app = QApplication.instance() or QApplication([])
        _ = app
        viewer = MeshViewport()
        mesh = cube_mesh(20.0)

        viewer.set_scene(mesh, None, preserve_camera=False)

        self.assertIsNotNone(viewer.display_smooth_normals)
        assert viewer.display_smooth_normals is not None
        face_normals = triangle_normals(mesh.triangles)
        dots = np.einsum("ijk,ik->ij", viewer.display_smooth_normals, face_normals)
        self.assertTrue(np.all(dots > 0.999))

    def test_viewer_smooth_normals_do_not_blend_vertex_only_faces(self) -> None:
        app = QApplication.instance() or QApplication([])
        _ = app
        viewer = MeshViewport()
        vertices = np.array(
            [
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [1.0, 0.0, 0.1],
                [0.0, 1.0, 0.1],
            ],
            dtype=float,
        )
        faces = np.array([[0, 1, 2], [0, 3, 4]], dtype=np.int64)
        from stl_hole_tool.mesh import Mesh

        mesh = Mesh(vertices, faces)

        viewer.set_scene(mesh, None, preserve_camera=False)

        self.assertIsNotNone(viewer.display_smooth_normals)
        assert viewer.display_smooth_normals is not None
        face_normals = triangle_normals(mesh.triangles)
        self.assertTrue(np.allclose(viewer.display_smooth_normals[0, 0], face_normals[0], atol=1e-6))

    def test_viewer_uses_lightweight_model_draw_while_interacting(self) -> None:
        app = QApplication.instance() or QApplication([])
        _ = app
        viewer = MeshViewport()
        viewer.depth_buffer_display = True

        viewer._interactive = False
        self.assertTrue(viewer._use_depth_buffer_for_model())

        viewer._interactive = True
        self.assertFalse(viewer._use_depth_buffer_for_model())

    def test_viewer_skips_depth_buffer_for_large_display_meshes(self) -> None:
        app = QApplication.instance() or QApplication([])
        _ = app
        viewer = MeshViewport()
        viewer.depth_buffer_display = True
        viewer.depth_buffer_triangle_limit = 1
        viewer.set_scene(cube_mesh(20.0), None, preserve_camera=False)

        self.assertFalse(viewer._use_depth_buffer_for_model())


if __name__ == "__main__":
    unittest.main()

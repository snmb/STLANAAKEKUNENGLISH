from __future__ import annotations

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from stl_hole_tool.mesh import cube_mesh, mesh_diagnostics
from stl_hole_tool.stl_io import read_stl, write_binary_stl


class StlIoTests(unittest.TestCase):
    def test_binary_stl_round_trip(self) -> None:
        with TemporaryDirectory() as directory:
            path = Path(directory) / "cube.stl"
            write_binary_stl(path, cube_mesh(20.0))
            mesh = read_stl(path)
            stats = mesh_diagnostics(mesh)
            self.assertEqual(stats["triangles"], 12)
            self.assertEqual(stats["bbox_size_mm"], [20.0, 20.0, 20.0])

    def test_ascii_stl_read(self) -> None:
        with TemporaryDirectory() as directory:
            path = Path(directory) / "one_triangle.stl"
            path.write_text(
                """solid one
facet normal 0 0 1
  outer loop
    vertex 0 0 0
    vertex 1 0 0
    vertex 0 1 0
  endloop
endfacet
endsolid one
""",
                encoding="utf-8",
            )
            mesh = read_stl(path)
            self.assertEqual(len(mesh.faces), 1)


if __name__ == "__main__":
    unittest.main()

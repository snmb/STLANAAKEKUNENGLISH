from __future__ import annotations

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from stl_hole_tool.cli import main
from stl_hole_tool.mesh import cube_mesh
from stl_hole_tool.stl_io import read_stl, write_binary_stl


class CliTests(unittest.TestCase):
    def test_cli_round_hole(self) -> None:
        with TemporaryDirectory() as directory:
            input_path = Path(directory) / "cube.stl"
            output_path = Path(directory) / "cube_hole.stl"
            write_binary_stl(input_path, cube_mesh(20.0))
            code = main(
                [
                    str(input_path),
                    str(output_path),
                    "--hole",
                    "round",
                    "--diameter",
                    "4",
                    "--depth",
                    "8",
                    "--x",
                    "0",
                    "--y",
                    "0",
                    "--z",
                    "10",
                    "--normal",
                    "0",
                    "0",
                    "-1",
                    "--clearance",
                    "0",
                    "--max-edge",
                    "0.8",
                ]
            )
            self.assertEqual(code, 0)
            self.assertTrue(output_path.exists())
            self.assertGreater(len(read_stl(output_path).faces), 12)


if __name__ == "__main__":
    unittest.main()

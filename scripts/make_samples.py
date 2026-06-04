from __future__ import annotations

import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from stl_hole_tool.mesh import cube_mesh, sphere_mesh  # noqa: E402
from stl_hole_tool.stl_io import write_binary_stl  # noqa: E402


def main() -> int:
    samples = ROOT / "samples"
    samples.mkdir(parents=True, exist_ok=True)
    write_binary_stl(samples / "cube_20mm.stl", cube_mesh(20.0), "cube_20mm")
    write_binary_stl(samples / "sphere_30mm.stl", sphere_mesh(15.0), "sphere_30mm")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

from __future__ import annotations

import re
import struct
from pathlib import Path

import numpy as np

from .mesh import Mesh, triangle_normals


_VERTEX_RE = re.compile(
    r"^\s*vertex\s+([-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?)\s+"
    r"([-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?)\s+"
    r"([-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?)"
)


def read_stl(path: str | Path) -> Mesh:
    raw = Path(path).read_bytes()
    if _looks_like_binary_stl(raw):
        return _read_binary_stl(raw)
    return _read_ascii_stl(raw)


def write_binary_stl(path: str | Path, mesh: Mesh, header_text: str = "stl-hole-tool") -> None:
    triangles = mesh.triangles.astype("<f4", copy=False)
    normals = triangle_normals(mesh.triangles).astype("<f4", copy=False)
    header = header_text.encode("ascii", errors="replace")[:80].ljust(80, b" ")
    output = bytearray(header)
    output.extend(struct.pack("<I", len(triangles)))
    for normal, tri in zip(normals, triangles):
        output.extend(struct.pack("<3f", *normal))
        output.extend(struct.pack("<9f", *(tri.reshape(9).tolist())))
        output.extend(struct.pack("<H", 0))
    Path(path).write_bytes(bytes(output))


def _looks_like_binary_stl(raw: bytes) -> bool:
    if len(raw) < 84:
        return False
    declared = struct.unpack("<I", raw[80:84])[0]
    expected_len = 84 + declared * 50
    if expected_len == len(raw):
        return True
    sample = raw[:512].lstrip().lower()
    return not sample.startswith(b"solid")


def _read_binary_stl(raw: bytes) -> Mesh:
    declared = struct.unpack("<I", raw[80:84])[0]
    expected_len = 84 + declared * 50
    if expected_len > len(raw):
        raise ValueError(
            f"binary STL declares {declared} triangles, but file is truncated "
            f"({len(raw)} bytes)"
        )
    triangles = np.zeros((declared, 3, 3), dtype=float)
    offset = 84
    for index in range(declared):
        record = raw[offset : offset + 50]
        values = struct.unpack("<12fH", record)
        triangles[index] = np.array(values[3:12], dtype=float).reshape((3, 3))
        offset += 50
    return Mesh.from_triangles(triangles)


def _read_ascii_stl(raw: bytes) -> Mesh:
    text = raw.decode("utf-8", errors="replace")
    vertices: list[list[float]] = []
    for line in text.splitlines():
        match = _VERTEX_RE.match(line)
        if match:
            vertices.append([float(match.group(1)), float(match.group(2)), float(match.group(3))])
    if len(vertices) % 3 != 0:
        raise ValueError("ASCII STL contains an incomplete triangle")
    if not vertices:
        raise ValueError("no STL triangles found")
    triangles = np.array(vertices, dtype=float).reshape((-1, 3, 3))
    return Mesh.from_triangles(triangles)

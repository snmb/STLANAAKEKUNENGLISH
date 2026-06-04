from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .engine import HoleSpec, apply_hole, diagnose_mesh, load_mesh_file, save_mesh_file, unit_scale_to_mm


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    try:
        mesh = load_mesh_file(args.input, args.unit_mode, args.scale)
        before = diagnose_mesh(mesh)

        if args.diagnose and not args.hole:
            _print_json({"input": str(args.input), "unit_scale_to_mm": unit_scale_to_mm(args.unit_mode, args.scale), "diagnostics": before})
            return 0

        if not args.output:
            parser.error("output is required when --hole is used")
        if not args.hole:
            parser.error("--hole is required unless --diagnose is used without output")

        result = apply_hole(mesh, _spec_from_args(args))
        save_mesh_file(args.output, result.mesh)

        report = {
            "input": str(args.input),
            "output": str(args.output),
            "unit_scale_to_mm": unit_scale_to_mm(args.unit_mode, args.scale),
            **result.report(),
        }
        _print_json(report)
        return 0
    except Exception as exc:  # noqa: BLE001 - CLI should report readable errors.
        print(f"error: {exc}", file=sys.stderr)
        return 2


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="stl-hole-tool",
        description="Add prototype holes and pockets to STL meshes, using mm as the internal unit.",
    )
    parser.add_argument("input", type=Path, help="Input STL file. ASCII and binary STL are supported.")
    parser.add_argument("output", type=Path, nargs="?", help="Output binary STL file.")
    parser.add_argument(
        "--unit-mode",
        choices=["mm", "inch", "custom"],
        default="mm",
        help="How to interpret coordinates in the input STL before converting to internal mm.",
    )
    parser.add_argument("--scale", type=float, default=1.0, help="Scale factor for --unit-mode custom.")
    parser.add_argument("--diagnose", action="store_true", help="Print mesh diagnostics.")
    parser.add_argument(
        "--hole",
        choices=["round", "metric-thread", "inch-thread", "hex-nut", "magnet"],
        help="Hole or pocket type.",
    )
    parser.add_argument("--x", type=float, default=0.0, help="Entry point X in internal mm.")
    parser.add_argument("--y", type=float, default=0.0, help="Entry point Y in internal mm.")
    parser.add_argument("--z", type=float, default=0.0, help="Entry point Z in internal mm.")
    parser.add_argument(
        "--normal",
        type=float,
        nargs=3,
        default=[0.0, 0.0, 1.0],
        metavar=("NX", "NY", "NZ"),
        help="Cut direction vector, pointing from the entry point into the model.",
    )
    parser.add_argument("--diameter", type=float, help="Round or magnet hole diameter in mm before clearance.")
    parser.add_argument("--depth", type=float, help="Blind hole depth in mm.")
    parser.add_argument("--through", action="store_true", help="Cut through the full model along --normal.")
    parser.add_argument("--size", help="Preset size, such as M3 or '#6-32 UNC'.")
    parser.add_argument("--preset", help="Preset name, such as 6x2mm for magnet pockets.")
    parser.add_argument("--pitch", type=float, help="Thread pitch in mm. Defaults to the selected preset pitch.")
    parser.add_argument("--clearance", type=float, help="Diametral clearance for holes/pockets, or thread radial offset.")
    parser.add_argument("--radial-offset", type=float, help="Thread radial offset in mm.")
    parser.add_argument("--printer-profile", default="FDM_default", help="Printer profile from printer_profiles.json.")
    parser.add_argument("--segments", type=int, default=96, help="Cylinder preview/process segments.")
    parser.add_argument("--segments-per-turn", type=int, default=32, help="Thread mesh angular resolution.")
    parser.add_argument("--max-edge", type=float, help="Local remesh target edge length in mm.")
    parser.add_argument("--max-subdivisions", type=int, default=6, help="Maximum local triangle subdivision depth.")
    parser.add_argument(
        "--min-bottom-thickness",
        type=float,
        default=0.6,
        help="Warn when a blind feature leaves less material than this value.",
    )
    return parser


def _spec_from_args(args: argparse.Namespace) -> HoleSpec:
    return HoleSpec(
        hole_type=args.hole,
        point=(args.x, args.y, args.z),
        normal=tuple(args.normal),
        diameter_mm=args.diameter,
        depth_mm=args.depth,
        through=args.through,
        size=args.size,
        preset=args.preset,
        pitch_mm=args.pitch,
        clearance_mm=args.clearance,
        radial_offset_mm=args.radial_offset,
        printer_profile=args.printer_profile,
        segments=args.segments,
        segments_per_turn=args.segments_per_turn,
        max_edge_mm=args.max_edge,
        max_subdivisions=args.max_subdivisions,
        min_bottom_thickness_mm=args.min_bottom_thickness,
    )


def _print_json(value: dict[str, object]) -> None:
    print(json.dumps(value, indent=2, ensure_ascii=False))

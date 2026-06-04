# GUI Coordinate Fix Test Log

Date: 2026-06-04

## Cause

- GUI stored `PickResult.normal` as `-face_normal`, so the variable named normal was actually the cut direction.
- Preview and execution used that ambiguous value, which made marker direction, logs, and cutter placement hard to reason about.
- Face winding in STL files can be inconsistent, so the clicked face normal must be oriented against the pick ray before computing the inward cut direction.
- GUI through-hole placement now uses the clicked point as the cutter entry point. CLI keeps its existing through-hole placement.
- The 3D viewport was drawing nearer triangles before farther triangles. Because the model body was semi-transparent, the opposite side could appear visually on top while ray picking still selected the near side. The viewport now draws far-to-near and renders the model body opaque; only cutter previews stay translucent.

## Fix

- Store these values on click:
  - `selected_point_world`
  - `selected_face_index`
  - `selected_face_normal_world`
  - `selected_ray_origin`
  - `selected_ray_direction`
  - `selected_mesh_transform`
- Compute GUI cut direction as `-selected_face_normal_world` for selected-face mode.
- Use the same `HoleSpec` for preview and execution.
- Add `through_from_entry=True` for GUI operations so through holes start at the clicked entry point.
- Add metric thread holes to the GUI.
- Fix viewport depth sorting so the visual surface matches ray picking.
- Render the main mesh as opaque to avoid accidental visual selection of the far side.

## Automated Checks

Command:

```powershell
$env:PYTHONPATH='src'
python -m unittest discover -s tests
```

Result:

```text
Ran 11 tests in 2.079s
OK
```

Covered cases:

- `cube_20mm.stl` top face blind hole: entry point is top surface, cut direction is inward Z-.
- `cube_20mm.stl` bottom face blind hole: entry point is bottom surface, cut direction is inward Z+.
- `cube_20mm.stl` side face blind hole: entry point is side surface, cut direction is inward X-.
- `cube_20mm.stl` top face through hole: cutter origin is clicked point, length is `model_diagonal * 2`.
- `cube_20mm.stl` top face M3 metric thread hole: cutter origin is clicked point, cut direction is inward Z-.
- Existing CLI round-hole test still passes.

GUI import check:

```text
gui import ok
['丸穴', 'マグネットポケット', '六角ナットポケット', 'メートルねじ穴', 'インチねじ穴（次版）']
```

Second fix verification:

```text
GUI source syntax OK
GUI offscreen window construction OK
Ran 11 tests
OK
```

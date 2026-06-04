# GUI Performance Fix Notes

Date: 2026-06-04

## Heavy Areas Found

- The GUI used the processing mesh directly for display and picking.
- `MeshViewport.paintEvent` rebuilt triangle arrays and sorted/drew many polygons on each repaint.
- Picking loop tested every triangle in Python for every click.
- Boolean execution ran on the GUI thread.
- GUI model info used the heavier diagnostic path immediately after load.
- Thread preview could generate full thread geometry.

## Fixes

- Split mesh usage:
  - processing mesh: original resolution, used for boolean and save
  - display mesh: downsampled to `display_triangle_limit`
  - raycast cache: sampled and cached at mesh-update time
- Added settings:
  - `display_triangle_limit`
  - `raycast_triangle_limit`
  - `preview_segments`
  - `max_boolean_seconds`
  - `max_memory_gb`
  - `enable_debug_overlays`
  - `enable_detailed_diagnostics`
- Preview now creates only cutter geometry and never runs boolean.
- Metric thread preview is simplified to a cylinder; full thread geometry is generated only on execution.
- Boolean execution moved to a `QThread` worker.
- GUI boolean now skips full mesh diagnostics and uses quick diagnostics; CLI keeps full diagnostics by default.
- Processed display/raycast caches are prepared in the boolean worker before returning to the GUI thread.
- GUI execution resolution was restored to CLI-quality defaults:
  - cylinder segments: 96
  - thread segments per turn: 12 in GUI real-thread mode, to keep small-pitch threads visible without overloading the software viewer
  - max subdivisions: 5
- Viewer drawing limits were tightened:
  - display triangles: 12000
  - real-thread result display triangles: 18000
  - interactive triangles while rotating/zooming: 1000
  - raycast triangles: 200000
  - triangle edges are skipped on larger draws
- Viewer display correctness fixes:
  - opaque model rendering now uses a software Z-buffer instead of painter-order polygons
  - the previous back-face culling was reverted because it made some valid STL models look transparent
  - triangle edge drawing is disabled for normal model display
  - antialiasing is disabled during mesh fill to avoid false triangle seam lines
  - depth-based shading makes blind-hole bottoms darker than entry surfaces
  - processed display downsampling keeps faces near the cutter before sampling the rest of the mesh
- Camera preset actions were added: fit, isometric, top, front, right.
- Initial GUI diagnostics switched to quick counts and bounds.
- Debug arrows and cutter center overlays are off by default.
- Log max lines set to 500.

## GUI Timing Log Names

The GUI log now reports:

- `STL読み込み時間`
- `表示メッシュ作成時間`
- `raycast構築時間`
- `プレビュー生成時間`
- `ブーリアン実行時間`
- `3Dビュー更新時間`

## Verification

Automated checks include:

- display mesh downsampling leaves the processing mesh intact
- raycast cache picks a cube face without rebuilding per click
- quick summary returns counts and bounds
- existing CLI/engine tests still pass

Expected command:

```powershell
$env:PYTHONPATH='src'
python -m unittest discover -s tests
```

Latest local check:

```text
python -m py_compile src\stl_hole_tool\engine.py src\stl_hole_tool\gui\performance.py src\stl_hole_tool\gui\viewer.py src\stl_hole_tool\gui\app.py
Ran 14 tests in 1.999s
OK
offscreen GUI: display 12, raycast 12, paint_ms 0.0
```

Synthetic 240k-triangle benchmark:

```text
triangles=240000 display=5000 lightened=True
display_ms=0.6
raycast_ms=40.4
pick_ms=21.9
raycast_triangles=60000
interactive_limit=1200
hit=True
```

Offscreen paint benchmark after tightening viewer limits:

```text
display_triangles=5000
paint_ms=287.1
interactive_paint_ms=22.8
interactive_limit=1200
```

GUI round-hole benchmark on cube:

```text
after_hole_triangles=620
boolean_ms=116.2
display_triangles=620
display_ms=0.0
raycast_triangles=620
raycast_ms=0.4
segments=48
subdiv=5
```

Display correctness check after top-entry blind hole:

```text
after_faces=620
display=620
paint_ms=11.0
display_limit=5000
```

Figurine model regression check:

```text
input=figurine-7f16c862-90ab-4003-96ff-2ceaa3bc0d60.stl
input_triangles=2880
output_triangles=12918
display_triangles=12918
display_lightened=False
segments=96
max_subdivisions=6
entry_overshoot=2.0
cutter_length=10.0
cutter_length_segments=15
boolean summary: clipped_or_changed_triangles=740, removed_triangles=2209, added_cutter_surface_triangles=2375
```

For curved side holes, the GUI cutter starts one radius outside the clicked entry point and ends at the requested blind depth. This keeps the clicked point as the entry center while allowing the cutter to fully open curved STL surfaces instead of leaving a half-moon entrance.

Metric thread GUI stability check:

```text
input=figurine-7f16c862-90ab-4003-96ff-2ceaa3bc0d60.stl
operation=M1.6 metric thread, pitch=0.35, depth=8.0
mode=real thread in GUI
segments_per_turn=16
output_triangles=20623
display_triangles=20623
display_lightened=False
viewer_display_limit=30000
cutter_type=metric-thread
boolean_ms=4040.2
note=preview remains simplified to a tap-drill cylinder; execution generates the real thread cutter.
```

Short+-+large+.stl regression check:

```text
input=Short+-+large+.stl
input_triangles=8532
bbox_size=44.999 x 33.574 x 30.000 mm
raycast_limit=200000
display_mode=software z-buffer

round_top:
  output_triangles=14143
  boolean_ms=3319.3
  preview_triangles=800
  zbuffer_paint_ms=1070.7

metric_thread_side:
  operation=M3, pitch=0.5, depth=6.0
  output_triangles=29646
  boolean_ms=8258.3
  preview_triangles=1120
  zbuffer_paint_ms=1997.6
  interactive_zbuffer_paint_ms_after_limit_tuning=143.8

round_x_side:
  output_triangles=27458
  boolean_ms=5312.6
  preview_triangles=800
  zbuffer_paint_ms=1881.1
```

The Z-buffer pass is intentionally slower than painter-order drawing, but it prevents far-side triangles from appearing through the processed model after holes and thread cuts. It is used only for processed still views; initial/opened models and camera movement use lighter painter-order drawing.

Display downsampling regression:

```text
case=Short+-+large+.stl M5 metric thread, pitch=0.5, depth=8.0
output_triangles=79366
priority_faces_near_cutter=67847
display_limit=30000
before_fix=display could be filled entirely by cutter/thread-adjacent faces, making the main model appear to disappear
after_fix=priority faces are capped and global faces are always reserved
display_centroid_min=-16.499, -6.000, -15.000
display_centroid_max=28.499, 27.543, 15.000
```

Thread clearance and performance update:

```text
case=Short+-+large+.stl M5 metric thread, pitch=0.5, depth=8.0
thread_clearance_default=radial +0.100 mm / diameter +0.200 mm
segments_per_turn=12
max_subdivisions=5
boolean_ms_after_boolean_locality_optimization=10806.8
output_triangles=46804
initial_open_paint_ms=116.8
processed_still_paint_ms=1251.7
processed_interactive_paint_ms=14.0
```

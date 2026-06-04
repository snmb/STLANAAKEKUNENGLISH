STLANAAKEKUN Stable 0.0.3 English

This is the stable desktop build of STLANAAKEKUN.

What it does:
- Opens STL files.
- Shows the model in a WebGL-based 3D view inside the desktop app.
- Lets you click a position on the model.
- Previews round holes, hex nut pockets, magnet pockets, and metric thread holes.
- Runs hole cutting with trimesh + manifold3d when possible.
- Falls back to a local SDF-style method for some non-watertight STL files.
- Saves the processed mesh as a Binary STL.

Basic usage:
1. Start STLANAAKEKUN.exe.
2. Click Open and select an STL file.
3. Click the model where you want to add a hole.
4. Choose the hole type, size, depth, and clearance.
5. Click Preview to check the cutter.
6. Click Execute to apply the operation.
7. Click Save As to export the edited STL.

Camera:
- Left drag: orbit.
- Shift + left drag, right drag, or middle drag: pan.
- Mouse wheel: zoom.

Notes:
- First startup may take a little longer because Qt WebEngine is loading.
- Boolean processing can fail on broken, extremely complex, or non-volume meshes.
- Keep the _internal folder next to the EXE. The app will not start without it.

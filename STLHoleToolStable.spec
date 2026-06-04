# -*- mode: python ; coding: utf-8 -*-

from PyInstaller.utils.hooks import collect_data_files


datas = collect_data_files("stl_hole_tool.data")

a = Analysis(
    ["STLHoleToolStable.py"],
    pathex=["src"],
    binaries=[],
    datas=datas,
    hiddenimports=[
        "trimesh.boolean",
        "trimesh.exchange.stl",
        "trimesh.exchange.load",
        "trimesh.creation",
        "manifold3d",
        "PySide6.QtWebEngineWidgets",
        "PySide6.QtWebChannel",
    ],
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[],
    noarchive=False,
    optimize=0,
)
a.datas = [
    item
    for item in a.datas
    if "assetdownloader" not in item[0].replace("\\", "/").lower()
    and "objects-debug" not in item[0].replace("\\", "/").lower()
    and "objects-release" not in item[0].replace("\\", "/").lower()
    and not item[0].lower().endswith(".cpp.obj")
]
a.binaries = [
    item
    for item in a.binaries
    if "assetdownloader" not in item[0].replace("\\", "/").lower()
    and "objects-debug" not in item[0].replace("\\", "/").lower()
    and "objects-release" not in item[0].replace("\\", "/").lower()
    and not item[0].lower().endswith(".cpp.obj")
]
pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="STLHoleToolStable",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=True,
    console=False,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
)

coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=True,
    upx_exclude=[],
    name="STLHoleToolStable",
)

# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller spec for clean-room standalone WeldStudio Windows build."""
from pathlib import Path
import site

from PyInstaller.utils.hooks import collect_all, collect_data_files, collect_submodules

ROOT = Path(SPECPATH).resolve().parent
ICON_PATH = ROOT / "outputs" / "release" / "weldstudio.ico"

datas = [
    (str(ROOT / "examples"), "examples"),
    (str(ROOT / "assets" / "robots" / "weld6_demo"), "assets/robots/weld6_demo"),
]
binaries = []
hiddenimports = []

for pkg in ("OCP", "vtkmodules", "rtree", "ikpy"):
    d, b, h = collect_all(pkg)
    datas += d
    binaries += b
    hiddenimports += h

for pkg in ("weldstudio", "pyvista", "pyvistaqt"):
    datas += collect_data_files(pkg)
    hiddenimports += collect_submodules(pkg)

import sys

# Explicitly bundle Windows wheel *.libs DLL directories if present in site-packages.
for sp in site.getsitepackages():
    sp_path = Path(sp)
    for libs_name in ("cadquery_ocp.libs", "vtk.libs", "numpy.libs", "scipy.libs"):
        libs_dir = sp_path / libs_name
        if libs_dir.is_dir():
            for dll in libs_dir.glob("*.dll"):
                binaries.append((str(dll), libs_name))

# Conda on Windows stores stdlib extension DLLs (libexpat, openssl, bz2, lzma, ffi, zlib, MSVC CRT) in Library\bin.
conda_bin = Path(sys.prefix) / "Library" / "bin"
if conda_bin.is_dir():
    for pattern in (
        "libexpat.dll", "ffi*.dll", "libbz2.dll", "liblzma.dll",
        "libcrypto*.dll", "libssl*.dll", "zlib*.dll",
        "msvcp140*.dll", "vcruntime140*.dll", "vcomp140.dll", "concrt140.dll",
    ):
        for dll in conda_bin.glob(pattern):
            binaries.append((str(dll), "."))

excludes = [
    "onnxruntime",
    "fitz",
    "pymupdf",
    "pymupdf4llm",
    "capstone",
    "pytest",
    "pytestqt",
    "pyflakes",
    "PyQt5",
    "PyQt6",
    "tkinter",
    "IPython",
    "jupyter",
    "notebook",
    "sympy",
    "mpmath",
    "PySide6.QtWebEngineCore",
    "PySide6.QtWebEngineWidgets",
    "PySide6.QtWebEngineQuick",
    "PySide6.QtQml",
    "PySide6.QtQuick",
    "PySide6.Qt3DCore",
    "PySide6.Qt3DRender",
    "PySide6.QtMultimedia",
    "PySide6.QtPdf",
    "PySide6.QtDesigner",
    "PySide6.QtCharts",
    "PySide6.QtDataVisualization",
    "PySide6.QtPositioning",
    "PySide6.QtLocation",
    "PySide6.QtBluetooth",
    "PySide6.QtNfc",
    "PySide6.QtSensors",
    "PySide6.QtSerialPort",
    "PySide6.QtSql",
    "PySide6.QtTest",
]

a = Analysis(
    [str(ROOT / "scripts" / "launch_weldstudio.py")],
    pathex=[str(ROOT / "src")],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=excludes,
    noarchive=False,
)

pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="WeldStudio",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=False,
    disable_windowed_traceback=False,
    icon=str(ICON_PATH) if ICON_PATH.is_file() else None,
)

coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    name="WeldStudio",
)

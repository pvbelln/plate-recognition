# -*- mode: python ; coding: utf-8 -*-
from PyInstaller.utils.hooks import collect_dynamic_libs

binaries = []
binaries += collect_dynamic_libs('onnxruntime')


a = Analysis(
    ['gui_app.py'],
    pathex=[],
    binaries=binaries,
    datas=[
        ('weights/license_plate_detector.onnx', 'weights'),
        ('weights/plate_recognizer.onnx', 'weights'),
        ('weights/plate_recognizer_meta.json', 'weights'),
        ('weights/plate_rectifier.onnx', 'weights'),
    ],
    hiddenimports=[],
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=['torch', 'torchvision', 'ultralytics', 'matplotlib', 'scipy', 'pandas', 'polars', 'PySide6', 'tkinter', 'IPython', 'jupyter'],
    noarchive=False,
    optimize=0,
)
pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    a.binaries,
    a.datas,
    [],
    name='LicensePlateRecognizer',
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=True,
    upx_exclude=[],
    runtime_tmpdir=None,
    console=False,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
)

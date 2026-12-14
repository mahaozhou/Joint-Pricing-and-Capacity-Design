"""Compile a C++17 source file using g++ when available or Visual Studio cl.exe on Windows."""
import os
import shutil
import subprocess
import tempfile
from pathlib import Path


def _find_vcvars():
    vswhere = Path(os.environ.get('ProgramFiles(x86)', r'C:\Program Files (x86)')) / (
        'Microsoft Visual Studio/Installer/vswhere.exe'
    )
    if vswhere.is_file():
        res = subprocess.run(
            [str(vswhere), '-latest', '-products', '*',
             '-requires', 'Microsoft.VisualStudio.Component.VC.Tools.x86.x64',
             '-property', 'installationPath'],
            capture_output=True, text=True, check=False,
        )
        for line in res.stdout.splitlines():
            vc = Path(line.strip()) / 'VC/Auxiliary/Build/vcvars64.bat'
            if vc.is_file():
                return vc
    for year in ('2022', '2019'):
        for ed in ('Community', 'Professional', 'Enterprise', 'BuildTools'):
            vc = Path(rf'C:\Program Files\Microsoft Visual Studio\{year}\{ed}\VC\Auxiliary\Build\vcvars64.bat')
            if vc.is_file():
                return vc
    return None


def compile_cpp(src, exe):
    src, exe = Path(src).resolve(), Path(exe).resolve()
    exe.parent.mkdir(parents=True, exist_ok=True)
    if shutil.which('g++'):
        subprocess.run(['g++', '-std=c++17', '-O3', str(src), '-o', str(exe)], check=True)
        return
    if os.name == 'nt':
        with tempfile.TemporaryDirectory() as objdir:
            obj = Path(objdir) / (src.stem + '.obj')
            if shutil.which('cl'):
                subprocess.run(
                    ['cl', '/std:c++17', '/O2', '/EHsc', '/nologo',
                     f'/Fo{obj}', f'/Fe{exe}', str(src)],
                    check=True,
                )
                return
            vcvars = _find_vcvars()
            if vcvars is not None:
                bat = Path(objdir) / 'build.bat'
                bat.write_text(
                    f'@echo off\r\n'
                    f'chcp 65001 >nul\r\n'
                    f'call "{vcvars}" >nul || exit /b 1\r\n'
                    f'cl /std:c++17 /O2 /EHsc /nologo /Fo"{obj}" /Fe"{exe}" "{src}"\r\n',
                    encoding='utf-8',
                )
                subprocess.run(['cmd', '/d', '/c', str(bat)], check=True)
                return
    raise RuntimeError(
        'No C++17 compiler found. Install g++ (GCC) or Visual Studio C++ Build Tools (cl.exe).'
    )

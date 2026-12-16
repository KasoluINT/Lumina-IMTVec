@echo off
chcp 65001 >nul
setlocal EnableExtensions
cd /d "%~dp0"

echo ====================================================================
echo   Lumina-IMTVec - Subpixel-Vec Studio v3.3.1 (Win/macOS Portable + Flat/Grad + C++17)
echo ====================================================================

:: Guardrail: detect accidental standalone launch of an incremental patch folder without weights\
if not "%~1"=="--check-only" (
    if not exist "%~dp0weights\line_boundary_v5.onnx" if not exist "%~dp0weights\boundary_contour_v4.onnx" (
        echo.
        echo [Notice] Missing weights\ ONNX models in current folder!
        echo          This folder looks like an incremental patch ^(no-weights^), NOT a full install.
        echo          - Already installed v3.1.x / v3.2.x? Use apply_patch.bat to update your old folder.
        echo          - First-time install? Download Lumina-IMTVec-v3.3.1-windows-portable.zip ^(zero-setup^) or Lumina-IMTVec-v3.3.1-windows.zip.
        echo.
        if exist "%~dp0apply_patch.bat" (
            echo Launching apply_patch.bat to help you update your existing installation...
            echo.
            call "%~dp0apply_patch.bat"
            exit /b %errorlevel%
        )
        pause
        exit /b 1
    )
)

set "PORTABLE_PY=%~dp0runtime\python.exe"
set "VENV_PY=%~dp0.venv\Scripts\python.exe"
set "UV_EXE=%~dp0.tools\uv.exe"
set "PY="
set "DEPS_CHECK=import numpy, PIL, cv2, scipy, skimage, onnxruntime, resvg_py"

:: 0. Prefer zero-setup bundled portable Python runtime (0 network, 0 system Python required)
if exist "%PORTABLE_PY%" (
    set "PY=%PORTABLE_PY%"
    set "PYTHONNOUSERSITE=1"
    goto :launch
)

:: 1. Prefer already-ready local .venv
if exist "%VENV_PY%" (
    set "PY=%VENV_PY%"
    goto :check_deps
)

:: 2. Reuse existing machine Python if all runtime dependencies are ALREADY installed
if exist "D:\Lumina-Stroke-Stitch\.venv-train\Scripts\python.exe" (
    "D:\Lumina-Stroke-Stitch\.venv-train\Scripts\python.exe" -c "%DEPS_CHECK%" >nul 2>nul
    if not errorlevel 1 (
        set "PY=D:\Lumina-Stroke-Stitch\.venv-train\Scripts\python.exe"
        goto :launch
    )
)

where python >nul 2>nul
if not errorlevel 1 (
    python -c "import sys; raise SystemExit(0 if sys.version_info >= (3, 10) else 1)" >nul 2>nul
    if not errorlevel 1 (
        python -c "%DEPS_CHECK%" >nul 2>nul
        if not errorlevel 1 (
            set "PY=python"
            goto :launch
        )
    )
)

:: 3. Otherwise create isolated local .venv
where py >nul 2>nul
if not errorlevel 1 (
    py -3.12 -c "import sys" >nul 2>nul
    if not errorlevel 1 (
        echo [Setup] Creating isolated .venv with Python 3.12...
        py -3.12 -m venv "%~dp0.venv"
        if exist "%VENV_PY%" (
            set "PY=%VENV_PY%"
            goto :check_deps
        )
    )
)

where python >nul 2>nul
if not errorlevel 1 (
    python -c "import sys; raise SystemExit(0 if sys.version_info >= (3, 10) else 1)" >nul 2>nul
    if not errorlevel 1 (
        echo [Setup] Creating isolated .venv with system Python...
        python -m venv "%~dp0.venv"
        if exist "%VENV_PY%" (
            set "PY=%VENV_PY%"
            goto :check_deps
        )
    )
)

echo [Setup] No Python 3.10+ found. Bootstrapping portable Python 3.12 via uv...
if not exist "%~dp0.tools" mkdir "%~dp0.tools"
where uv >nul 2>nul
if not errorlevel 1 (
    uv venv --python 3.12 --seed "%~dp0.venv"
) else (
    if not exist "%UV_EXE%" (
        powershell -NoProfile -ExecutionPolicy Bypass -Command "Invoke-WebRequest -Uri 'https://github.com/astral-sh/uv/releases/latest/download/uv-x86_64-pc-windows-msvc.zip' -OutFile '%~dp0.tools\uv.zip'; Expand-Archive -Path '%~dp0.tools\uv.zip' -DestinationPath '%~dp0.tools' -Force; Remove-Item '%~dp0.tools\uv.zip' -Force"
    )
    "%UV_EXE%" venv --python 3.12 --seed "%~dp0.venv"
)
if not exist "%VENV_PY%" (
    echo [Error] Automatic Python bootstrap failed. Please install Python 3.10+ and re-run.
    pause
    exit /b 1
)
set "PY=%VENV_PY%"

:check_deps
"%PY%" -c "%DEPS_CHECK%" >nul 2>nul
if errorlevel 1 (
    echo [Setup] Installing required dependencies via Tsinghua PyPI mirror...
    "%PY%" -m pip install --disable-pip-version-check -i https://pypi.tuna.tsinghua.edu.cn/simple -r requirements.txt
    if errorlevel 1 (
        echo [Setup] Mirror failed, retrying via default PyPI...
        "%PY%" -m pip install --disable-pip-version-check -r requirements.txt
    )
    "%PY%" -c "%DEPS_CHECK%" >nul 2>nul
    if errorlevel 1 (
        echo [Error] Dependency installation failed. Please check network connectivity and re-run.
        pause
        exit /b 1
    )
)

:launch
set "LIMTVEC_DATA=%CD%\data"
set "PYTHONIOENCODING=utf-8"
if not exist "%LIMTVEC_DATA%" mkdir "%LIMTVEC_DATA%"

echo Python : %PY%
echo Data   : %LIMTVEC_DATA%
if "%~1"=="--check-only" (
    "%PY%" -B webui.py --check-only
    exit /b %errorlevel%
)
echo Starting Lumina-IMTVec Subpixel-Vec Studio at http://127.0.0.1:8092 ...
start "" "http://127.0.0.1:8092"
"%PY%" -B webui.py --host 127.0.0.1 --port 8092 %*
if errorlevel 1 pause
exit /b %errorlevel%

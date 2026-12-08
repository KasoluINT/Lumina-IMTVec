@echo off
chcp 65001 >nul
setlocal EnableExtensions
cd /d "%~dp0"

echo ============================================================
echo   Lumina-IMTVec Studio v2.1.5 - 26ch Dual-Layer SVG Engine
echo ============================================================

set "VENV_PY=%~dp0.venv\Scripts\python.exe"
set "UV_EXE=%~dp0.tools\uv.exe"
set "PY="

:: 1. Use local isolated .venv if already bootstrapped
if exist "%VENV_PY%" (
    set "PY=%VENV_PY%"
    goto :check_deps
)

:: 2. Try creating .venv from system Python (>= 3.10)
where py >nul 2>nul
if %errorlevel%==0 (
    py -3.12 -c "import sys" >nul 2>nul
    if %errorlevel%==0 (
        echo [Setup] Creating local virtual environment with Python 3.12...
        py -3.12 -m venv "%~dp0.venv"
        if exist "%VENV_PY%" (
            set "PY=%VENV_PY%"
            goto :check_deps
        )
    )
)

where python >nul 2>nul
if %errorlevel%==0 (
    python -c "import sys; raise SystemExit(0 if sys.version_info >= (3, 10) else 1)" >nul 2>nul
    if %errorlevel%==0 (
        echo [Setup] Creating local virtual environment with system Python...
        python -m venv "%~dp0.venv"
        if exist "%VENV_PY%" (
            set "PY=%VENV_PY%"
            goto :check_deps
        )
    )
)

:: 3. Zero-Python machine: auto-bootstrap portable Python 3.12 via uv
echo [Setup] No Python 3.10+ found. Bootstrapping portable Python 3.12 via uv...
if not exist "%~dp0.tools" mkdir "%~dp0.tools"
where uv >nul 2>nul
if %errorlevel%==0 (
    set "UV_CMD=uv"
) else (
    if not exist "%UV_EXE%" (
        powershell -NoProfile -ExecutionPolicy Bypass -Command "$ProgressPreference='SilentlyContinue'; $z=Join-Path '%~dp0.tools' 'uv.zip'; Invoke-WebRequest -Uri 'https://github.com/astral-sh/uv/releases/latest/download/uv-x86_64-pc-windows-msvc.zip' -OutFile $z; Expand-Archive -Path $z -DestinationPath '%~dp0.tools' -Force; Remove-Item $z -Force"
    )
    set "UV_CMD=%UV_EXE%"
)

if exist "%UV_EXE%" (
    "%UV_EXE%" venv --python 3.12 --seed "%~dp0.venv"
) else (
    uv venv --python 3.12 --seed "%~dp0.venv"
)
if not exist "%VENV_PY%" (
    echo [Error] Automatic Python bootstrap failed. Please install Python 3.12+ and re-run start_webui.bat.
    pause
    exit /b 1
)
set "PY=%VENV_PY%"

:check_deps
:: 4. Runtime dependency self-check & automatic installation
"%PY%" -c "import numpy, PIL, cv2, scipy, skimage, shapely, onnxruntime, resvg_py, flask, waitress" >nul 2>nul
if errorlevel 1 (
    echo [Setup] Installing required runtime dependencies from requirements.txt...
    "%PY%" -m pip install --disable-pip-version-check -r requirements.txt
    if errorlevel 1 (
        echo [Setup] Default PyPI failed, retrying via Tsinghua PyPI mirror...
        "%PY%" -m pip install --disable-pip-version-check -i https://pypi.tuna.tsinghua.edu.cn/simple -r requirements.txt
    )
    "%PY%" -c "import numpy, PIL, cv2, scipy, skimage, shapely, onnxruntime, resvg_py, flask, waitress" >nul 2>nul
    if errorlevel 1 (
        echo [Error] Dependency installation failed. Please check network connectivity and re-run.
        pause
        exit /b 1
    )
)

set "LBVEC_DATA=%CD%\data"
set "PYTHONIOENCODING=utf-8"
if not exist "%LBVEC_DATA%" mkdir "%LBVEC_DATA%"

echo Python : %PY%
echo Data   : %LBVEC_DATA%
echo Starting Web Studio at http://127.0.0.1:8092 ...
start "" "http://127.0.0.1:8092"
"%PY%" -B webui.py --host 127.0.0.1 --port 8092 %*
if errorlevel 1 pause
exit /b %errorlevel%

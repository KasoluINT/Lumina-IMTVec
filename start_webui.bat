@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0"

echo ====================================================================
echo   Lumina-IMTVec v2.0.0 - 25ch Neural Field & Planar Half-Edge Engine
echo ====================================================================

set "PY="
if exist "%~dp0.venv\Scripts\python.exe" (
    set "PY=%~dp0.venv\Scripts\python.exe"
) else (
    where python >nul 2>nul && set "PY=python"
)

if "%PY%"=="" (
    echo [ERROR] Python 3.12+ not found. Please install Python 3.12+ and retry.
    pause
    exit /b 1
)

if not exist "%~dp0weights\boundary_contour_v4.onnx" (
    echo [WARN] weights\boundary_contour_v4.onnx not found.
    echo        Download the v2.0.0 Release package or place the 5 ONNX models in weights\.
)

set "LUMINA_WEIGHTS_DIR=%CD%\weights"
set "LBVEC_DATA=%CD%\data"
set "PYTHONIOENCODING=utf-8"
if not exist "%LBVEC_DATA%" mkdir "%LBVEC_DATA%"

echo Python  : %PY%
echo Weights : %LUMINA_WEIGHTS_DIR%
echo Opening Web Studio at http://127.0.0.1:8092 ...
start "" "http://127.0.0.1:8092"
"%PY%" -B webui.py --host 127.0.0.1 --port 8092 %*
if errorlevel 1 pause
exit /b %errorlevel%

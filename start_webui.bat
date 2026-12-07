@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0"

echo ============================================================
echo   Lumina-Bezier-Vec Studio v4.2 - 25ch Zero-Overlap Engine
echo ============================================================

set "PY="
if exist "D:\Lumina-Stroke-Stitch\.venv-train\Scripts\python.exe" (
    set "PY=D:\Lumina-Stroke-Stitch\.venv-train\Scripts\python.exe"
) else if exist "%~dp0.venv\Scripts\python.exe" (
    set "PY=%~dp0.venv\Scripts\python.exe"
) else (
    set "PY=python"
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

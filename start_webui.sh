#!/usr/bin/env bash
set -euo pipefail

APP_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$APP_DIR"

echo "===================================================================="
echo "  Lumina-IMTVec - Subpixel-Vec Studio v3.3.1 (macOS / Linux)"
echo "===================================================================="

# Guardrail: detect accidental standalone launch of an incremental patch folder without weights/
if [[ "${1:-}" != "--check-only" ]]; then
  if [[ ! -f "$APP_DIR/weights/line_boundary_v5.onnx" && ! -f "$APP_DIR/weights/boundary_contour_v4.onnx" ]]; then
    echo
    echo "[Notice] Missing weights/ ONNX models in current folder!"
    echo "         This folder looks like an incremental patch (no-weights), NOT a full install."
    echo "         First-time install? Download the full portable archive from GitHub Releases."
    exit 1
  fi
fi

DEPS_CHECK="import numpy, PIL, cv2, scipy, skimage, onnxruntime, resvg_py"
PY=""

# 0. Prefer zero-setup bundled portable Python runtime (0 network, 0 system Python required)
if [[ -x "$APP_DIR/runtime/bin/python3" ]]; then
  PY="$APP_DIR/runtime/bin/python3"
  export PYTHONNOUSERSITE=1
elif [[ -x "$APP_DIR/.venv/bin/python3" ]]; then
  PY="$APP_DIR/.venv/bin/python3"
elif [[ -x "$APP_DIR/.venv/bin/python" ]]; then
  PY="$APP_DIR/.venv/bin/python"
fi

# 1. Fallback to system Python 3.10+ (reusing if deps exist, else creating isolated .venv)
if [[ -z "$PY" ]]; then
  SYS_PY=""
  for cand in python3 python3.12 python3.11 python3.10; do
    if command -v "$cand" >/dev/null 2>&1; then
      if "$cand" -c "import sys; raise SystemExit(0 if sys.version_info >= (3, 10) else 1)" >/dev/null 2>&1; then
        SYS_PY="$(command -v "$cand")"
        break
      fi
    fi
  done
  if [[ -z "$SYS_PY" ]]; then
    echo "[Error] Python 3.10+ not found and no bundled runtime/ directory present."
    echo "        Please download the zero-setup macOS portable package (Lumina-IMTVec-v3.3.1-macos-arm64-portable.tar.gz)."
    exit 1
  fi
  if "$SYS_PY" -c "$DEPS_CHECK" >/dev/null 2>&1; then
    PY="$SYS_PY"
  else
    echo "[Setup] Creating isolated .venv with $SYS_PY..."
    "$SYS_PY" -m venv "$APP_DIR/.venv"
    PY="$APP_DIR/.venv/bin/python3"
  fi
fi

# 2. Verify dependencies (skip pip completely if bundled runtime or already ready)
if ! "$PY" -c "$DEPS_CHECK" >/dev/null 2>&1; then
  echo "[Setup] Installing required dependencies via Tsinghua PyPI mirror..."
  "$PY" -m pip install --disable-pip-version-check -i https://pypi.tuna.tsinghua.edu.cn/simple -r requirements.txt \
    || "$PY" -m pip install --disable-pip-version-check -r requirements.txt
fi

export LIMTVEC_DATA="$APP_DIR/data"
export PYTHONIOENCODING="utf-8"
mkdir -p "$LIMTVEC_DATA"

echo "Python : $PY"
echo "Data   : $LIMTVEC_DATA"

if [[ "${1:-}" == "--check-only" ]]; then
  exec "$PY" -B webui.py --check-only
fi

echo "Starting Lumina-IMTVec Subpixel-Vec Studio at http://127.0.0.1:8092 ..."
(
  sleep 1.5
  if command -v open >/dev/null 2>&1; then
    open "http://127.0.0.1:8092" >/dev/null 2>&1 || true
  elif command -v xdg-open >/dev/null 2>&1; then
    xdg-open "http://127.0.0.1:8092" >/dev/null 2>&1 || true
  fi
) &

exec "$PY" -B webui.py --host 127.0.0.1 --port 8092 "$@"

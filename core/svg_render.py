"""Lightweight resvg_py rasterization helper for QA & verification."""
from __future__ import annotations

import io
import numpy as np
from PIL import Image

try:
    import resvg_py
except ImportError:
    resvg_py = None  # type: ignore[assignment]


def render_svg_rgba(svg_text: str, width: int | None = None, height: int | None = None) -> np.ndarray:
    if resvg_py is None:
        raise ImportError("resvg-py is required for render_svg_rgba(). Install with: pip install resvg-py")
    png_bytes = resvg_py.svg_to_bytes(svg_string=svg_text, width=width, height=height)
    with Image.open(io.BytesIO(png_bytes)) as im:
        return np.asarray(im.convert("RGBA"), dtype=np.uint8)

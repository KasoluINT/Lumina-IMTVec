"""Clean, cheat-free SVG serialization (Boundary-Contour + `fill`), in-memory `resvg` rasterization, and wireframes."""
from __future__ import annotations

import copy
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING
import xml.etree.ElementTree as ET

import numpy as np
from PIL import Image
try:
    import resvg_py
except ImportError:  # pragma: no cover - optional when only SVG export is needed
    resvg_py = None  # type: ignore[assignment]

from .bezier import BezierPath, build_variable_width_envelope, fmt_coord

if TYPE_CHECKING:
    from .background import BackgroundAnalysis
    from .contour_vec import FilledShape

NS = "http://www.w3.org/2000/svg"
ET.register_namespace("", NS)


@dataclass
class VectorStroke:
    """Retained lightweight stroke helper for unit tests & synthetic Bézier envelope construction."""
    stroke_id: str
    centerline: BezierPath
    color_hex: str
    mean_width: float
    pts_dense: np.ndarray
    w_left: np.ndarray
    w_right: np.ndarray
    closed: bool = False
    cap_style: str = "round"
    corner_indices: list[int] | None = None
    is_variable_width: bool = False

    def envelope_paths(self, tol: float = 0.24) -> list[BezierPath]:
        return build_variable_width_envelope(
            self.pts_dense,
            self.w_left,
            self.w_right,
            closed=self.closed,
            cap_style=self.cap_style,
            tol=tol,
            corner_indices=self.corner_indices,
        )


def export_filled_shapes_svg(
    shapes: list[FilledShape],
    width: int,
    height: int,
    bg_analysis: BackgroundAnalysis | None = None,
    background_hex: str | None = None,
    use_render_undertuck: bool = True,
) -> str:
    """Export the unified, cheat-free cubic Bézier Contour + `fill` SVG (`g#filled-shapes`).

    - Same-color connected shapes -> 1 `<path d="M(outer)...Z [M(hole)...Z]" fill="#..." [fill-rule="evenodd"]/>`
    - Multi-color overlaps -> Painter's Z-order with clean occluded seam under-tuck
    - Zero `region-boundaries`, zero `non-scaling-stroke`, zero `<image>` raster embeds, zero polyline spam.
    """
    root = ET.Element(f"{{{NS}}}svg", {
        "width": str(width),
        "height": str(height),
        "viewBox": f"0 0 {width} {height}",
    })

    if bg_analysis is not None and bg_analysis.svg_defs:
        defs_el = ET.SubElement(root, f"{{{NS}}}defs")
        for d_el in bg_analysis.svg_defs:
            defs_el.append(copy.deepcopy(d_el))

    if bg_analysis is not None and bg_analysis.svg_bg_elements:
        bg_grp = ET.SubElement(root, f"{{{NS}}}g", {"id": "background-layer"})
        for b_el in bg_analysis.svg_bg_elements:
            bg_grp.append(copy.deepcopy(b_el))
    elif background_hex is not None:
        bg_grp = ET.SubElement(root, f"{{{NS}}}g", {"id": "background-layer"})
        ET.SubElement(bg_grp, f"{{{NS}}}rect", {
            "x": "0", "y": "0", "width": str(width), "height": str(height), "fill": background_hex,
        })

    grp = ET.SubElement(root, f"{{{NS}}}g", {"id": "filled-shapes"})
    for st in shapes:
        d = st.to_svg_d(for_render=use_render_undertuck)
        attrs = {
            "id": st.shape_id,
            "d": d,
            "fill": st.color_hex,
        }
        if st.uses_evenodd:
            attrs["fill-rule"] = "evenodd"
        ET.SubElement(grp, f"{{{NS}}}path", attrs)

    if bg_analysis is not None and bg_analysis.svg_lighting_elements:
        light_grp = ET.SubElement(root, f"{{{NS}}}g", {"id": "lighting-overlay"})
        for l_el in bg_analysis.svg_lighting_elements:
            light_grp.append(copy.deepcopy(l_el))

    return ET.tostring(root, encoding="unicode", xml_declaration=True)


def export_contour_wireframe_svg(
    shapes: list[FilledShape],
    width: int,
    height: int,
) -> str:
    """Diagnostic SVG showing exact outer + inner-hole Bézier contours and red `C0` sharp corner anchors."""
    root = ET.Element(f"{{{NS}}}svg", {
        "width": str(width),
        "height": str(height),
        "viewBox": f"0 0 {width} {height}",
    })
    bg_grp = ET.SubElement(root, f"{{{NS}}}g", {"id": "background-layer"})
    ET.SubElement(bg_grp, f"{{{NS}}}rect", {
        "x": "0", "y": "0", "width": str(width), "height": str(height), "fill": "#f8fafc",
    })
    fill_grp = ET.SubElement(root, f"{{{NS}}}g", {"id": "subtle-fills", "opacity": "0.16"})
    edge_grp = ET.SubElement(root, f"{{{NS}}}g", {"id": "contour-edges", "fill": "none"})
    crn_grp = ET.SubElement(root, f"{{{NS}}}g", {"id": "c0-corners"})

    for st in shapes:
        f_attrs = {"d": st.to_svg_d(for_render=False), "fill": "#0f172a"}
        if st.uses_evenodd:
            f_attrs["fill-rule"] = "evenodd"
        ET.SubElement(fill_grp, f"{{{NS}}}path", f_attrs)

        ET.SubElement(edge_grp, f"{{{NS}}}path", {
            "d": st.outer_vis.to_svg_d(),
            "stroke": "#0284c7",
            "stroke-width": "1.6",
        })
        for h_bp in st.holes_vis:
            ET.SubElement(edge_grp, f"{{{NS}}}path", {
                "d": h_bp.to_svg_d(),
                "stroke": "#7c3aed",
                "stroke-width": "1.6",
            })
        for cx, cy in st.corners_xy:
            ET.SubElement(crn_grp, f"{{{NS}}}circle", {
                "cx": fmt_coord(cx),
                "cy": fmt_coord(cy),
                "r": "2.6",
                "fill": "#ef4444",
            })

    return ET.tostring(root, encoding="unicode", xml_declaration=True)


def render_svg_rgba(svg_text: str, width: int | None = None, height: int | None = None) -> np.ndarray:
    """Fast in-memory Rust `resvg` rasterization returning `(H, W, 4)` uint8 RGBA."""
    if resvg_py is None:
        raise ImportError(
            "resvg-py is required for SVG rasterization (`render_svg_rgba`). "
            "Install it with: pip install resvg-py"
        )
    png_bytes = resvg_py.svg_to_bytes(svg_string=svg_text, width=width, height=height)
    import io
    with Image.open(io.BytesIO(png_bytes)) as im:
        return np.asarray(im.convert("RGBA"), dtype=np.uint8)


def render_svg_rgb(svg_text: str, width: int | None = None, height: int | None = None,
                   backdrop_rgb: tuple[int, int, int] = (0, 0, 0)) -> np.ndarray:
    rgba = render_svg_rgba(svg_text, width=width, height=height)
    alpha = rgba[:, :, 3:4].astype(np.float32) / 255.0
    bg = np.array(backdrop_rgb, dtype=np.float32)[None, None, :]
    comp = rgba[:, :, :3].astype(np.float32) * alpha + bg * (1.0 - alpha)
    return np.clip(np.rint(comp), 0, 255).astype(np.uint8)


def save_svg_and_png(svg_text: str, svg_path: Path, png_path: Path | None = None,
                     width: int | None = None, height: int | None = None) -> None:
    svg_path.parent.mkdir(parents=True, exist_ok=True)
    svg_path.write_text(svg_text, encoding="utf-8")
    if png_path is not None:
        rgba = render_svg_rgba(svg_text, width=width, height=height)
        Image.fromarray(rgba, mode="RGBA").save(png_path)

"""Single unified Boundary-Contour + `fill` vectorization entry point (`vectorize_image`).

Zero per-level flags, zero centerline-skeleton deformation, zero `region-boundaries` cheating underlays,
and zero unnecessary extra models — every shape (including thin outlines/strokes) is vectorized strictly
by finding its sub-pixel inner/outer geometric boundaries and `fill`ing closed `M...C/L...Z` contours.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

from .background import BackgroundAnalysis, analyze_background_and_lighting, rgb_to_hex
from .boundary_net import DecodedBoundaryField, infer_boundary_field_onnx
from .contour_vec import (
    FilledShape,
    compute_foreground_coverage,
    estimate_degradation_weight,
    extract_color_coverage_layers,
    extract_filled_shapes_for_layer,
    peel_occluded_layers_and_retrace,
    resolve_occlusion_z_order_and_undertuck,
)
from .svg_io import export_contour_wireframe_svg, export_filled_shapes_svg

DEFAULT_BOUNDARY_WEIGHTS = Path(__file__).resolve().parents[1] / "weights" / "boundary_contour_g0.onnx"


@dataclass
class VectorizeOutput:
    width: int
    height: int
    background_hex: str
    bg_analysis: BackgroundAnalysis
    shapes: list[FilledShape]
    vector_svg: str          # Unified true-restoration SVG (`<g id="filled-shapes"><path d="M...Z" fill="..."/>`)
    wireframe_svg: str       # Diagnostic exact boundary + C0 corner anchor inspection SVG
    boundary_field: DecodedBoundaryField
    coverage: np.ndarray


def _normalize_input_rgb(image_or_path: Path | str | np.ndarray | Image.Image) -> np.ndarray:
    """Load RGB uint8 image, cleanly compositing transparent RGBA inputs onto a high-contrast studio ground."""
    rgba: np.ndarray | None = None
    if isinstance(image_or_path, (str, Path)):
        with Image.open(image_or_path) as im:
            if im.mode in ("RGBA", "LA") or ("transparency" in im.info):
                rgba = np.asarray(im.convert("RGBA"), dtype=np.uint8)
            else:
                return np.asarray(im.convert("RGB"), dtype=np.uint8)
    elif isinstance(image_or_path, Image.Image):
        if image_or_path.mode in ("RGBA", "LA") or ("transparency" in image_or_path.info):
            rgba = np.asarray(image_or_path.convert("RGBA"), dtype=np.uint8)
        else:
            return np.asarray(image_or_path.convert("RGB"), dtype=np.uint8)
    else:
        arr = np.asarray(image_or_path, dtype=np.uint8)
        if arr.ndim == 3 and arr.shape[2] == 4:
            rgba = arr
        else:
            return arr[:, :, :3]

    alpha = rgba[:, :, 3].astype(np.float32) / 255.0
    if float(np.min(alpha)) >= 0.98:
        return rgba[:, :, :3].copy()

    fg_m = alpha >= 0.50
    if np.any(fg_m):
        fg_lum = float(np.percentile(rgba[:, :, :3][fg_m].mean(axis=1), 90))
        backdrop = np.array([15.0, 23.0, 42.0] if fg_lum >= 242.0 else [255.0, 255.0, 255.0], dtype=np.float32)
    else:
        backdrop = np.array([255.0, 255.0, 255.0], dtype=np.float32)

    comp = rgba[:, :, :3].astype(np.float32) * alpha[:, :, None] + backdrop[None, None, :] * (1.0 - alpha[:, :, None])
    return np.clip(np.rint(comp), 0, 255).astype(np.uint8)


def vectorize_image(
    image_or_path: Path | str | np.ndarray | Image.Image,
    *,
    weights_path: Path | None = None,
    bezier_tol: float = 0.24,
) -> VectorizeOutput:
    """Standard single-entry-point pipeline from raster image to compact cubic Bézier `fill` SVG."""
    rgb = _normalize_input_rgb(image_or_path)

    h, w = rgb.shape[:2]
    onnx_file = weights_path or DEFAULT_BOUNDARY_WEIGHTS
    b_field = infer_boundary_field_onnx(rgb, onnx_file)
    bg_info = analyze_background_and_lighting(rgb, b_field)
    bg_hex = rgb_to_hex(bg_info.base_rgb)

    degrade_w = estimate_degradation_weight(bg_info.albedo_rgb, bg_info.albedo_bg_map, b_field)
    total_cov = compute_foreground_coverage(bg_info.albedo_rgb, bg_info.albedo_bg_map, b_field)
    color_layers = extract_color_coverage_layers(bg_info.albedo_rgb, bg_info.albedo_bg_map, total_cov, b_field)

    raw_shapes: list[FilledShape] = []
    for col_rgb, cov_k in color_layers:
        raw_shapes.extend(
            extract_filled_shapes_for_layer(
                col_rgb, cov_k, b_field, bezier_tol=bezier_tol, total_cov=total_cov, degrade_w=degrade_w
            )
        )

    ordered_shapes = resolve_occlusion_z_order_and_undertuck(raw_shapes, bezier_tol=bezier_tol)
    ordered_shapes = peel_occluded_layers_and_retrace(
        bg_info.albedo_rgb,
        bg_info.albedo_bg_map,
        total_cov,
        color_layers,
        ordered_shapes,
        b_field,
        bezier_tol=bezier_tol,
    )

    vector_svg = export_filled_shapes_svg(
        ordered_shapes,
        w,
        h,
        bg_analysis=bg_info,
        use_render_undertuck=True,
    )
    wireframe_svg = export_contour_wireframe_svg(ordered_shapes, w, h)

    return VectorizeOutput(
        width=w,
        height=h,
        background_hex=bg_hex,
        bg_analysis=bg_info,
        shapes=ordered_shapes,
        vector_svg=vector_svg,
        wireframe_svg=wireframe_svg,
        boundary_field=b_field,
        coverage=total_cov,
    )

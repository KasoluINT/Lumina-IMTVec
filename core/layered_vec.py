"""Plan B Layered Vectorizer Public Facade (`core/layered_vec.py`).

Orchestrates two-layer vectorization powered by the 25-channel `BoundaryContourNetV4` ONNX model:
  - `core.layered_channel_health`: deterministic 3-level `head_ink` health audit & 21-channel safe fallback;
  - `core.layered.ink_extract`: `2x` sRGB-calibrated continuous ink field & Layer-2 closed Bézier compilation;
  - `core.layered.color_partition`: Layer-1 cel compartments, color islands, disjoint stepped gradients & shared half-edges;
  - `core.layered.svg_export`: diagnostic neural heatmap renderer & cheat-free two-layer SVG serializer.
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
import os
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from .background import BackgroundAnalysis, analyze_background_and_lighting, rgb_to_hex
from .boundary_net import DecodedBoundaryField
from .boundary_net_v4 import infer_stage2_ink_center_onnx, infer_v4_field_onnx
from .cavity_color import srgb_to_oklab
from .cavity_vec import DEFAULT_V4_WEIGHTS
from .layered import LayeredShapeRecord, LayeredVectorResult, oklab_dist_w
from .layered.color_partition import build_disjoint_color_layer_2x
from .layered.ink_extract import build_continuous_ink_layer_2x
from .layered.svg_export import (
    _save_v4_diagnostic_heatmap,
    prune_stroke_occluded_shapes,
    scale_shapes_inplace,
    serialize_layered_svg,
)
from .layered_channel_health import validate_and_calibrate_v4_field
from .pipeline import _normalize_input_rgb
from .preprocess import preprocess_patina_image

WORK_MAX_DIM = 2304
WORK_CAP_TRIGGER = 2560
DEFAULT_STAGE2_REFINER_WEIGHTS = Path(__file__).resolve().parents[1] / "weights" / "heatmap_refiner_stage2.onnx"


def vectorize_image_layered(
    image_or_path: Path | str | np.ndarray | Image.Image,
    *,
    weights_path: Path | None = None,
    bezier_tol: float = 0.34,
    enable_gradients: bool = True,
    enable_islands: bool = True,
    include_background: bool = True,
    ink_only: bool = False,
    preprocess: str = "auto",
    heatmap_out: Path | str | None = None,
    progress_cb: Callable[[float, str], None] | None = None,
    force_21ch_fallback: bool = False,
    enable_stage2_refiner: bool = True,
    target_colors: int = 128,
    grad_envelope_scope: str = "large",
    grad_max_line_len: int = 36,
    ink_width_range: tuple[float, float] | None = (1.4, 3.3),
    osc_span_px: float = 10.0,
) -> LayeredVectorResult:
    """End-to-end Plan B Layered Vectorizer using single 26-ch `BoundaryContourNetV4` ONNX."""
    prev_osc_env = os.environ.get("LBVEC_OSC_SPAN_PX")
    os.environ["LBVEC_OSC_SPAN_PX"] = f"{max(0.0, min(30.0, float(osc_span_px))):.2f}"
    try:
        return _vectorize_image_layered_impl(
            image_or_path,
            weights_path=weights_path,
            bezier_tol=bezier_tol,
            enable_gradients=enable_gradients,
            enable_islands=enable_islands,
            include_background=include_background,
            ink_only=ink_only,
            preprocess=preprocess,
            heatmap_out=heatmap_out,
            progress_cb=progress_cb,
            force_21ch_fallback=force_21ch_fallback,
            enable_stage2_refiner=enable_stage2_refiner,
            target_colors=target_colors,
            grad_envelope_scope=grad_envelope_scope,
            grad_max_line_len=grad_max_line_len,
            ink_width_range=ink_width_range,
        )
    finally:
        if prev_osc_env is None:
            os.environ.pop("LBVEC_OSC_SPAN_PX", None)
        else:
            os.environ["LBVEC_OSC_SPAN_PX"] = prev_osc_env


def _vectorize_image_layered_impl(
    image_or_path: Path | str | np.ndarray | Image.Image,
    *,
    weights_path: Path | None = None,
    bezier_tol: float = 0.34,
    enable_gradients: bool = True,
    enable_islands: bool = True,
    include_background: bool = True,
    ink_only: bool = False,
    preprocess: str = "auto",
    heatmap_out: Path | str | None = None,
    progress_cb: Callable[[float, str], None] | None = None,
    force_21ch_fallback: bool = False,
    enable_stage2_refiner: bool = True,
    target_colors: int = 128,
    grad_envelope_scope: str = "large",
    grad_max_line_len: int = 36,
    ink_width_range: tuple[float, float] | None = (1.4, 3.3),
) -> LayeredVectorResult:
    def _prog(frac: float, stage: str) -> None:
        if progress_cb is not None:
            progress_cb(frac, stage)

    _prog(0.04, "读取图像并检测压缩包浆伪影")
    rgb_raw = _normalize_input_rgb(image_or_path)
    orig_h, orig_w = rgb_raw.shape[:2]
    max_orig = max(orig_h, orig_w)
    if max_orig > WORK_CAP_TRIGGER:
        sc = WORK_MAX_DIM / float(max_orig)
        w = max(32, int(round(orig_w * sc / 2.0)) * 2)
        h = max(32, int(round(orig_h * sc / 2.0)) * 2)
        rgb_work_in = cv2.resize(rgb_raw, (w, h), interpolation=cv2.INTER_AREA)
        work_tol = max(0.18, float(bezier_tol) * min(1.0, (w / float(orig_w)) ** 0.5))
    else:
        w, h = orig_w, orig_h
        rgb_work_in = rgb_raw
        work_tol = float(bezier_tol)
    h2, w2 = h * 2, w * 2

    prep = preprocess_patina_image(
        rgb_work_in,
        mode=preprocess,
        progress_cb=lambda f: _prog(0.04 + 0.12 * f, "执行 Real-CUGAN 去包浆高清化预处理"),
    )
    rgb = prep.rgb_1x

    _prog(0.17, "执行 25 通道边界与角点神经网络推理")
    env_wdir = os.environ.get("LUMINA_WEIGHTS_DIR", "").strip()
    env_wpath = Path(env_wdir) if env_wdir else None
    onnx_file = weights_path or (env_wpath / "boundary_contour_v4.onnx" if env_wpath and (env_wpath / "boundary_contour_v4.onnx").is_file() else DEFAULT_V4_WEIGHTS)
    stage2_file = (env_wpath / "heatmap_refiner_stage2.onnx" if env_wpath and (env_wpath / "heatmap_refiner_stage2.onnx").is_file() else DEFAULT_STAGE2_REFINER_WEIGHTS)
    v4_raw = infer_v4_field_onnx(rgb, onnx_file)
    health_chk = validate_and_calibrate_v4_field(v4_raw, force_21ch_fallback=force_21ch_fallback)
    v4 = health_chk.field
    if enable_stage2_refiner and health_chk.head_ink_valid and stage2_file.is_file():
        p2_ic = infer_stage2_ink_center_onnx(rgb, v4, stage2_file)
        # Let Stage-1 rescue genuinely missed or fading thin centerlines without inflating Stage-2 line walls
        p2_max3 = cv2.dilate(p2_ic, np.ones((3, 3), np.uint8))
        s1_rescue_ok = (p2_max3 < 0.45) & (
            (v4.ink_cov >= 0.22) | ((v4.boundary >= 0.70) & (v4.ink_center >= 0.18))
        )
        fused_ic = np.where(s1_rescue_ok, np.maximum(p2_ic, 0.90 * v4.ink_center), p2_ic).astype(np.float32)
        v4 = replace(v4, ink_center=fused_ic)

    grad_mask_2x: np.ndarray | None = None
    if min(rgb.shape[:2]) >= 128:
        from .grad_mask_fast import infer_gradient_mask_only
        grad_mask, _ = infer_gradient_mask_only(rgb, scope=grad_envelope_scope)
        if grad_mask.any():
            grad_mask_2x = cv2.resize(grad_mask.astype(np.uint8), (w2, h2), interpolation=cv2.INTER_NEAREST) > 0
            if enable_gradients and (not ink_only):
                max_len_work = max(0.0, float(grad_max_line_len)) * (rgb.shape[1] / float(max(orig_w, 1)))
                raw_ink = ((v4.ink_center >= 0.25) | (v4.ink_cov >= 0.30)).astype(np.uint8)
                full_ink = cv2.morphologyEx(raw_ink, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)) > 0
                protected = (v4.ink_center >= 0.65) & (v4.ink_cov >= 0.65)
                if full_ink.any():
                    if max_len_work <= 0.5:
                        protected |= full_ink
                    else:
                        n_cc, cc_map, stats, _ = cv2.connectedComponentsWithStats(full_ink.astype(np.uint8), connectivity=8)
                        keep_lut = np.zeros(n_cc + 1, dtype=bool)
                        for cid in range(1, n_cc):
                            bw = float(stats[cid, cv2.CC_STAT_WIDTH])
                            bh = float(stats[cid, cv2.CC_STAT_HEIGHT])
                            if float(np.hypot(bw, bh)) > max_len_work:
                                keep_lut[cid] = True
                        protected |= keep_lut[cc_map]
                suppress = grad_mask & (~protected)
                v4 = replace(
                    v4,
                    ink_center=np.where(suppress, 0.0, v4.ink_center).astype(np.float32),
                    ink_cov=np.where(suppress, 0.0, v4.ink_cov).astype(np.float32),
                    ink_edge=np.where(suppress, 0.0, v4.ink_edge).astype(np.float32),
                )

    if heatmap_out is not None:
        try:
            _save_v4_diagnostic_heatmap(
                rgb, v4.boundary, v4.ink_edge, v4.corner, v4.junction, Path(heatmap_out),
                head_ink_valid=health_chk.head_ink_valid,
                target_size=(orig_w, orig_h),
            )
        except Exception:
            pass

    _prog(0.28, "分析画布底色与构建 2× sRGB 连续墨线场")
    b_field = DecodedBoundaryField(
        boundary=v4.boundary,
        fg_cov=v4.fg_cov,
        corner=np.maximum(v4.corner, v4.junction),
        slit=v4.slit,
        dx=v4.dx,
        dy=v4.dy,
        tx=v4.tx,
        ty=v4.ty,
        thickness=v4.thickness,
    )
    bg_analysis: BackgroundAnalysis = analyze_background_and_lighting(rgb, b_field)
    bg_hex = rgb_to_hex(bg_analysis.base_rgb)

    sr_2x = prep.sr_2x if prep.sr_2x is not None else cv2.resize(rgb, (w2, h2), interpolation=cv2.INTER_CUBIC)
    lab_2x = srgb_to_oklab(sr_2x)

    ink_bundle = build_continuous_ink_layer_2x(
        sr_2x,
        lab_2x,
        v4,
        bg_analysis.base_rgb,
        w,
        h,
        bezier_tol=work_tol,
        head_ink_valid=health_chk.head_ink_valid,
        force_21ch_fallback=force_21ch_fallback,
        target_colors=target_colors,
        grad_mask_2x=grad_mask_2x,
        ink_width_range=ink_width_range,
        prog_cb=_prog,
    )

    color_shapes: list[LayeredShapeRecord] = []
    n_color_islands = 0
    n_grad_bands = 0
    n_color_snapped = 0
    if not ink_only:
        color_shapes, n_color_islands, n_grad_bands, n_color_snapped = build_disjoint_color_layer_2x(
            rgb,
            sr_2x,
            prep.sr_2x,
            v4,
            bg_analysis,
            ink_bundle,
            w,
            h,
            bezier_tol=work_tol,
            enable_gradients=enable_gradients,
            enable_islands=enable_islands,
            head_ink_valid=health_chk.head_ink_valid,
            target_colors=target_colors,
            prog_cb=_prog,
        )

    _prog(0.94, "清除被描边遮挡路径并封装闭合贝塞尔 SVG")
    all_shapes, n_pruned_occluded = prune_stroke_occluded_shapes(color_shapes + ink_bundle.ink_shapes, w, h)
    color_shapes_kept = [s for s in all_shapes if s.layer == "color"]
    ink_shapes_kept = [s for s in all_shapes if s.layer == "ink"]
    if (w, h) != (orig_w, orig_h):
        scale_shapes_inplace(all_shapes, orig_w / float(w), orig_h / float(h))
    svg_text = serialize_layered_svg(
        orig_w, orig_h, bg_hex, bg_analysis, all_shapes,
        include_background=include_background,
        work_size=(w, h),
    )

    metrics = {
        "total_paths": len(all_shapes),
        "color_layer_paths": len(color_shapes_kept),
        "ink_layer_paths": len(ink_shapes_kept),
        "pruned_occluded_paths": int(n_pruned_occluded),
        "color_islands_carved": n_color_islands,
        "grad_disjoint_bands": n_grad_bands,
        "healed_ink_gaps": ink_bundle.n_healed_gaps,
        "source_guard_rejected_pixels_2x": ink_bundle.source_guard_rejected_pixels,
        "preprocess_mode": prep.requested_mode,
        "preprocess_used": prep.effective_mode,
        "patina_score": prep.patina_score,
        "head_ink_valid": bool(health_chk.head_ink_valid),
        "fallback_reason": str(health_chk.fallback_reason),
        "is_lineless_scene": bool(health_chk.is_lineless_scene),
        "vector_snapped_chains": int(ink_bundle.vector_snapped_rings + n_color_snapped),
        "work_width": int(w),
        "work_height": int(h),
    }
    return LayeredVectorResult(
        width=orig_w,
        height=orig_h,
        background_hex=bg_hex,
        svg_text=svg_text,
        shapes=all_shapes,
        color_shape_count=len(color_shapes_kept),
        ink_shape_count=len(ink_shapes_kept),
        ink_anchor_hex=ink_bundle.ink_anchor_hex,
        metrics=metrics,
    )


__all__ = [
    "LayeredShapeRecord",
    "LayeredVectorResult",
    "_save_v4_diagnostic_heatmap",
    "oklab_dist_w",
    "vectorize_image_layered",
]

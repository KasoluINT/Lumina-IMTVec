"""End-to-end Subpixel Shared-Boundary Planar Vectorizer (Lumina-IMTVec · Subpixel-Vec v3.0.0).

Uses ONLY:
  1. Image preprocessing (`core/preprocess.py` -> Real-CUGAN 2x restoration)
  2. Stage 1 V4 CNN (`weights/boundary_contour_v4.onnx`, 26-ch, NO Stage 2 Refiner)
  3. Unified single-layer AA-unmixed planar color partition (NO separate ink layer)
  4. Optional Stage 1 V4-guided SVG `<linearGradient>` / elliptical `<radialGradient>` fitting
  5. Exact topological shared-boundary half-edge graph + subpixel & smooth T-junction relaxation
  6. Multi-primitive shared-chain curve fitting (`L`, `A`, `Q`, `C`) with exact analytical reversal
"""
from __future__ import annotations

from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
import time

import cv2
import numpy as np
from PIL import Image

from .adaptive_params import MetaParams, resolve_adaptive_config
from .alpha_overlay_2x import (
    AlphaOverlayCavity,
    apply_alpha_overlays_solid_2x,
    build_alpha_overlay_truesvg_defs_and_els,
    detect_and_decompose_alpha_overlays_2x,
    prepare_alpha_overlays_truesvg_2x,
)
from .auto_matting import (
    add_colored_outer_border_2x,
    compute_zero_weight_bg_mask_1x,
    despill_foreground_2x,
    hex_to_rgb_u8,
    normalize_hex_color,
    snap_bg_mask_to_planar_regions_2x,
)
from .boundary_net_v4 import infer_v4_field_onnx
from .cavity_color import srgb_to_toe_oklab
from .deblur_quant import segment_unified_planar_2x
from .line_boundary_v5 import infer_v5_field_onnx
from .planar_graph import extract_subpixel_planar_graph
from .preprocess import assess_patina_level, restore_structure_guided_2x
from .primitive_fit import _fmt, fit_shared_chain, primitives_to_svg_d, reverse_primitives
from .svg_gradient import (
    build_svg_defs_and_fill_attr,
    build_svg_overlay_defs_and_els,
    fit_region_svg_fills,
    merge_gradient_regions_2x,
)

DEFAULT_V5_ONNX = Path(__file__).resolve().parents[1] / "weights" / "line_boundary_v5.onnx"
DEFAULT_V5_STAGE2_ONNX = Path(__file__).resolve().parents[1] / "weights" / "line_refiner_v5_stage2.onnx"
DEFAULT_V4_ONNX = Path(__file__).resolve().parents[1] / "weights" / "boundary_contour_v4.onnx"

# 4 curated per-region gradient stratification & Plan A S-CIELAB tiers: 低 (≤3阶) / 中 (≤5阶) / 高 (≤8阶) / 极致 (≤14阶)
COLOR_TIERS: dict[str, dict[str, object]] = {
    "low": {
        "label": "低",
        "max_grad_steps": 3,
        "max_stops": 5,
        "desc": "单区渐变最多 3 阶 · 赛璐璐硬分层 / 3D 打印精简友好",
        "target_colors": 56,
        "min_pal_dist": 0.026,
        "rd_scale": 1.45,
        "jnd_base": 4.6,
        "pal_merge_jnd": 4.0,
        "a_ricco": 20.0,
        "csf_small_gain": 9.0,
        "max_grad_rmse": 8.5,
        "tol": 0.36,
    },
    "medium": {
        "label": "中",
        "max_grad_steps": 5,
        "max_stops": 7,
        "desc": "单区渐变最多 5 阶 · 柔和均衡动漫分层与轻巧体积",
        "target_colors": 88,
        "min_pal_dist": 0.020,
        "rd_scale": 1.18,
        "jnd_base": 3.7,
        "pal_merge_jnd": 3.4,
        "a_ricco": 18.0,
        "csf_small_gain": 8.5,
        "max_grad_rmse": 6.8,
        "tol": 0.33,
    },
    "high": {
        "label": "高",
        "max_grad_steps": 8,
        "max_stops": 9,
        "desc": "单区渐变最多 8 阶 · 细腻腮红/肌肤光影（当前默认基准）",
        "target_colors": 128,
        "min_pal_dist": 0.015,
        "rd_scale": 1.00,
        "jnd_base": 3.0,
        "pal_merge_jnd": 2.8,
        "a_ricco": 16.0,
        "csf_small_gain": 8.0,
        "max_grad_rmse": 5.8,
        "tol": 0.30,
    },
    "ultra": {
        "label": "极致",
        "max_grad_steps": 14,
        "max_stops": 13,
        "desc": "单区渐变最多 14 阶 · 局部 PCA 微阶细分，近乎无断层",
        "target_colors": 224,
        "min_pal_dist": 0.008,
        "rd_scale": 0.62,
        "jnd_base": 2.0,
        "pal_merge_jnd": 1.7,
        "a_ricco": 10.0,
        "csf_small_gain": 6.0,
        "max_grad_rmse": 3.8,
        "tol": 0.24,
    },
}


@dataclass
class SubpixelVectorResult:
    svg_text: str
    width: int
    height: int
    n_regions: int
    n_chains: int
    n_colors: int
    cmd_counts: dict[str, int]
    preprocess_used: str
    patina_score: float
    seconds: float
    color_tier: str = "high"
    gradient_mode: str = "solid"
    gap_filler_width: float = 1.0
    n_linear_grads: int = 0
    n_radial_grads: int = 0
    cpp_accelerated: bool = False
    has_transparency: bool = False
    adaptive_source: str = "off"
    w_stroke_2x: float = 3.2
    output_profile: str = "lumina"
    matting_used: str = "off"
    outer_border_width: float = 0.0
    outer_border_color: str = ""


def _sample_primitives_xy(start: tuple[float, float], prims: list[tuple]) -> list[tuple[float, float]]:
    """Sample compact representative polygon points along fitted L/A/Q/C primitives for area validation."""
    pts: list[tuple[float, float]] = [(float(start[0]), float(start[1]))]
    cx, cy = float(start[0]), float(start[1])
    for pr in prims:
        cmd = pr[0]
        if cmd == "L":
            ex, ey = float(pr[1]), float(pr[2])
            pts.append((ex, ey))
            cx, cy = ex, ey
        elif cmd == "Q":
            qx, qy, ex, ey = float(pr[1]), float(pr[2]), float(pr[3]), float(pr[4])
            # Exact midpoint at t=0.5 catches curved zero-chord loops cleanly
            pts.append((0.25 * cx + 0.5 * qx + 0.25 * ex, 0.25 * cy + 0.5 * qy + 0.25 * ey))
            pts.append((ex, ey))
            cx, cy = ex, ey
        elif cmd == "C":
            x1, y1, x2, y2, ex, ey = (
                float(pr[1]), float(pr[2]), float(pr[3]), float(pr[4]), float(pr[5]), float(pr[6])
            )
            pts.append((0.125 * cx + 0.375 * x1 + 0.375 * x2 + 0.125 * ex, 0.125 * cy + 0.375 * y1 + 0.375 * y2 + 0.125 * ey))
            pts.append((ex, ey))
            cx, cy = ex, ey
        elif cmd == "A":
            r = abs(float(pr[1]))
            large_arc = int(pr[2])
            sweep = int(pr[3])
            ex, ey = float(pr[4]), float(pr[5])
            dx, dy = ex - cx, ey - cy
            chord = float(np.hypot(dx, dy))
            if chord > 1e-6:
                half = 0.5 * chord
                r_eff = max(r, half)
                d_c = float(np.sqrt(max(0.0, r_eff * r_eff - half * half)))
                sag = (r_eff + d_c) if large_arc else (r_eff - d_c)
                sgn = 1.0 if sweep == 1 else -1.0
                mx = 0.5 * (cx + ex) + sgn * sag * (dy / chord)
                my = 0.5 * (cy + ey) + sgn * sag * (-dx / chord)
                pts.append((mx, my))
            pts.append((ex, ey))
            cx, cy = ex, ey
    return pts


def _loop_abs_area(pts: list[tuple[float, float]]) -> float:
    n = len(pts)
    if n < 3:
        return 0.0
    acc = 0.0
    x0, y0 = pts[-1]
    for x1, y1 in pts:
        acc += x0 * y1 - x1 * y0
        x0, y0 = x1, y1
    return 0.5 * abs(acc)


def resolve_tier_params(
    color_tier: str = "high",
    *,
    target_colors: int | None = None,
    tol: float | None = None,
    max_grad_rmse: float | None = None,
) -> dict[str, object]:
    key = str(color_tier or "high").strip().lower()
    if key not in COLOR_TIERS:
        key = "high"
    cfg = dict(COLOR_TIERS[key])
    cfg["tier_key"] = key
    if target_colors is not None:
        cfg["target_colors"] = max(8, min(256, int(target_colors)))
    if tol is not None:
        cfg["tol"] = max(0.10, min(1.50, float(tol)))
    if max_grad_rmse is not None:
        cfg["max_grad_rmse"] = max(1.5, min(18.0, float(max_grad_rmse)))
    return cfg


def vectorize_image_subpixel(
    image_path: str | Path,
    *,
    color_tier: str = "high",
    target_colors: int | None = None,
    tol: float | None = None,
    preprocess_mode: str = "auto",
    unmix_iters: int = 2,
    n_taubin: int = 8,
    gap_filler_width: float = 1.0,
    min_region_area: float = 0.0,  # 0.0 = smart auto crumb cleanup; > 0 = absorb all regions < min_region_area (1x px^2)
    gradient_mode: str = "solid",  # "solid" (纯平涂渐变) | "svg_gradient" (真 SVG linear/radialGradient)
    output_profile: str = "auto",  # "auto" (solid->lumina, svg_gradient->standard) | "lumina" | "standard"
    max_grad_rmse: float | None = None,
    v4_onnx_path: Path | None = None,
    auto_params: str = "model",  # "off" | "heuristic" | "model" (auto-falls back to heuristic if ONNX missing)
    meta_override: MetaParams | None = None,
    meta_onnx_path: Path | None = None,
    auto_matting: bool = False,  # 0-MB V5-boundary-guided solid/gradient/checkerboard background removal
    matting_remove_holes: bool = True,  # also punch out enclosed background holes when auto_matting=True
    matting_tol: float = 24.0,  # RGB tolerance for zero-weight auto-matting (6..64)
    outer_border_width: float = 0.0,  # >0: uniform Euclidean colored die-cut outer border (1x px, 0..60)
    outer_border_color: str = "#ffffff",  # custom #rrggbb hex color for outer border
    progress_cb: Callable[[float, str], None] | None = None,
) -> SubpixelVectorResult:
    """Vectorize an illustration using unified subpixel shared-boundary planar fitting."""
    t0 = time.perf_counter()
    tier = resolve_tier_params(
        color_tier, target_colors=target_colors, tol=tol, max_grad_rmse=max_grad_rmse,
    )
    eff_colors = int(tier["target_colors"])
    exact_target_colors: int | None = (
        max(8, min(256, int(target_colors))) if target_colors is not None else None
    )
    eff_tol = float(tier["tol"])
    eff_min_pal_dist = float(tier["min_pal_dist"])
    eff_rd_scale = float(tier["rd_scale"])
    eff_jnd_base = float(tier.get("jnd_base", 3.0))
    eff_pal_jnd = float(tier.get("pal_merge_jnd", 2.4))
    tier_default_colors = int(COLOR_TIERS[str(tier["tier_key"])]["target_colors"])
    if exact_target_colors is not None and exact_target_colors > max(95, tier_default_colors):
        eff_pal_jnd = min(eff_pal_jnd, 2.8 * ((95.0 / float(exact_target_colors)) ** 0.65))
    eff_a_ricco = float(tier.get("a_ricco", 16.0))
    eff_csf_gain = float(tier.get("csf_small_gain", 8.0))
    eff_grad_rmse = float(tier["max_grad_rmse"])
    eff_max_steps = int(tier["max_grad_steps"])
    eff_max_stops = int(tier["max_stops"])
    gmode_raw = str(gradient_mode or "solid").strip().lower()
    if gmode_raw in ("flat", "flat_gradient", "solid_gradient", "lumina"):
        gmode = "solid"
    elif gmode_raw == "svg_gradient":
        gmode = "svg_gradient"
    else:
        gmode = "solid"
    prof_raw = str(output_profile or "auto").strip().lower()
    if prof_raw == "lumina":
        # Lumina Layer Studio native profile strictly enforces pure flat-color stepped gradients (no <defs>/gradient tags)
        gmode = "solid"
        eff_profile = "lumina"
    elif prof_raw == "standard":
        eff_profile = "standard"
    else:
        eff_profile = "lumina" if gmode == "solid" else "standard"

    def _prog(p: float, msg: str) -> None:
        if progress_cb is not None:
            try:
                progress_cb(p, msg)
            except Exception:
                pass

    _prog(0.04, "读取图像与原图预处理...")
    img_p = Path(image_path)
    alpha_1x: np.ndarray | None = None
    with Image.open(img_p) as im:
        bands = im.getbands()
        has_alpha_src = ("A" in bands) or ("a" in bands) or (im.info.get("transparency") is not None)
        if has_alpha_src:
            rgba = im.convert("RGBA")
            rgba_arr = np.asarray(rgba, dtype=np.uint8)
            a_ch = rgba_arr[:, :, 3]
            if bool(np.any(a_ch < 128)):
                alpha_1x = a_ch
                bg = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
                rgb = np.asarray(Image.alpha_composite(bg, rgba).convert("RGB"), dtype=np.uint8)
            else:
                rgb = rgba_arr[:, :, :3].copy()
        else:
            rgb = np.asarray(im.convert("RGB"), dtype=np.uint8)
    h, w = rgb.shape[:2]

    trans_2x: np.ndarray | None = None
    if alpha_1x is not None:
        alpha_2x = cv2.resize(alpha_1x, (w * 2, h * 2), interpolation=cv2.INTER_LINEAR)
        trans_2x = alpha_2x < 128
        if bool(np.all(trans_2x)):
            empty_svg = (
                '<?xml version="1.0" encoding="UTF-8"?>\n'
                f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">\n'
                "</svg>"
            )
            return SubpixelVectorResult(
                svg_text=empty_svg,
                width=w,
                height=h,
                n_regions=0,
                n_chains=0,
                n_colors=0,
                cmd_counts={},
                preprocess_used="off",
                patina_score=0.0,
                seconds=time.perf_counter() - t0,
                color_tier=str(tier["tier_key"]),
                gradient_mode=gmode,
                gap_filler_width=max(0.0, float(gap_filler_width)),
                has_transparency=True,
            )

    # 1. Fast Patina / Compression Analysis on untouched original 1x image (<15 ms)
    patina = assess_patina_level(rgb)
    clean_1x = rgb

    # 2. V5-First: Focused 7-ch V5 Line-Boundary CNN + Stage-2 Weak-Line Rescue on UNTOUCHED 1x image
    #    (locks 100% of thin/faint hairlines BEFORE any denoising/smoothing can ever break them!)
    _prog(0.18, "V5 先行推理原图锐利线条骨架与边界场（零断线保护）...")
    if v4_onnx_path is not None:
        v4 = infer_v4_field_onnx(clean_1x, onnx_path=v4_onnx_path)
    elif DEFAULT_V5_ONNX.is_file():
        v4 = infer_v5_field_onnx(clean_1x, DEFAULT_V5_ONNX, refine_stage2=True)
    else:
        v4 = infer_v4_field_onnx(clean_1x, onnx_path=DEFAULT_V4_ONNX)
    if alpha_1x is not None:
        trans_1x = (alpha_1x < 128).astype(np.uint8)
        k3 = np.ones((3, 3), dtype=np.uint8)
        sil_edge = (cv2.dilate(trans_1x, k3) != cv2.erode(trans_1x, k3)).astype(np.float32)
        v4.boundary = np.maximum(v4.boundary, sil_edge * 0.96)

    # 2a. Zero-Weight V5-Guided 2x Structure Restoration (anti-ringing 2x + 4:2:0 chroma align + V5-barrier DT + 2D shock)
    _prog(0.28, "执行 0 MB V5 结构化无断线修复与色域提纯...")
    prep = restore_structure_guided_2x(clean_1x, v4, mode=preprocess_mode, patina=patina)
    sr_2x = prep.sr_2x if prep.sr_2x is not None else cv2.resize(clean_1x, (w * 2, h * 2), interpolation=cv2.INTER_CUBIC)
    h2, w2 = sr_2x.shape[:2]

    # 2a. Optional Zero-Weight (0 MB) Automatic Background Matting (solid / smooth gradient / fake checkerboard)
    auto_bg_1x: np.ndarray | None = None
    matting_used = "off"
    if bool(auto_matting) and trans_2x is None:
        _prog(0.32, "执行 0 MB V5 边界防漏自动抠图与前景去溢色...")
        bg_1x_cand, matting_used = compute_zero_weight_bg_mask_1x(
            clean_1x,
            v4.boundary,
            remove_holes=bool(matting_remove_holes),
            tol_rgb=float(matting_tol),
        )
        if bool(np.any(bg_1x_cand)):
            auto_bg_1x = bg_1x_cand
            # Pre-despill & gentle silhouette wall reinforcement ONLY on fake checkerboard backgrounds
            # (whose alternating gray/white tiles bleed across foreground edges). On clean solid/gradient
            # backgrounds, V5's continuous subpixel boundary + Stage-3 AA unmixing already produce razor-smooth
            # silhouettes — applying 1x INTER_NEAREST despill + 1x binary `sil_m * 0.92` bakes jagged teeth ("毛边")!
            if matting_used.startswith("checkerboard"):
                bg_prob_2x = cv2.resize(auto_bg_1x.astype(np.float32), (w2, h2), interpolation=cv2.INTER_LINEAR)
                bg_2x_init = cv2.GaussianBlur(bg_prob_2x, (5, 5), 1.0) >= 0.50
                sr_2x = despill_foreground_2x(sr_2x, bg_2x_init, max_dist_2x=5.0)
                k3 = np.ones((3, 3), dtype=np.uint8)
                sil_m = (
                    cv2.dilate(auto_bg_1x.astype(np.uint8), k3) != cv2.erode(auto_bg_1x.astype(np.uint8), k3)
                ).astype(np.float32)
                v4.boundary = np.maximum(v4.boundary, cv2.GaussianBlur(sil_m, (3, 3), 0.7) * 0.75)

    # 2b. Scale- & Quality-Adaptive Parameter Resolution (Tier 1 heuristic / Tier 2 ONNX residual model)
    adaptive_cfg = resolve_adaptive_config(
        clean_1x,
        v4,
        patina_score=float(prep.patina_score),
        mode=str(auto_params),
        meta_override=meta_override,
        onnx_path=meta_onnx_path,
    )
    eff_tol_used = eff_tol * float(adaptive_cfg.tol_scale)
    use_adaptive = str(auto_params).strip().lower() != "off" or meta_override is not None
    eff_taubin = max(4, min(16, int(round(float(n_taubin) * float(adaptive_cfg.n_taubin_scale)))))

    # 2c. Pre-Stage-3 Super-Gradient Overlay Cavity Discovery & 2x Physical Layer Separation
    #     Runs BEFORE Stage 3 so World 1 (V5 clear contours, text, strokes, frames) and World 2
    #     (super-gradient cavities partitioned strictly on pure `G_2x`) are 100% disjoint!
    #     Fast early exit (~15-30ms, returns []) on regular cel/anime/flat/pure-gradient illustrations!
    excl_ov_1x: np.ndarray | None = None
    if alpha_1x is not None:
        excl_ov_1x = alpha_1x < 128
    if auto_bg_1x is not None and bool(np.any(auto_bg_1x)):
        excl_ov_1x = auto_bg_1x if excl_ov_1x is None else (excl_ov_1x | auto_bg_1x)

    overlay_cavities: list[AlphaOverlayCavity] = detect_and_decompose_alpha_overlays_2x(
        clean_1x,
        v4.boundary,
        trans_1x=excl_ov_1x,
        min_region_area_px=max(0.0, float(min_region_area)),
        sr_2x=sr_2x,
    )
    overlay_mask_2x: np.ndarray | None = None
    if overlay_cavities:
        overlay_mask_2x = np.zeros((h2, w2), dtype=bool)
        for cav in overlay_cavities:
            y0_c, y1_c, x0_c, x1_c = cav.bbox_1x
            overlay_mask_2x[y0_c * 2 : y1_c * 2, x0_c * 2 : x1_c * 2] |= cav.m_2x

    # 3. World 1 — Unified Single-Layer First-Class CNN Skeleton + Plan A S-CIELAB Planar Segmentation
    #    (When super-gradient overlay cavities are present, they are masked out as an immutable void so
    #     original clear contours/text/strokes partition with 0% interference and 0% palette theft!)
    _prog(0.46, f"一等公民骨架保护与 S-CIELAB 感知并色 · {tier['label']} 档分阶（单区 ≤{eff_max_steps} 阶）...")
    reg_2x, reg_pal, pal_hexes, sr_clean_2x = segment_unified_planar_2x(
        sr_2x,
        v4,
        target_colors=eff_colors,
        exact_target_colors=exact_target_colors,
        unmix_iters=unmix_iters,
        rd_scale=eff_rd_scale,
        min_pal_dist=eff_min_pal_dist,
        max_grad_steps=eff_max_steps,
        subdivide_gradients=(eff_max_steps >= 10 and gmode == "solid"),
        jnd_base=eff_jnd_base,
        pal_merge_jnd=eff_pal_jnd,
        a_ricco=eff_a_ricco,
        csf_small_gain=eff_csf_gain,
        min_region_area_px=max(0.0, float(min_region_area)),
        adaptive_cfg=adaptive_cfg if use_adaptive else None,
        exclude_mask_2x=overlay_mask_2x,
    )

    # 3a. World 2 (Solid Mode) — Partition Super-Gradient Cavities Exclusively on `G_2x` + 2x Alpha
    #     and slot cleanly into the masked-out void (zero overwrite of World-1 clear boundaries!)
    if overlay_cavities and gmode == "solid":
        _prog(0.52, f"执行 2× 纯净背景 G_2x 独立分阶与图层合成（{len(overlay_cavities)} 个渐变叠加腔）...")
        reg_2x, reg_pal, pal_hexes, sr_2x, v4.boundary = apply_alpha_overlays_solid_2x(
            reg_2x,
            reg_pal,
            pal_hexes,
            sr_2x,
            v4.boundary,
            overlay_cavities,
            max_grad_steps=eff_max_steps,
            min_region_area_px=max(0.0, float(min_region_area)),
            pre_masked=True,
        )

    # 3b. Snap auto-matting mask cleanly to 2x planar regions & optionally grow constant-distance colored outer border
    if auto_bg_1x is not None and bool(np.any(auto_bg_1x)):
        trans_2x = snap_bg_mask_to_planar_regions_2x(reg_2x, auto_bg_1x)

    eff_border_w = max(0.0, min(60.0, float(outer_border_width or 0.0)))
    eff_border_col = normalize_hex_color(outer_border_color, default="#ffffff") if eff_border_w > 0.0 else ""
    sentinel_hex = "#ffffff"
    applied_border_w = 0.0
    border_mask_2x: np.ndarray | None = None
    border_rgb_u8: tuple[int, int, int] | None = None
    if trans_2x is not None and bool(np.any(trans_2x)) and eff_border_w > 0.0:
        _prog(0.56, f"生成 {eff_border_w:g}px 等距有色外描边 ({eff_border_col})...")
        prev_trans_2x = trans_2x
        reg_2x, reg_pal, pal_hexes, trans_2x, sr_2x, v4.boundary = add_colored_outer_border_2x(
            reg_2x,
            reg_pal,
            pal_hexes,
            trans_2x,
            sr_2x,
            v4.boundary,
            border_width_px=eff_border_w,
            border_color=eff_border_col,
        )
        applied_border_w = eff_border_w
        br_u, bg_u, bb_u = hex_to_rgb_u8(eff_border_col)
        border_rgb_u8 = (br_u, bg_u, bb_u)
        bm_cand = prev_trans_2x & (~trans_2x)
        if bool(np.any(bm_cand)):
            border_mask_2x = bm_cand
        sentinel_hex = "#1c1c1c" if (0.299 * br_u + 0.587 * bg_u + 0.114 * bb_u) >= 128.0 else "#e4e4e4"

    # Isolate transparent exterior/holes cleanly before gradient merging & planar graph extraction
    trans_rids: set[int] = set()
    if trans_2x is not None and bool(np.any(trans_2x)):
        bg_pal_idx = len(pal_hexes)
        pal_hexes = list(pal_hexes) + [sentinel_hex]
        bg_rid_raw = int(reg_2x.max()) + 1
        reg_2x = np.where(trans_2x, bg_rid_raw, reg_2x).astype(np.int32)
        uniq_r, inv_r = np.unique(reg_2x, return_inverse=True)
        reg_2x = inv_r.reshape(h2, w2).astype(np.int32)
        new_reg_pal = np.empty(len(uniq_r), dtype=np.int32)
        for new_id, old_id in enumerate(uniq_r.tolist()):
            if old_id == bg_rid_raw:
                new_reg_pal[new_id] = bg_pal_idx
                trans_rids.add(new_id)
            else:
                new_reg_pal[new_id] = int(reg_pal[old_id])
        reg_pal = new_reg_pal

    border_rids: set[int] = set()
    if border_mask_2x is not None:
        n_cur_b = int(reg_2x.max()) + 1
        tot_b = np.bincount(reg_2x.ravel(), minlength=n_cur_b)
        hit_b = np.bincount(reg_2x[border_mask_2x].ravel(), minlength=n_cur_b)
        border_rids = {int(r) for r in range(n_cur_b) if tot_b[r] > 0 and hit_b[r] > 0.5 * tot_b[r]}

    pal_rgbs = np.array(
        [[int(hx[1:3], 16), int(hx[3:5], 16), int(hx[5:7], 16)] for hx in pal_hexes],
        dtype=np.uint8,
    )
    pal_gray = (0.299 * pal_rgbs[:, 0] + 0.587 * pal_rgbs[:, 1] + 0.114 * pal_rgbs[:, 2]).astype(np.float32) / 255.0
    pal_plab = srgb_to_toe_oklab(pal_rgbs)

    # 3c. True SVG Gradient Mode (`<linearGradient>` + circular / off-center focal / elliptical `<radialGradient>`)
    # Uses continuous V5-restored `sr_2x` (never stale/stepped colors) while locking `trans_rids`, `border_rids` & V5 strokes!
    radial_hints: set[int] = set()
    sr_grad_2x: np.ndarray = sr_clean_2x
    bnd_grad_2x: np.ndarray | None = None
    overlay_rid_map: dict[int, AlphaOverlayCavity] = {}
    if gmode == "svg_gradient":
        if overlay_cavities:
            _prog(0.58, f"构建 2× 物理分离真渐变图层与羽化叠加蒙版（{len(overlay_cavities)} 个腔）...")
            reg_2x, reg_pal, pal_hexes, sr_2x, v4.boundary, overlay_rid_map = prepare_alpha_overlays_truesvg_2x(
                reg_2x, reg_pal, pal_hexes, sr_2x, v4.boundary, overlay_cavities, pre_masked=True,
            )
            n_ov_cur = int(reg_2x.max()) + 1
            tot_ov = np.bincount(reg_2x.ravel(), minlength=n_ov_cur)
            if trans_2x is not None:
                t_ov = np.bincount(reg_2x[trans_2x].ravel(), minlength=n_ov_cur)
                trans_rids = {int(r) for r in range(n_ov_cur) if tot_ov[r] > 0 and t_ov[r] > 0.5 * tot_ov[r]}
            if border_mask_2x is not None:
                b_ov = np.bincount(reg_2x[border_mask_2x].ravel(), minlength=n_ov_cur)
                border_rids = {int(r) for r in range(n_ov_cur) if tot_ov[r] > 0 and b_ov[r] > 0.5 * tot_ov[r]}
            pal_rgbs = np.array(
                [[int(hx[1:3], 16), int(hx[3:5], 16), int(hx[5:7], 16)] for hx in pal_hexes],
                dtype=np.uint8,
            )
            pal_gray = (0.299 * pal_rgbs[:, 0] + 0.587 * pal_rgbs[:, 1] + 0.114 * pal_rgbs[:, 2]).astype(np.float32) / 255.0
            pal_plab = srgb_to_toe_oklab(pal_rgbs)

        _prog(0.60, "合并平滑渐变域并拟合真 SVG 线性 / 径向渐变...")
        bnd_2x = cv2.resize(v4.boundary.astype(np.float32), (w2, h2), interpolation=cv2.INTER_LINEAR)
        if trans_2x is not None:
            bnd_2x = np.where(trans_2x, 1.0, bnd_2x)
        if border_mask_2x is not None:
            bnd_2x = np.where(border_mask_2x, 1.0, bnd_2x)
        bnd_grad_2x = bnd_2x
        # Sample True SVG gradients directly from the un-shocked original continuous RGB (never shock-flattened
        # cel plateaus!) with only gentle bilateral denoising on heavy-patina JPEGs so oil brushwork, silk sheen,
        # and subtle matte armor shading stay 100% rich and faithful.
        orig_2x = cv2.resize(rgb, (w2, h2), interpolation=cv2.INTER_CUBIC)
        if float(prep.patina_score) >= 0.45:
            sr_grad_2x = cv2.bilateralFilter(orig_2x, 5, 11.0, 2.5)
        else:
            sr_grad_2x = orig_2x
        if border_mask_2x is not None and border_rgb_u8 is not None:
            sr_grad_2x = sr_grad_2x.copy()
            sr_grad_2x[border_mask_2x] = border_rgb_u8
        lc_1x = getattr(v4, "line_center", None)
        lc_grad_2x = (
            cv2.resize(lc_1x.astype(np.float32), (w2, h2), interpolation=cv2.INTER_LINEAR)
            if lc_1x is not None
            else None
        )
        skel_grad_2x = (lc_grad_2x >= 0.45) if lc_grad_2x is not None else None
        reg_2x, reg_pal, radial_hints = merge_gradient_regions_2x(
            reg_2x,
            reg_pal,
            pal_plab,
            sr_grad_2x,
            bnd_2x,
            max_grad_rmse=eff_grad_rmse,
            locked_rids=trans_rids | border_rids | set(overlay_rid_map.keys()),
            skel_2x=skel_grad_2x,
            lc_2x=lc_grad_2x,
            max_stops=eff_max_stops,
        )
        n_cur = int(reg_2x.max()) + 1
        tot_cnt = np.bincount(reg_2x.ravel(), minlength=n_cur)
        if trans_2x is not None:
            t_cnt = np.bincount(reg_2x[trans_2x].ravel(), minlength=n_cur)
            trans_rids = {int(r) for r in range(n_cur) if tot_cnt[r] > 0 and t_cnt[r] > 0.5 * tot_cnt[r]}
        if border_mask_2x is not None:
            b_cnt = np.bincount(reg_2x[border_mask_2x].ravel(), minlength=n_cur)
            border_rids = {int(r) for r in range(n_cur) if tot_cnt[r] > 0 and b_cnt[r] > 0.5 * tot_cnt[r]}
        if overlay_cavities:
            new_ov_map: dict[int, AlphaOverlayCavity] = {}
            for cav in overlay_cavities:
                y0_c, y1_c, x0_c, x1_c = cav.bbox_1x
                sub_r = reg_2x[y0_c * 2 : y1_c * 2, x0_c * 2 : x1_c * 2][cav.m_2x]
                if sub_r.size > 0:
                    vals_r, cnts_r = np.unique(sub_r, return_counts=True)
                    best_r = int(vals_r[int(np.argmax(cnts_r))])
                    if best_r not in trans_rids and best_r not in border_rids:
                        new_ov_map[best_r] = cav
            overlay_rid_map = new_ov_map

    reg_gray = pal_gray[reg_pal].copy()
    reg_plab = pal_plab[reg_pal]
    if gmode == "svg_gradient":
        # Merged gradient regions do NOT have a constant luminosity across their border!
        # Mark spatially-varying regions (`std >= 0.035`) with `-1.0` so subpixel iso-contour pull
        # samples local boundary luminosity instead of a stale single-band palette average.
        n_cur = int(reg_2x.max()) + 1
        g_sr = (
            0.299 * sr_grad_2x[:, :, 0].astype(np.float64)
            + 0.587 * sr_grad_2x[:, :, 1].astype(np.float64)
            + 0.114 * sr_grad_2x[:, :, 2].astype(np.float64)
        ) / 255.0
        fl_g = reg_2x.ravel()
        cnt_g = np.maximum(np.bincount(fl_g, minlength=n_cur).astype(np.float64), 1.0)
        mu_g = np.bincount(fl_g, weights=g_sr.ravel(), minlength=n_cur) / cnt_g
        var_g = np.maximum(0.0, np.bincount(fl_g, weights=(g_sr.ravel() ** 2), minlength=n_cur) / cnt_g - mu_g * mu_g)
        reg_gray = np.where(np.sqrt(var_g) >= 0.035, -1.0, mu_g).astype(np.float32)
    # Transparent exterior & colored outer border regions carry original background AA on the inner foreground
    # seam (white, black, colored, or smooth gradient) and synthetic border AA on the outer die-cut seam ->
    # sample local `sr_2x` flanks (`-1.0`) so BOTH inner & outer seams stay razor-smooth for any bg/border color!
    for br_id in border_rids | trans_rids | set(overlay_rid_map.keys()):
        if 0 <= br_id < len(reg_gray):
            reg_gray[br_id] = -1.0

    # 4. Exact Topological Planar Shared-Boundary Graph + Subpixel Iso-Contour & T-Junction Relaxation
    _prog(0.70, "构建亚像素共享边界平面拓扑图与 T 结点平滑...")
    graph = extract_subpixel_planar_graph(
        reg_2x, sr_2x, v4, reg_gray=reg_gray, reg_plab=reg_plab,
        n_taubin=eff_taubin,
        disp_scale=float(adaptive_cfg.disp_scale),
        preserve_fine_rims=use_adaptive and adaptive_cfg.refine_halos,
    )

    # 4b. Fit analytical SVG `<linearGradient>` / `<radialGradient>` fills if requested
    fill_specs = None
    if gmode == "svg_gradient":
        fill_specs = fit_region_svg_fills(
            reg_2x,
            reg_pal,
            pal_hexes,
            sr_grad_2x,
            bnd_2x=bnd_grad_2x,
            radial_hints=radial_hints,
            locked_rids=trans_rids | set(overlay_rid_map.keys()),
            exact_solid_rids=border_rids,
            skel_2x=skel_grad_2x,
            min_grad_area_2x=100,
            max_stops=eff_max_stops,
            max_grad_rmse=eff_grad_rmse,
        )

    # 5. Fit EVERY Shared Chain ONCE with Multi-Primitive (`L`, `A`, `Q`, `C`) + exact analytical reverse
    #    (transparent C++17 batch accelerator when DLL is available, 100% pure-Python fallback otherwise)
    _prog(0.84, "多图元共享链拟合 (L / A / Q / C)...")
    from .subpixel_accel_cpp import fit_all_shared_chains_cpp, is_cpp_available

    cpp_fit = fit_all_shared_chains_cpp(graph.chains, tol=eff_tol_used)
    cpp_used = cpp_fit is not None or is_cpp_available()
    fitted_fwd_d: dict[int, tuple[tuple[float, float], str, float]] = {}
    fitted_rev_d: dict[int, tuple[tuple[float, float], str, float]] = {}
    cmd_counter: Counter[str] = Counter()

    if cpp_fit is not None:
        fitted_fwd_d, fitted_rev_d, cmd_counter = cpp_fit
    else:
        for ch in graph.chains:
            ch_tol = max(eff_tol_used * 1.65, 0.50) if ch.is_soft_grad else eff_tol_used
            if ch.is_fine_rim:
                ch_tol = min(ch_tol, 0.10)
            start_f, prims_f = fit_shared_chain(ch, tol=ch_tol)
            start_r, prims_r = reverse_primitives(start_f, prims_f)
            pts_f = _sample_primitives_xy(start_f, prims_f)
            shoe_f = 0.0
            for idx_p in range(len(pts_f) - 1):
                x0_p, y0_p = pts_f[idx_p]
                x1_p, y1_p = pts_f[idx_p + 1]
                shoe_f += x0_p * y1_p - x1_p * y0_p
            fitted_fwd_d[ch.chain_id] = (start_f, primitives_to_svg_d(prims_f), shoe_f)
            fitted_rev_d[ch.chain_id] = (start_r, primitives_to_svg_d(prims_r), -shoe_f)
            for pr in prims_f:
                cmd_counter[pr[0]] += 1

    # 6. Assemble Region Paths (each region traverses exact shared chains -> 0 gaps, 0 overlap, 0 zero-area loops)
    _prog(0.94, "组装无重叠 SVG 矢量路径...")
    reg_areas = np.bincount(reg_2x.ravel(), minlength=graph.n_regions)
    reg_order = np.argsort(-reg_areas).tolist()

    defs_lines: list[str] = []
    region_paths: list[tuple[str, str, list[str]]] = []
    used_colors: set[str] = set()
    n_lin_g = 0
    n_rad_g = 0

    for rid in reg_order:
        if rid in trans_rids:
            continue
        loops = graph.region_loops[rid]
        if not loops:
            continue
        subpaths: list[str] = []
        for loop_cids in loops:
            if not loop_cids:
                continue
            first_scid = loop_cids[0]
            first_entry = fitted_fwd_d[first_scid] if first_scid > 0 else fitted_rev_d[-first_scid]
            s_pt = first_entry[0]
            seg_strs = [f"M{_fmt(s_pt[0])} {_fmt(s_pt[1])}"]
            shoe_sum = 0.0
            for scid in loop_cids:
                entry = fitted_fwd_d[scid] if scid > 0 else fitted_rev_d[-scid]
                d_seg = entry[1]
                if d_seg:
                    seg_strs.append(d_seg)
                shoe_sum += entry[2]
            # Skip degenerate zero-area / 2-point back-and-forth subpaths so Lumina Studio receives 0 area_collapse fragments
            if 0.5 * abs(shoe_sum) < 1e-3:
                continue
            seg_strs.append("Z")
            subpaths.append("".join(seg_strs))
        if subpaths:
            d_joined = " ".join(subpaths)
            overlay_els: list[str] = []
            if rid in overlay_rid_map:
                fill_attr, overlay_els, d_lin, d_rad = build_alpha_overlay_truesvg_defs_and_els(
                    rid,
                    d_joined,
                    overlay_rid_map[rid],
                    defs_lines,
                    max_stops=eff_max_stops,
                    tol=eff_tol_used,
                    min_region_area_px=max(0.0, float(min_region_area)),
                )
                n_lin_g += d_lin
                n_rad_g += d_rad
                used_colors.add(pal_hexes[int(reg_pal[rid])].lower())
            elif fill_specs is not None:
                sp = fill_specs[rid]
                fill_attr = build_svg_defs_and_fill_attr(rid, sp, defs_lines)
                if sp.kind == "linear" and fill_attr.startswith("url("):
                    n_lin_g += 1
                    used_colors.add(sp.solid_hex.lower())
                elif sp.kind in ("radial", "radial_focal", "radial_ellip") and fill_attr.startswith("url("):
                    n_rad_g += 1
                    used_colors.add(sp.solid_hex.lower())
                else:
                    used_colors.add(fill_attr.lower())
                if sp.overlays:
                    overlay_els = build_svg_overlay_defs_and_els(rid, d_joined, sp.overlays, defs_lines)
                    n_rad_g += len(sp.overlays)
            else:
                fill_attr = pal_hexes[int(reg_pal[rid])]
                used_colors.add(fill_attr.lower())
            region_paths.append((fill_attr, d_joined, overlay_els))

    # 7. Serialize Clean SVG
    #    - `lumina` profile: zero `<g>` wrappers & zero `<defs>`, strictly top-level `<path>` elements so
    #      Lumina Layer Studio hits BOTH native C++ `lumina-svg-core` AND `_is_strict_top_level_path_svg`,
    #      with byte-exact `_is_common_generated_gap_filler_path_tag` (`stroke-width="2"`) when gap-filler is on.
    #    - `standard` profile: grouped `<defs>` + `<g id="gap-filler">` + `<g id="planar-fills">` (for `svg_gradient`).
    svg_lines = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">',
    ]
    gfw = max(0.0, float(gap_filler_width))
    has_trans = bool(trans_rids)

    if eff_profile == "lumina" and not defs_lines:
        if gfw > 0.0:
            # Exact byte layout for Lumina's `_is_common_generated_gap_filler_path_tag` (`stroke-width="2"`, 16 quotes);
            # keep thin stroke on RGBA transparent exteriors so transparent margins never halo.
            sw_s = _fmt(min(gfw, 1.0)) if has_trans else "2"
            for fill_attr, d_str, _ in reversed(region_paths):
                svg_lines.append(
                    f'<path class="qq3d-gap-filler" d="{d_str}" fill="none" stroke="{fill_attr}" '
                    f'stroke-width="{sw_s}" stroke-linejoin="round" stroke-linecap="round" '
                    f'vector-effect="non-scaling-stroke"/>'
                )
        for fill_attr, d_str, _ in region_paths:
            svg_lines.append(f'<path fill="{fill_attr}" fill-rule="evenodd" stroke="none" d="{d_str}"/>')
    else:
        if defs_lines:
            svg_lines.append("  <defs>")
            svg_lines.extend(defs_lines)
            svg_lines.append("  </defs>")
        if gfw > 0.0:
            sw_s = _fmt(min(gfw, 1.0)) if has_trans else _fmt(gfw)
            svg_lines.append('  <g id="gap-filler" class="qq3d-gap-filler">')
            for fill_attr, d_str, _ in reversed(region_paths):
                svg_lines.append(
                    f'    <path class="qq3d-gap-filler" d="{d_str}" fill="none" stroke="{fill_attr}" '
                    f'stroke-width="{sw_s}" stroke-linejoin="round" stroke-linecap="round" '
                    f'vector-effect="non-scaling-stroke"/>'
                )
            svg_lines.append("  </g>")
        svg_lines.append('  <g id="planar-fills" stroke="none">')
        for fill_attr, d_str, overlay_els in region_paths:
            svg_lines.append(f'    <path fill="{fill_attr}" fill-rule="evenodd" stroke="none" d="{d_str}"/>')
            if overlay_els:
                svg_lines.extend(overlay_els)
        svg_lines.append("  </g>")
    svg_lines.append("</svg>")
    svg_text = "\n".join(svg_lines)

    dt = time.perf_counter() - t0
    _prog(1.0, "完成")
    return SubpixelVectorResult(
        svg_text=svg_text,
        width=w,
        height=h,
        n_regions=len(region_paths),
        n_chains=len(graph.chains),
        n_colors=len(used_colors) if used_colors else len(pal_hexes),
        cmd_counts=dict(cmd_counter),
        preprocess_used=prep.effective_mode,
        patina_score=float(prep.patina_score),
        seconds=dt,
        color_tier=str(tier["tier_key"]),
        gradient_mode=gmode,
        gap_filler_width=gfw,
        n_linear_grads=n_lin_g,
        n_radial_grads=n_rad_g,
        cpp_accelerated=cpp_used,
        has_transparency=has_trans,
        adaptive_source=str(adaptive_cfg.meta.source),
        w_stroke_2x=float(adaptive_cfg.stats.w_stroke_2x),
        output_profile=eff_profile,
        matting_used=matting_used,
        outer_border_width=applied_border_w,
        outer_border_color=eff_border_col if applied_border_w > 0.0 else "",
    )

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

from .boundary_net_v4 import infer_v4_field_onnx
from .cavity_color import srgb_to_toe_oklab
from .deblur_quant import segment_unified_planar_2x
from .planar_graph import extract_subpixel_planar_graph
from .preprocess import preprocess_patina_image
from .primitive_fit import _fmt, fit_shared_chain, primitives_to_svg_d, reverse_primitives
from .svg_gradient import build_svg_defs_and_fill_attr, fit_region_svg_fills, merge_gradient_regions_2x

DEFAULT_V4_ONNX = Path(__file__).resolve().parents[1] / "weights" / "boundary_contour_v4.onnx"

# 4 curated per-region gradient stratification tiers: 低 (≤3阶) / 中 (≤5阶) / 高 (≤8阶) / 极致 (≤14阶)
COLOR_TIERS: dict[str, dict[str, object]] = {
    "low": {
        "label": "低",
        "max_grad_steps": 3,
        "max_stops": 3,
        "desc": "单区渐变最多 3 阶 · 赛璐璐硬分层 / 3D 打印精简友好",
        "target_colors": 56,
        "min_pal_dist": 0.026,
        "rd_scale": 1.45,
        "max_grad_rmse": 8.0,
        "tol": 0.36,
    },
    "medium": {
        "label": "中",
        "max_grad_steps": 5,
        "max_stops": 5,
        "desc": "单区渐变最多 5 阶 · 柔和均衡动漫分层与轻巧体积",
        "target_colors": 88,
        "min_pal_dist": 0.020,
        "rd_scale": 1.18,
        "max_grad_rmse": 6.8,
        "tol": 0.33,
    },
    "high": {
        "label": "高",
        "max_grad_steps": 8,
        "max_stops": 7,
        "desc": "单区渐变最多 8 阶 · 细腻腮红/肌肤光影（当前默认基准）",
        "target_colors": 128,
        "min_pal_dist": 0.015,
        "rd_scale": 1.00,
        "max_grad_rmse": 5.8,
        "tol": 0.30,
    },
    "ultra": {
        "label": "极致",
        "max_grad_steps": 14,
        "max_stops": 12,
        "desc": "单区渐变最多 14 阶 · 局部 PCA 微阶细分，近乎无断层",
        "target_colors": 224,
        "min_pal_dist": 0.008,
        "rd_scale": 0.62,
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
    gradient_mode: str = "solid",  # "solid" (pure flat fills) | "svg_gradient" (true SVG linear/radialGradient)
    max_grad_rmse: float | None = None,
    v4_onnx_path: Path | None = None,
    progress_cb: Callable[[float, str], None] | None = None,
) -> SubpixelVectorResult:
    """Vectorize an illustration using unified subpixel shared-boundary planar fitting."""
    t0 = time.perf_counter()
    tier = resolve_tier_params(
        color_tier, target_colors=target_colors, tol=tol, max_grad_rmse=max_grad_rmse,
    )
    eff_colors = int(tier["target_colors"])
    eff_tol = float(tier["tol"])
    eff_min_pal_dist = float(tier["min_pal_dist"])
    eff_rd_scale = float(tier["rd_scale"])
    eff_grad_rmse = float(tier["max_grad_rmse"])
    eff_max_steps = int(tier["max_grad_steps"])
    eff_max_stops = int(tier["max_stops"])
    gmode = str(gradient_mode or "solid").strip().lower()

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
        if im.mode in ("RGBA", "LA") or (im.mode == "P" and "transparency" in im.info):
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

    # 1. Image Preprocessing (`core/preprocess.py`) -> clean 1x + clean 2x
    prep = preprocess_patina_image(rgb, mode=preprocess_mode)
    clean_1x = prep.rgb_1x
    if prep.sr_2x is not None:
        sr_2x = prep.sr_2x
    else:
        sr_2x = cv2.resize(clean_1x, (w * 2, h * 2), interpolation=cv2.INTER_CUBIC)
    h2, w2 = sr_2x.shape[:2]

    # 2. Stage 1 V4 CNN ONLY (NO Stage 2 refiner!)
    _prog(0.24, "推理一阶 V4 神经边界与角点场...")
    onnx_p = v4_onnx_path or DEFAULT_V4_ONNX
    v4 = infer_v4_field_onnx(clean_1x, onnx_path=onnx_p)
    if alpha_1x is not None:
        trans_1x = (alpha_1x < 128).astype(np.uint8)
        k3 = np.ones((3, 3), dtype=np.uint8)
        sil_edge = (cv2.dilate(trans_1x, k3) != cv2.erode(trans_1x, k3)).astype(np.float32)
        v4.boundary = np.maximum(v4.boundary, sil_edge * 0.96)

    # 3. Unified Single-Layer AA-Unmixed Planar Segmentation (no ink layer!)
    _prog(0.46, f"渐变扩散去噪与 {tier['label']} 档分阶（单区 ≤{eff_max_steps} 阶）...")
    reg_2x, reg_pal, pal_hexes, sr_clean_2x = segment_unified_planar_2x(
        sr_2x,
        v4,
        target_colors=eff_colors,
        unmix_iters=unmix_iters,
        rd_scale=eff_rd_scale,
        min_pal_dist=eff_min_pal_dist,
        max_grad_steps=eff_max_steps,
        subdivide_gradients=(eff_max_steps >= 10 and gmode == "solid"),
    )

    # Isolate transparent exterior/holes cleanly before gradient merging & planar graph extraction
    trans_rids: set[int] = set()
    if trans_2x is not None and bool(np.any(trans_2x)):
        bg_pal_idx = len(pal_hexes)
        pal_hexes = list(pal_hexes) + ["#ffffff"]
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

    pal_rgbs = np.array(
        [[int(hx[1:3], 16), int(hx[3:5], 16), int(hx[5:7], 16)] for hx in pal_hexes],
        dtype=np.uint8,
    )
    pal_gray = (0.299 * pal_rgbs[:, 0] + 0.587 * pal_rgbs[:, 1] + 0.114 * pal_rgbs[:, 2]).astype(np.float32) / 255.0
    pal_plab = srgb_to_toe_oklab(pal_rgbs)

    # 3b. Optional True SVG Gradient Mode
    radial_hints: set[int] = set()
    if gmode == "svg_gradient":
        _prog(0.60, "合并软渐变域并拟合线性/椭圆径向渐变...")
        bnd_2x = cv2.resize(v4.boundary.astype(np.float32), (w2, h2), interpolation=cv2.INTER_LINEAR)
        if trans_2x is not None:
            bnd_2x = np.where(trans_2x, 1.0, bnd_2x)
        reg_2x, reg_pal, radial_hints = merge_gradient_regions_2x(
            reg_2x, reg_pal, pal_plab, sr_clean_2x, bnd_2x, max_grad_rmse=eff_grad_rmse,
        )
        if trans_2x is not None:
            n_cur = int(reg_2x.max()) + 1
            tot_cnt = np.bincount(reg_2x.ravel(), minlength=n_cur)
            t_cnt = np.bincount(reg_2x[trans_2x].ravel(), minlength=n_cur)
            trans_rids = {int(r) for r in range(n_cur) if tot_cnt[r] > 0 and t_cnt[r] > 0.5 * tot_cnt[r]}

    reg_gray = pal_gray[reg_pal]
    reg_plab = pal_plab[reg_pal]

    # 4. Exact Topological Planar Shared-Boundary Graph + Subpixel Iso-Contour & T-Junction Relaxation
    _prog(0.70, "构建亚像素共享边界平面拓扑图与 T 结点平滑...")
    graph = extract_subpixel_planar_graph(
        reg_2x, sr_2x, v4, reg_gray=reg_gray, reg_plab=reg_plab, n_taubin=n_taubin,
    )

    # 4b. Fit analytical SVG `<linearGradient>` / `<radialGradient>` fills if requested
    fill_specs = None
    if gmode == "svg_gradient":
        fill_specs = fit_region_svg_fills(
            reg_2x, reg_pal, pal_hexes, sr_clean_2x,
            radial_hints=radial_hints, min_grad_area_2x=160, max_stops=eff_max_stops,
        )

    # 5. Fit EVERY Shared Chain ONCE with Multi-Primitive (`L`, `A`, `Q`, `C`) + exact analytical reverse
    _prog(0.84, "多图元共享链拟合 (L / A / Q / C)...")
    cpp_used = False
    fitted_fwd_d: dict[int, tuple[tuple[float, float], str]] = {}
    fitted_rev_d: dict[int, tuple[tuple[float, float], str]] = {}
    cmd_counter: Counter[str] = Counter()

    try:
        from .subpixel_accel_cpp import fit_all_shared_chains_cpp, is_cpp_available

        if is_cpp_available():
            fitted_fwd_d, fitted_rev_d, cmd_counter = fit_all_shared_chains_cpp(graph.chains, tol=eff_tol)
            cpp_used = True
    except Exception:
        cpp_used = False

    if not cpp_used:
        for ch in graph.chains:
            ch_tol = max(eff_tol * 1.65, 0.50) if ch.is_soft_grad else eff_tol
            start_f, prims_f = fit_shared_chain(ch, tol=ch_tol)
            start_r, prims_r = reverse_primitives(start_f, prims_f)
            fitted_fwd_d[ch.chain_id] = (start_f, primitives_to_svg_d(prims_f))
            fitted_rev_d[ch.chain_id] = (start_r, primitives_to_svg_d(prims_r))
            for pr in prims_f:
                cmd_counter[pr[0]] += 1

    # 6. Assemble Region Paths (each region traverses exact shared chains -> 0 gaps, 0 overlap)
    _prog(0.94, "组装无重叠 SVG 矢量路径...")
    reg_areas = np.bincount(reg_2x.ravel(), minlength=graph.n_regions)
    reg_order = np.argsort(-reg_areas).tolist()

    defs_lines: list[str] = []
    region_paths: list[tuple[str, str]] = []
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
            s_pt = fitted_fwd_d[first_scid][0] if first_scid > 0 else fitted_rev_d[-first_scid][0]
            seg_strs = [f"M{_fmt(s_pt[0])} {_fmt(s_pt[1])}"]
            for scid in loop_cids:
                d_seg = fitted_fwd_d[scid][1] if scid > 0 else fitted_rev_d[-scid][1]
                if d_seg:
                    seg_strs.append(d_seg)
            seg_strs.append("Z")
            subpaths.append("".join(seg_strs))
        if subpaths:
            if fill_specs is not None:
                sp = fill_specs[rid]
                fill_attr = build_svg_defs_and_fill_attr(rid, sp, defs_lines)
                if sp.kind == "linear" and fill_attr.startswith("url("):
                    n_lin_g += 1
                    used_colors.add(sp.solid_hex.lower())
                elif sp.kind in ("radial", "radial_ellip") and fill_attr.startswith("url("):
                    n_rad_g += 1
                    used_colors.add(sp.solid_hex.lower())
                else:
                    used_colors.add(fill_attr.lower())
            else:
                fill_attr = pal_hexes[int(reg_pal[rid])]
                used_colors.add(fill_attr.lower())
            region_paths.append((fill_attr, " ".join(subpaths)))

    # 7. Serialize Clean SVG (optional underlay gap-filler eliminates WebView/Chromium AA hairline seams!)
    svg_lines = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">',
    ]
    if defs_lines:
        svg_lines.append("  <defs>")
        svg_lines.extend(defs_lines)
        svg_lines.append("  </defs>")

    gfw = max(0.0, float(gap_filler_width))
    if gfw > 0.0:
        sw_s = _fmt(gfw)
        svg_lines.append(
            f'  <g id="gap-filler" class="lumina-gap-filler" fill="none" stroke-width="{sw_s}" '
            f'stroke-linejoin="round" stroke-linecap="round">'
        )
        for fill_attr, d_str in region_paths:
            svg_lines.append(f'    <path stroke="{fill_attr}" d="{d_str}"/>')
        svg_lines.append("  </g>")

    svg_lines.append('  <g id="planar-fills" stroke="none">')
    for fill_attr, d_str in region_paths:
        svg_lines.append(f'    <path fill="{fill_attr}" fill-rule="evenodd" d="{d_str}"/>')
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
        has_transparency=bool(trans_rids),
    )

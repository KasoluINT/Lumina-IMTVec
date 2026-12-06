"""Spatially-varying background & lighting overlay unmixing + pure cheat-free SVG background export.

Supports all Milestone 1 & Milestone 2 ground regimes with zero `<image>` embeds:
  1. `uniform`: Pure black, pure white, or arbitrary solid colored background -> single `<rect fill="#..."/>`
  2. `linear_gradient` / `radial_gradient`: Smooth canvas gradients -> `<defs><linearGradient|radialGradient>`
  3. `partitioned`: Multi-color geometric color-block background -> crisp cubic Bézier `<path fill="#..."/>` blocks
  4. `lighting_overlay`: Hard-edge or soft-gradient shadow/highlight cast across BOTH ground and foreground shapes
     -> illumination-normalized `albedo_rgb` for fracture-free foreground tracing + `<g id="lighting-overlay">`!
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import xml.etree.ElementTree as ET

import cv2
import numpy as np
from scipy.ndimage import distance_transform_edt, label as nd_label
from shapely.geometry import Polygon
from skimage.measure import find_contours

from .bezier import detect_c0_corners, fit_piecewise_bezier, fmt_coord
from .boundary_net import DecodedBoundaryField
from .svg_io import NS, render_svg_rgb


def rgb_to_hex(rgb: np.ndarray | tuple[int, int, int]) -> str:
    return "#%02x%02x%02x" % (int(np.clip(rgb[0], 0, 255)), int(np.clip(rgb[1], 0, 255)), int(np.clip(rgb[2], 0, 255)))


@dataclass
class BackgroundAnalysis:
    mode: str                         # "uniform" | "linear_gradient" | "radial_gradient" | "partitioned"
    base_rgb: np.ndarray              # (3,) uint8 representative ground color
    bg_map: np.ndarray                # (H, W, 3) float32 reconstructed background under all shapes
    albedo_rgb: np.ndarray            # (H, W, 3) uint8 illumination-normalized image (== rgb when unshadowed)
    albedo_bg_map: np.ndarray         # (H, W, 3) float32 illumination-normalized background
    has_lighting_overlay: bool
    svg_defs: list[ET.Element]
    svg_bg_elements: list[ET.Element]
    svg_lighting_elements: list[ET.Element]


def _make_rect(w: int, h: int, fill: str, extra: dict | None = None) -> ET.Element:
    attrs = {"x": "0", "y": "0", "width": str(w), "height": str(h), "fill": fill}
    if extra:
        attrs.update(extra)
    return ET.Element(f"{{{NS}}}rect", attrs)


def _fit_linear_gradient(bg_map: np.ndarray) -> tuple[float, ET.Element, ET.Element] | None:
    h, w = bg_map.shape[:2]
    small = cv2.resize(bg_map, (96, 96), interpolation=cv2.INTER_AREA)
    gx = cv2.Sobel(small, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(small, cv2.CV_32F, 0, 1, ksize=3)
    # Dominant spatial gradient direction via SVD of `(gx, gy)` across RGB channels
    g_mat = np.column_stack([gx.reshape(-1), gy.reshape(-1)])
    if float(np.linalg.norm(g_mat)) < 1e-3:
        return None
    _, _, vt = np.linalg.svd(g_mat, full_matrices=False)
    ux, uy = float(vt[0, 0]), float(vt[0, 1])
    nrm = math.hypot(ux, uy)
    if nrm < 1e-6:
        return None
    ux, uy = ux / nrm, uy / nrm

    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    proj = xx * ux + yy * uy
    p_min, p_max = float(proj.min()), float(proj.max())
    if p_max - p_min < 4.0:
        return None
    t_norm = (proj - p_min) / (p_max - p_min)

    # Sample 9 quantile stops in [0, 1]
    stops_t = np.linspace(0.0, 1.0, 9)
    stop_cols = np.zeros((9, 3), dtype=np.float32)
    for idx, st in enumerate(stops_t):
        band = np.abs(t_norm - st) <= 0.08
        if np.any(band):
            stop_cols[idx] = np.median(bg_map[band], axis=0)
        else:
            stop_cols[idx] = np.median(bg_map.reshape(-1, 3), axis=0)

    recon = np.stack([np.interp(t_norm, stops_t, stop_cols[:, c]) for c in range(3)], axis=2)
    err_p95 = float(np.percentile(np.linalg.norm(bg_map - recon, axis=2), 95))

    # Endpoints (x1, y1) -> (x2, y2) satisfying x*ux + y*uy = p_min / p_max
    cx, cy = 0.5 * w, 0.5 * h
    c_proj = cx * ux + cy * uy
    x1, y1 = cx + (p_min - c_proj) * ux, cy + (p_min - c_proj) * uy
    x2, y2 = cx + (p_max - c_proj) * ux, cy + (p_max - c_proj) * uy
    grad_el = ET.Element(f"{{{NS}}}linearGradient", {
        "id": "bg-linear-grad",
        "gradientUnits": "userSpaceOnUse",
        "x1": fmt_coord(x1), "y1": fmt_coord(y1),
        "x2": fmt_coord(x2), "y2": fmt_coord(y2),
    })
    for st, col in zip(stops_t, stop_cols):
        ET.SubElement(grad_el, f"{{{NS}}}stop", {
            "offset": f"{round(float(st) * 100.0, 1)}%",
            "stop-color": rgb_to_hex(np.rint(col)),
        })
    return err_p95, grad_el, _make_rect(w, h, "url(#bg-linear-grad)")


def _fit_radial_gradient(bg_map: np.ndarray) -> tuple[float, ET.Element, ET.Element] | None:
    h, w = bg_map.shape[:2]
    small = cv2.resize(bg_map, (64, 64), interpolation=cv2.INTER_AREA)
    sy, sx = np.mgrid[0:64, 0:64].astype(np.float32)

    best_err = 1e9
    best_c = (0.5 * w, 0.5 * h)
    # Coarse 5x5 center search on 64x64 (~0.4 ms)
    for fy in np.linspace(0.2, 0.8, 5):
        for fx in np.linspace(0.2, 0.8, 5):
            rr = np.hypot(sx - fx * 64.0, sy - fy * 64.0)
            rmax = float(rr.max())
            rn = rr / max(rmax, 1.0)
            st_s = np.linspace(0.0, 1.0, 6)
            cols = np.array([
                np.median(small[np.abs(rn - s) <= 0.12], axis=0) if np.any(np.abs(rn - s) <= 0.12) else small.mean(axis=(0, 1))
                for s in st_s
            ])
            rec = np.stack([np.interp(rn, st_s, cols[:, c]) for c in range(3)], axis=2)
            e = float(np.percentile(np.linalg.norm(small - rec, axis=2), 95))
            if e < best_err:
                best_err = e
                best_c = (fx * w, fy * h)

    cx, cy = best_c
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    rad = np.hypot(xx - cx, yy - cy)
    r_max = float(rad.max())
    r_norm = rad / max(r_max, 1.0)
    stops_t = np.linspace(0.0, 1.0, 9)
    stop_cols = np.zeros((9, 3), dtype=np.float32)
    for idx, st in enumerate(stops_t):
        band = np.abs(r_norm - st) <= 0.08
        stop_cols[idx] = np.median(bg_map[band], axis=0) if np.any(band) else np.median(bg_map.reshape(-1, 3), axis=0)

    recon = np.stack([np.interp(r_norm, stops_t, stop_cols[:, c]) for c in range(3)], axis=2)
    err_p95 = float(np.percentile(np.linalg.norm(bg_map - recon, axis=2), 95))

    grad_el = ET.Element(f"{{{NS}}}radialGradient", {
        "id": "bg-radial-grad",
        "gradientUnits": "userSpaceOnUse",
        "cx": fmt_coord(cx), "cy": fmt_coord(cy), "r": fmt_coord(r_max),
    })
    for st, col in zip(stops_t, stop_cols):
        ET.SubElement(grad_el, f"{{{NS}}}stop", {
            "offset": f"{round(float(st) * 100.0, 1)}%",
            "stop-color": rgb_to_hex(np.rint(col)),
        })
    return err_p95, grad_el, _make_rect(w, h, "url(#bg-radial-grad)")


def _vectorize_partition_blocks(
    bg_map: np.ndarray,
    k_max: int = 4,
    occ: np.ndarray | None = None,
) -> tuple[np.ndarray, list[ET.Element]]:
    """Segment discrete flat color-block partitions in `bg_map` into compact cubic Bézier `<path>`s."""
    h, w = bg_map.shape[:2]
    # Edge-preserving bilateral filter keeps partition seams razor-sharp
    sm = cv2.bilateralFilter(bg_map.astype(np.float32), d=7, sigmaColor=24.0, sigmaSpace=7.0)
    flat = sm.reshape(-1, 3)

    # Greedy furthest-mode quantization (`delta = 22.0` RGB units)
    sub = flat[::16]
    centers = [np.median(sub, axis=0)]
    for _ in range(k_max - 1):
        dists = np.min([np.linalg.norm(sub - c[None, :], axis=1) for c in centers], axis=0)
        if float(np.percentile(dists, 96)) < 18.0:
            break
        far = sub[dists >= np.percentile(dists, 94)]
        centers.append(np.median(far, axis=0))

    c_arr = np.asarray(centers, dtype=np.float32)
    d_all = np.stack([np.linalg.norm(flat - c[None, :], axis=1) for c in c_arr], axis=1)
    assign = np.argmin(d_all, axis=1).reshape(h, w)

    # Refine cluster centers & build ordered SVG paths (largest ground rect first, then foreground blocks)
    counts = np.bincount(assign.ravel(), minlength=len(c_arr))
    base_idx = int(np.argmax(counts))
    for k in range(len(c_arr)):
        unocc_k = (assign == k) & (~occ) if occ is not None else (assign == k)
        if int(unocc_k.sum()) >= 16:
            c_arr[k] = np.median(bg_map[unocc_k], axis=0)
        elif counts[k] > 0:
            c_arr[k] = np.median(bg_map[assign == k], axis=0)

    dist_unocc = distance_transform_edt(~occ) if occ is not None else np.full((h, w), 99.0, dtype=float)
    u_mask = (~occ) if occ is not None else np.ones((h, w), dtype=bool)
    min_hp_area = max(256, int(0.04 * h * w))
    yy, xx = np.mgrid[0:h, 0:w].astype(float)

    els: list[ET.Element] = [_make_rect(w, h, rgb_to_hex(np.rint(c_arr[base_idx])))]
    for k in np.argsort(-counts):
        if int(k) == base_idx or counts[k] < 64:
            continue
        mask_k = (assign == k).astype(np.uint8)
        mask_k = cv2.morphologyEx(mask_k, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        lbl, n_c = nd_label(mask_k)
        for cid in range(1, n_c + 1):
            comp = lbl == cid
            comp_area = int(comp.sum())
            if comp_area < 64:
                continue
            padded = np.pad(comp.astype(float), 1, mode="constant", constant_values=0.0)
            contours = find_contours(padded, 0.5)

            # Check if unoccluded seam points form an exact straight half-plane partition!
            used_hp = False
            u_pts_list = []
            if comp_area >= min_hp_area:
                for cnt in contours:
                    pts_c = np.clip(cnt[:, ::-1] - 0.5, [0.0, 0.0], [float(w), float(h)])
                    ix = np.clip(np.rint(pts_c[:, 0]).astype(int), 0, w - 1)
                    iy = np.clip(np.rint(pts_c[:, 1]).astype(int), 0, h - 1)
                    keep_u = (
                        (dist_unocc[iy, ix] >= 2.5)
                        & (pts_c[:, 0] > 1.5) & (pts_c[:, 0] < w - 1.5)
                        & (pts_c[:, 1] > 1.5) & (pts_c[:, 1] < h - 1.5)
                    )
                    if np.any(keep_u):
                        u_pts_list.append(pts_c[keep_u])
            if u_pts_list:
                u_pts = np.vstack(u_pts_list)
                if len(u_pts) >= 16:
                    mu = np.mean(u_pts, axis=0)
                    _, _, vt_p = np.linalg.svd(u_pts - mu[None, :], full_matrices=False)
                    nx_p, ny_p = -float(vt_p[0, 1]), float(vt_p[0, 0])
                    c_p = -(nx_p * float(mu[0]) + ny_p * float(mu[1]))
                    if float(np.mean((xx[comp] + 0.5) * nx_p + (yy[comp] + 0.5) * ny_p + c_p)) < 0.0:
                        nx_p, ny_p, c_p = -nx_p, -ny_p, -c_p
                    if float(np.percentile(np.abs(u_pts[:, 0] * nx_p + u_pts[:, 1] * ny_p + c_p), 95)) <= 2.2:
                        hp_mask = ((xx + 0.5) * nx_p + (yy + 0.5) * ny_p + c_p) >= 0.0
                        inter_hp = int(np.count_nonzero(hp_mask & comp & u_mask))
                        union_hp = int(np.count_nonzero((hp_mask | comp) & u_mask))
                        if union_hp > 0 and (inter_hp / float(union_hp)) >= 0.75:
                            p0_l = np.array([-c_p * nx_p, -c_p * ny_p], dtype=float)
                            t_d = np.array([-ny_p, nx_p], dtype=float)
                            n_d = np.array([nx_p, ny_p], dtype=float)
                            big = float(max(w, h)) * 4.0
                            hp = Polygon([
                                p0_l - big * t_d, p0_l + big * t_d,
                                p0_l + big * t_d + big * n_d, p0_l - big * t_d + big * n_d,
                            ]).intersection(Polygon([(0.0, 0.0), (float(w), 0.0), (float(w), float(h)), (0.0, float(h))]))
                            if not hp.is_empty and hp.area >= 32.0:
                                cds = np.asarray(hp.exterior.coords[:-1], dtype=float)
                                d_hp = "M" + "L".join(f"{fmt_coord(px)},{fmt_coord(py)}" for px, py in cds) + "Z"
                                els.append(ET.Element(f"{{{NS}}}path", {"d": d_hp, "fill": rgb_to_hex(np.rint(c_arr[k]))}))
                                used_hp = True
            if used_hp:
                continue

            d_parts = []
            for cnt in contours:
                pts = cnt[:, ::-1] - 0.5
                pts[:, 0] = np.clip(pts[:, 0], 0.0, float(w))
                pts[:, 1] = np.clip(pts[:, 1], 0.0, float(h))
                if len(pts) < 4:
                    continue
                corners = detect_c0_corners(pts, closed=True, min_turn_deg=24.0, arm_px=5.0)
                bp = fit_piecewise_bezier(pts, closed=True, tol=0.45, corner_indices=corners)
                d_parts.append(bp.to_svg_d())
            if d_parts:
                attrs = {"d": "".join(d_parts), "fill": rgb_to_hex(np.rint(c_arr[k]))}
                if len(d_parts) > 1:
                    attrs["fill-rule"] = "evenodd"
                els.append(ET.Element(f"{{{NS}}}path", attrs))

    return np.rint(c_arr[base_idx]).astype(np.uint8), els


def analyze_background_and_lighting(rgb: np.ndarray, field: DecodedBoundaryField) -> BackgroundAnalysis:
    """Reconstruct spatially-varying ground `bg_map`, separate scene-wide shadow overlays if present,
    and build pure-SVG `<g id='background-layer'>` + optional `<g id='lighting-overlay'>`."""
    h, w = rgb.shape[:2]
    rgb_f = rgb.astype(np.float32)

    # Mask ONLY genuine foreground interiors (`fg_cov >= 0.22`), NEVER 1-sided background/shadow step edges (`fg_cov ~ 0`)!
    cnn_fg = field.fg_cov >= 0.22
    occ = cv2.dilate(cnn_fg.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))) > 0

    bg_pixels = rgb_f[~occ] if np.any(~occ) and int((~occ).sum()) >= 128 else np.concatenate(
        [rgb_f[0], rgb_f[-1], rgb_f[:, 0], rgb_f[:, -1]], axis=0
    )
    bg_med = np.median(bg_pixels, axis=0)

    # Fast check: is ground uniform across `~occ` AND image borders?
    border = np.concatenate([rgb_f[0], rgb_f[-1], rgb_f[:, 0], rgb_f[:, -1]], axis=0)
    border_occ = np.concatenate([occ[0], occ[-1], occ[:, 0], occ[:, -1]], axis=0)
    bg_err_p95 = float(np.percentile(np.linalg.norm(bg_pixels - bg_med[None, :], axis=1), 95))
    border_err_p95 = float(np.percentile(np.linalg.norm(border - bg_med[None, :], axis=1), 95))

    # Also detect uniform studio ground when small foreground tips touch the border (`e.g. 15.png` sun/moon horns)
    # and an enclosed solid interior (`fg_cov < 0.22` inside closed `boundary >= 0.28` frame) polluted `~occ`!
    is_sealed_uniform_studio = False
    b_unocc = border[~border_occ]
    if len(b_unocc) >= 0.65 * len(border):
        b_u_med = np.median(b_unocc, axis=0)
        if float(np.percentile(np.linalg.norm(b_unocc - b_u_med[None, :], axis=1), 95)) <= 4.2:
            bnd_wall = cv2.dilate((field.boundary >= 0.28).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
            lbl_bg, n_bg = nd_label((~occ) & (~bnd_wall))
            if n_bg > 0:
                b_ids = np.unique(np.concatenate([lbl_bg[0], lbl_bg[-1], lbl_bg[:, 0], lbl_bg[:, -1]]))
                b_ids = b_ids[b_ids > 0]
                if len(b_ids) > 0:
                    ext_bg = np.isin(lbl_bg, b_ids)
                    if int(ext_bg.sum()) >= 128:
                        ext_err = float(np.percentile(np.linalg.norm(rgb_f[ext_bg] - b_u_med[None, :], axis=1), 95))
                        if ext_err <= 4.2:
                            bg_med = b_u_med
                            is_sealed_uniform_studio = True

    if max(bg_err_p95, border_err_p95) <= 4.2 or is_sealed_uniform_studio:
        base_u8 = np.rint(bg_med).astype(np.uint8)
        bg_map = np.broadcast_to(bg_med.astype(np.float32)[None, None, :], (h, w, 3)).copy()
        return BackgroundAnalysis(
            mode="uniform",
            base_rgb=base_u8,
            bg_map=bg_map,
            albedo_rgb=rgb,
            albedo_bg_map=bg_map,
            has_lighting_overlay=False,
            svg_defs=[],
            svg_bg_elements=[_make_rect(w, h, rgb_to_hex(base_u8))],
            svg_lighting_elements=[],
        )

    # Full-resolution 1.0x Telea inpainting keeps sharp partition & hard-shadow seams 1-px crisp under strokes!
    occ_u8 = (occ.astype(np.uint8)) * 255
    inp_full = cv2.inpaint(rgb, occ_u8, inpaintRadius=6, flags=cv2.INPAINT_TELEA).astype(np.float32)
    bg_map = np.where(occ[:, :, None], inp_full, rgb_f).astype(np.float32)

    # If variation is mild (`4.2 < err <= 8.8`), check whether it is flat diffusion noise vs a genuine subtle gradient!
    if max(bg_err_p95, border_err_p95) <= 8.8:
        lin_subtle = _fit_linear_gradient(bg_map)
        rad_subtle = _fit_radial_gradient(bg_map)
        best_s_err = min(
            lin_subtle[0] if lin_subtle is not None else 999.0,
            rad_subtle[0] if rad_subtle is not None else 999.0,
        )
        if best_s_err > 0.58 * bg_err_p95:
            base_u8 = np.rint(bg_med).astype(np.uint8)
            uni_map = np.broadcast_to(bg_med.astype(np.float32)[None, None, :], (h, w, 3)).copy()
            return BackgroundAnalysis(
                mode="uniform",
                base_rgb=base_u8,
                bg_map=uni_map,
                albedo_rgb=rgb,
                albedo_bg_map=uni_map,
                has_lighting_overlay=False,
                svg_defs=[],
                svg_bg_elements=[_make_rect(w, h, rgb_to_hex(base_u8))],
                svg_lighting_elements=[],
            )

    # Check if scene has a multiplicative lighting/shadow mask cast OVER BOTH background AND foreground shapes!
    lum = 0.299 * bg_map[:, :, 0] + 0.587 * bg_map[:, :, 1] + 0.114 * bg_map[:, :, 2]
    lum_hi = float(np.percentile(lum, 92))
    lum_lo = float(np.percentile(lum, 8))
    norm_bg = bg_map / np.maximum(np.linalg.norm(bg_map, axis=2, keepdims=True), 12.0)
    med_chroma = np.median(norm_bg.reshape(-1, 3), axis=0)
    chroma_err = float(np.percentile(np.linalg.norm(norm_bg - med_chroma[None, None, :], axis=2), 92))

    fg_core = (field.fg_cov >= 0.78) & (field.boundary < 0.38)
    is_scene_lighting = False
    if lum_hi >= 45.0 and (lum_hi / max(lum_lo, 8.0)) >= 1.20 and chroma_err <= 0.045 and int(fg_core.sum()) >= 60:
        mid_lum = 0.5 * (lum_hi + lum_lo)
        span_lum = lum_hi - lum_lo
        in_lit = fg_core & (lum >= mid_lum + 0.12 * span_lum)
        in_shd = fg_core & (lum <= mid_lum - 0.12 * span_lum)
        if int(in_lit.sum()) >= 20 and int(in_shd.sum()) >= 20:
            c_lit = rgb_f[in_lit][:: max(1, int(in_lit.sum()) // 500)]
            c_shd = rgb_f[in_shd][:: max(1, int(in_shd.sum()) // 500)]
            l_shd_bg = lum[in_shd][:: max(1, int(in_shd.sum()) // 500)]
            n_lit = np.maximum(np.linalg.norm(c_lit, axis=1, keepdims=True), 12.0)
            n_shd = np.maximum(np.linalg.norm(c_shd, axis=1, keepdims=True), 12.0)
            u_lit = c_lit / n_lit
            u_shd = c_shd / n_shd
            ch_dist = np.linalg.norm(u_shd[:, None, :] - u_lit[None, :, :], axis=2)
            min_ch = np.min(ch_dist, axis=1)
            matched = min_ch <= 0.085
            if int(np.sum(matched)) >= 12:
                # Use 80th-percentile norm over all matching-chromaticity `in_lit` samples (immune to Telea seam leakage!)
                ref_lit_n = np.array([
                    float(np.percentile(n_lit[ch_dist[idx_m] <= 0.085, 0], 80))
                    for idx_m in np.flatnonzero(matched)
                ], dtype=np.float32)
                ratio_fg = n_shd[matched, 0] / np.maximum(ref_lit_n, 12.0)
                ratio_bg = l_shd_bg[matched] / max(lum_hi, 10.0)
                if float(np.median(np.abs(ratio_fg - ratio_bg))) <= 0.15 and float(np.median(ratio_fg)) <= 0.88:
                    is_scene_lighting = True

    if is_scene_lighting:
        lit_mask = (~occ) & (lum >= np.percentile(lum[~occ], 75))
        lit_bg_rgb = np.median(rgb_f[lit_mask] if np.any(lit_mask) else bg_pixels, axis=0)
        lit_lum = float(0.299 * lit_bg_rgb[0] + 0.587 * lit_bg_rgb[1] + 0.114 * lit_bg_rgb[2])
        k_field = np.clip(lum / max(lit_lum, 10.0), 0.20, 1.05)
        shadow_alpha = np.clip(1.0 - k_field, 0.0, 0.85)
        s_max = float(np.percentile(shadow_alpha[~occ] if np.any(~occ) else shadow_alpha, 97))
        light_defs: list[ET.Element] = []
        light_els: list[ET.Element] = []
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)

        if s_max >= 0.06:
            # Check if hard-edged bimodal shadow vs smooth shadow gradient on unoccluded ground `~occ`
            unocc_s = shadow_alpha[~occ] if np.any(~occ) else shadow_alpha.ravel()
            mid_band = (unocc_s > 0.20 * s_max) & (unocc_s < 0.80 * s_max)
            if float(mid_band.mean()) < 0.08:
                sh_bin = shadow_alpha >= 0.50 * s_max
                sh_unocc = sh_bin & (~occ)
                op = round(float(np.median(shadow_alpha[sh_unocc if np.any(sh_unocc) else sh_bin])), 3)
                dist_unocc = distance_transform_edt(~occ)
                padded = np.pad(sh_bin.astype(float), 1, mode="constant", constant_values=0.0)
                cnts = find_contours(padded, 0.5)

                # Collect unoccluded shadow boundary points (`>= 2.5 px` away from foreground strokes!)
                unocc_pts_list = []
                for c in cnts:
                    pts_c = np.clip(c[:, ::-1] - 0.5, [0.0, 0.0], [float(w), float(h)])
                    ix = np.clip(np.rint(pts_c[:, 0]).astype(int), 0, w - 1)
                    iy = np.clip(np.rint(pts_c[:, 1]).astype(int), 0, h - 1)
                    keep_u = (
                        (dist_unocc[iy, ix] >= 2.5)
                        & (pts_c[:, 0] > 1.5) & (pts_c[:, 0] < w - 1.5)
                        & (pts_c[:, 1] > 1.5) & (pts_c[:, 1] < h - 1.5)
                    )
                    if np.any(keep_u):
                        unocc_pts_list.append(pts_c[keep_u])

                used_exact_halfplane = False
                if unocc_pts_list:
                    u_pts = np.vstack(unocc_pts_list)
                    if len(u_pts) >= 12:
                        mu = np.mean(u_pts, axis=0)
                        _, _, vt_l = np.linalg.svd(u_pts - mu[None, :], full_matrices=False)
                        tx_l, ty_l = float(vt_l[0, 0]), float(vt_l[0, 1])
                        nx_l, ny_l = -ty_l, tx_l
                        c_l = -(nx_l * float(mu[0]) + ny_l * float(mu[1]))
                        sd_grid = (xx + 0.5) * nx_l + (yy + 0.5) * ny_l + c_l
                        if float(np.mean(sd_grid[sh_unocc if np.any(sh_unocc) else sh_bin])) < 0.0:
                            nx_l, ny_l, c_l = -nx_l, -ny_l, -c_l
                            sd_grid = -sd_grid
                        line_err = float(np.percentile(np.abs(u_pts[:, 0] * nx_l + u_pts[:, 1] * ny_l + c_l), 95))
                        if line_err <= 2.2:
                            # Sub-pixel intercept refinement on unoccluded anti-aliased shadow edge pixels
                            tr_m = (~occ) & (shadow_alpha > 0.10 * op) & (shadow_alpha < 0.90 * op)
                            if int(tr_m.sum()) >= 8:
                                c_l += float(np.median((shadow_alpha[tr_m] / max(op, 1e-4) - 0.5) - sd_grid[tr_m]))
                                sd_grid = (xx + 0.5) * nx_l + (yy + 0.5) * ny_l + c_l
                            shadow_alpha = (op * np.clip(0.5 + sd_grid, 0.0, 1.0)).astype(np.float32)
                            k_field = np.clip(1.0 - shadow_alpha, 0.20, 1.05)
                            # Exact analytical half-plane clipped to `[0, w] x [0, h]` (zero inpaint wiggle!)
                            p0_l = np.array([-c_l * nx_l, -c_l * ny_l], dtype=float)
                            t_dir = np.array([-ny_l, nx_l], dtype=float)
                            n_dir = np.array([nx_l, ny_l], dtype=float)
                            big = float(max(w, h)) * 4.0
                            hp_poly = Polygon([
                                p0_l - big * t_dir,
                                p0_l + big * t_dir,
                                p0_l + big * t_dir + big * n_dir,
                                p0_l - big * t_dir + big * n_dir,
                            ]).intersection(Polygon([(0.0, 0.0), (float(w), 0.0), (float(w), float(h)), (0.0, float(h))]))
                            if not hp_poly.is_empty and hp_poly.area >= 4.0:
                                coords_hp = np.asarray(hp_poly.exterior.coords[:-1], dtype=float)
                                d_hp = "M" + "L".join(f"{fmt_coord(px)},{fmt_coord(py)}" for px, py in coords_hp) + "Z"
                                light_els.append(ET.Element(f"{{{NS}}}path", {
                                    "d": d_hp,
                                    "fill": "#000000",
                                    "fill-opacity": fmt_coord(op),
                                }))
                                used_exact_halfplane = True

                if not used_exact_halfplane:
                    d_sh = []
                    for c in cnts:
                        pts = np.clip(c[:, ::-1] - 0.5, [0.0, 0.0], [float(w), float(h)])
                        if len(pts) >= 4:
                            crn = detect_c0_corners(pts, closed=True, min_turn_deg=24.0, arm_px=5.0)
                            d_sh.append(fit_piecewise_bezier(pts, closed=True, tol=0.45, corner_indices=crn).to_svg_d())
                    if d_sh:
                        light_els.append(ET.Element(f"{{{NS}}}path", {
                            "d": "".join(d_sh),
                            "fill": "#000000",
                            "fill-opacity": fmt_coord(op),
                        }))
            else:
                # Fit smooth linear shadow gradient strictly on unoccluded background `~occ`!
                gx = cv2.Sobel(shadow_alpha, cv2.CV_32F, 1, 0, ksize=3)
                gy = cv2.Sobel(shadow_alpha, cv2.CV_32F, 0, 1, ksize=3)
                uo = ~occ
                g_m = np.column_stack([gx[uo].ravel(), gy[uo].ravel()]) if int(uo.sum()) >= 64 else np.column_stack([gx.ravel(), gy.ravel()])
                _, _, vt = np.linalg.svd(g_m, full_matrices=False)
                ux, uy = float(vt[0, 0]), float(vt[0, 1])
                pr = xx * ux + yy * uy
                p0, p1 = float(pr.min()), float(pr.max())
                tn = (pr - p0) / max(p1 - p0, 1.0)
                if float(np.corrcoef(tn[uo].ravel(), shadow_alpha[uo].ravel())[0, 1]) < 0.0:
                    ux, uy = -ux, -uy
                    pr = xx * ux + yy * uy
                    p0, p1 = float(pr.min()), float(pr.max())
                    tn = (pr - p0) / max(p1 - p0, 1.0)
                st_s = np.linspace(0.0, 1.0, 7)
                stop_vals = []
                for st in st_s:
                    band = uo & (np.abs(tn - st) <= 0.09)
                    a_v = float(np.median(shadow_alpha[band])) if int(band.sum()) >= 12 else float(np.median(shadow_alpha[np.abs(tn - st) <= 0.10]))
                    stop_vals.append(max(0.0, a_v))
                # Reconstruct smooth occlusion-free `shadow_alpha` & `k_field` across strokes from fitted stops!
                shadow_alpha = np.interp(tn.ravel(), st_s, stop_vals).reshape(h, w).astype(np.float32)
                k_field = np.clip(1.0 - shadow_alpha, 0.20, 1.05)

                cx_m, cy_m = 0.5 * w, 0.5 * h
                cp = cx_m * ux + cy_m * uy
                lg = ET.Element(f"{{{NS}}}linearGradient", {
                    "id": "lighting-grad",
                    "gradientUnits": "userSpaceOnUse",
                    "x1": fmt_coord(cx_m + (p0 - cp) * ux), "y1": fmt_coord(cy_m + (p0 - cp) * uy),
                    "x2": fmt_coord(cx_m + (p1 - cp) * ux), "y2": fmt_coord(cy_m + (p1 - cp) * uy),
                })
                for st, a_v in zip(st_s, stop_vals):
                    ET.SubElement(lg, f"{{{NS}}}stop", {
                        "offset": f"{round(float(st) * 100.0, 1)}%",
                        "stop-color": "#000000",
                        "stop-opacity": fmt_coord(a_v),
                    })
                light_defs.append(lg)
                light_els.append(_make_rect(w, h, "url(#lighting-grad)"))

        # Recompute crisp illumination-normalized `albedo_u8` from exact occlusion-free `k_field`!
        albedo_f = np.clip(rgb_f / k_field[:, :, None], 0.0, 255.0)
        albedo_u8 = np.rint(albedo_f).astype(np.uint8)
        bg_map = np.clip(lit_bg_rgb[None, None, :] * k_field[:, :, None], 0.0, 255.0).astype(np.float32)

        # Heal any sub-pixel phase residual strictly inside stroke interiors across narrow shadow transitions
        kx = cv2.Sobel(k_field, cv2.CV_32F, 1, 0, ksize=3)
        ky = cv2.Sobel(k_field, cv2.CV_32F, 0, 1, ksize=3)
        seam_band = np.hypot(kx, ky) > 0.025
        if np.any(seam_band):
            seam_dil = cv2.dilate(seam_band.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
            stroke_int = (
                (np.linalg.norm(albedo_f - lit_bg_rgb[None, None, :], axis=2) >= 38.0)
                & (field.fg_cov >= 0.52)
                & (field.boundary < 0.44)
            )
            clean_int = stroke_int & (~seam_dil)
            heal_zone = stroke_int & seam_dil
            if np.any(clean_int) and np.any(heal_zone):
                _, (cy_i, cx_i) = distance_transform_edt(~clean_int, return_indices=True)
                hy, hx = np.nonzero(heal_zone)
                albedo_u8[hy, hx] = albedo_u8[cy_i[hy, hx], cx_i[hy, hx]]

        albedo_bg = np.broadcast_to(lit_bg_rgb.astype(np.float32)[None, None, :], (h, w, 3)).copy()
        base_u8 = np.rint(lit_bg_rgb).astype(np.uint8)

        return BackgroundAnalysis(
            mode="lighting_overlay",
            base_rgb=base_u8,
            bg_map=bg_map,
            albedo_rgb=albedo_u8,
            albedo_bg_map=albedo_bg,
            has_lighting_overlay=bool(light_els),
            svg_defs=light_defs,
            svg_bg_elements=[_make_rect(w, h, rgb_to_hex(base_u8))],
            svg_lighting_elements=light_els,
        )

    # Otherwise distinguish smooth canvas gradient (`linear` / `radial`) vs sharp `partitioned` color blocks!
    # Sharp partitioned color blocks have very few intermediate transition pixels (`grad_area_frac < 0.08`)
    g_mag = np.linalg.norm(np.stack([
        cv2.Sobel(bg_map, cv2.CV_32F, 1, 0, ksize=3),
        cv2.Sobel(bg_map, cv2.CV_32F, 0, 1, ksize=3),
    ], axis=0), axis=(0, 3))
    smooth_frac = float(((g_mag > 3.0) & (g_mag < 45.0)).mean())

    lin_fit = _fit_linear_gradient(bg_map)
    rad_fit = _fit_radial_gradient(bg_map)
    best_grad = None
    best_mode = ""
    if lin_fit is not None and (rad_fit is None or lin_fit[0] <= rad_fit[0] + 1.0):
        best_grad = lin_fit
        best_mode = "linear_gradient"
    elif rad_fit is not None:
        best_grad = rad_fit
        best_mode = "radial_gradient"

    if best_grad is not None and best_grad[0] <= 9.5 and smooth_frac >= 0.05:
        _, g_def, g_rect = best_grad
        return BackgroundAnalysis(
            mode=best_mode,
            base_rgb=np.rint(bg_med).astype(np.uint8),
            bg_map=bg_map,
            albedo_rgb=rgb,
            albedo_bg_map=bg_map,
            has_lighting_overlay=False,
            svg_defs=[g_def],
            svg_bg_elements=[g_rect],
            svg_lighting_elements=[],
        )

    p_base, p_els = _vectorize_partition_blocks(bg_map, occ=occ)
    # Guard: if `_vectorize_partition_blocks` shatters into >10 small blobs while a single paper tone
    # dominates unoccluded ground, keep `<g id="background-layer">` as clean uniform paper so Layer-1
    # vectorizes foreground watercolor washes/ripples cleanly with zero background quantization artifacts.
    if len(p_els) > 10 and int((~occ).sum()) >= 128:
        d_pbase = np.linalg.norm(rgb_f[~occ] - p_base.astype(np.float32)[None, :], axis=1)
        if float(np.mean(d_pbase <= 18.0)) >= 0.50:
            uni_map = np.broadcast_to(p_base.astype(np.float32)[None, None, :], (h, w, 3)).copy()
            return BackgroundAnalysis(
                mode="uniform",
                base_rgb=p_base,
                bg_map=uni_map,
                albedo_rgb=rgb,
                albedo_bg_map=uni_map,
                has_lighting_overlay=False,
                svg_defs=[],
                svg_bg_elements=[_make_rect(w, h, rgb_to_hex(p_base))],
                svg_lighting_elements=[],
            )
    # Re-render clean vectorized partition SVG to eliminate any 1.5-px Telea seam wiggle under strokes!
    p_root = ET.Element(f"{{{NS}}}svg", {"width": str(w), "height": str(h), "viewBox": f"0 0 {w} {h}"})
    for el in p_els:
        p_root.append(el)
    part_ren = render_svg_rgb(ET.tostring(p_root, encoding="unicode"), width=w, height=h).astype(np.float32)
    bg_clean = np.where(occ[:, :, None], part_ren, rgb_f).astype(np.float32)
    return BackgroundAnalysis(
        mode="partitioned",
        base_rgb=p_base,
        bg_map=bg_clean,
        albedo_rgb=rgb,
        albedo_bg_map=bg_clean,
        has_lighting_overlay=False,
        svg_defs=[],
        svg_bg_elements=p_els,
        svg_lighting_elements=[],
    )

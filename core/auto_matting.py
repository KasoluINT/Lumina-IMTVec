"""Zero-weight (0 MB) V5-boundary-guided automatic background removal, foreground edge despill,
planar-region silhouette snapping, and Lumina-native constant-distance colored outer border.

Supports:
  - Pure solid / near-solid / JPEG-cleaned backgrounds (white, black, colored) with V5 outline wall protection
    so same-color foreground garments (e.g. white dress on white background) never leak.
  - Smooth studio gradient backgrounds (local-step V5-blocked geodesic region growth from border seeds).
  - Baked-in 2-tone neutral "fake transparency" checkerboard screenshots (automatic periodic 2-cluster detection).
  - Optional enclosed interior background hole removal (gaps between arms, ribbons, hair loops, letters).
  - Exact Euclidean nearest-core foreground color extrapolation (`despill_foreground_2x`) to eliminate
    white/gray/checkerboard AA fringes along cutout silhouettes.
  - Exact Euclidean constant-distance colored outer border (`add_colored_outer_border_2x`) injected directly
    as a zero-overlap planar region in `reg_2x` (100% compatible with Lumina Layer Studio top-level flat paths).
"""
from __future__ import annotations

import re
import cv2
import numpy as np

_HEX_COLOR_RE = re.compile(r"^#?([0-9a-fA-F]{6})$")


def normalize_hex_color(raw: str | None, default: str = "#ffffff") -> str:
    m = _HEX_COLOR_RE.fullmatch(str(raw or "").strip())
    if not m:
        return default
    return "#" + m.group(1).lower()


def hex_to_rgb_u8(hx: str) -> tuple[int, int, int]:
    c = normalize_hex_color(hx)
    return (int(c[1:3], 16), int(c[3:5], 16), int(c[5:7], 16))


def detect_checkerboard_bg_colors(rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
    """Detect baked-in 2-tone neutral fake-transparency checkerboard from outer border strips (0 MB)."""
    h, w = rgb.shape[:2]
    if h < 24 or w < 24:
        return None
    m = max(8, min(28, min(h, w) // 20))
    border = np.concatenate(
        [
            rgb[:m, :, :].reshape(-1, 3),
            rgb[-m:, :, :].reshape(-1, 3),
            rgb[:, :m, :].reshape(-1, 3),
            rgb[:, -m:, :].reshape(-1, 3),
        ],
        axis=0,
    ).astype(np.float32)

    chroma = border.max(axis=1) - border.min(axis=1)
    neut = border[chroma <= 18.0]
    if len(neut) < 0.65 * len(border):
        return None

    luma = neut.mean(axis=1)
    lo, hi = float(np.percentile(luma, 10)), float(np.percentile(luma, 90))
    if hi - lo < 10.0 or hi - lo > 125.0:
        return None

    mid = 0.5 * (lo + hi)
    c1 = neut[luma <= mid].mean(axis=0)
    c2 = neut[luma > mid].mean(axis=0)
    for _ in range(5):
        d1 = np.linalg.norm(neut - c1, axis=1)
        d2 = np.linalg.norm(neut - c2, axis=1)
        m1 = d1 <= d2
        if not np.any(m1) or np.all(m1):
            return None
        c1 = neut[m1].mean(axis=0)
        c2 = neut[~m1].mean(axis=0)

    if float(np.linalg.norm(c1 - c2)) < 14.0:
        return None

    d1_all = np.linalg.norm(border - c1, axis=1)
    d2_all = np.linalg.norm(border - c2, axis=1)
    d_min = np.minimum(d1_all, d2_all)
    frac1 = float((d1_all <= 12.0).mean())
    frac2 = float((d2_all <= 12.0).mean())
    if frac1 < 0.20 or frac2 < 0.20 or float((d_min <= 14.0).mean()) < 0.72:
        return None

    # Verify repeated 2D alternating tile transitions: horizontal flips along top strip AND vertical flips along left strip
    top_f = rgb[:m, :, :].astype(np.float32)
    top_d1 = np.linalg.norm(top_f - c1[None, None, :], axis=2)
    top_d2 = np.linalg.norm(top_f - c2[None, None, :], axis=2)
    top_cls = (top_d2 < top_d1).astype(np.int8)
    valid_t = np.minimum(top_d1, top_d2) <= 14.0
    flips_h = int(((top_cls[:, 1:] != top_cls[:, :-1]) & valid_t[:, 1:] & valid_t[:, :-1]).sum())

    left_f = rgb[:, :m, :].astype(np.float32)
    left_d1 = np.linalg.norm(left_f - c1[None, None, :], axis=2)
    left_d2 = np.linalg.norm(left_f - c2[None, None, :], axis=2)
    left_cls = (left_d2 < left_d1).astype(np.int8)
    valid_l = np.minimum(left_d1, left_d2) <= 14.0
    flips_v = int(((left_cls[1:, :] != left_cls[:-1, :]) & valid_l[1:, :] & valid_l[:-1, :]).sum())

    if flips_h < max(6, m * 4) or flips_v < max(6, m * 4):
        return None

    return c1.astype(np.float32), c2.astype(np.float32)


def compute_zero_weight_bg_mask_1x(
    rgb_clean: np.ndarray,
    v5_bnd: np.ndarray,
    *,
    remove_holes: bool = True,
    tol_rgb: float = 24.0,
) -> tuple[np.ndarray, str]:
    """Compute a 1x boolean background mask (`True` = transparent background) using 0 MB extra weights.

    Automatically handles:
      1. Fake 2-tone periodic checkerboard backgrounds (`checkerboard`)
      2. Solid / near-solid / JPEG-restored backgrounds (`solid`)
      3. Smooth studio gradient backgrounds (`gradient`) when border color varies smoothly without hard edges
    """
    h, w = rgb_clean.shape[:2]
    f_rgb = rgb_clean.astype(np.float32)
    tol = float(np.clip(tol_rgb, 6.0, 64.0))

    # 1. Fake checkerboard screenshot detection & removal
    chk = detect_checkerboard_bg_colors(rgb_clean)
    if chk is not None:
        c1, c2 = chk
        d1 = np.linalg.norm(f_rgb - c1[None, None, :], axis=2)
        d2 = np.linalg.norm(f_rgb - c2[None, None, :], axis=2)
        v12 = c2 - c1
        v12_len2 = max(float(np.dot(v12, v12)), 1e-6)
        t_proj = np.clip(np.sum((f_rgb - c1[None, None, :]) * v12[None, None, :], axis=2) / v12_len2, 0.0, 1.0)
        proj = c1[None, None, :] + t_proj[:, :, None] * v12[None, None, :]
        d_seg = np.linalg.norm(f_rgb - proj, axis=2)

        is_chk_pix = (np.minimum(d1, d2) <= max(13.0, tol * 0.55)) | (d_seg <= max(8.5, tol * 0.36))
        n_cc, cc = cv2.connectedComponents(is_chk_pix.astype(np.uint8), connectivity=4)
        border_ids = set(np.unique(np.concatenate([cc[0, :], cc[-1, :], cc[:, 0], cc[:, -1]])).tolist()) - {0}
        bg = np.isin(cc, list(border_ids))

        if remove_holes:
            for cid in range(1, n_cc):
                if cid in border_ids:
                    continue
                mc = cc == cid
                if int(mc.sum()) < 48:
                    continue
                f1 = float((d1[mc] <= 12.0).mean())
                f2 = float((d2[mc] <= 12.0).mean())
                if f1 >= 0.18 and f2 >= 0.18 and float(d_seg[mc].mean()) <= 7.5:
                    bg |= mc

        # Absorb tiny isolated checkerboard grid-seam specks strictly inside exterior bg
        fg = ~bg
        n_f, cc_f = cv2.connectedComponents(fg.astype(np.uint8), connectivity=4)
        if n_f > 2:
            f_areas = np.bincount(cc_f.ravel())
            tiny_f = f_areas <= 8
            tiny_f[0] = False
            bg |= tiny_f[cc_f]
        return bg, f"checkerboard({c1.astype(int).tolist()}/{c2.astype(int).tolist()})"

    # 2. Sample 4px outer frame to determine solid vs smooth-gradient backdrop
    b_pix = np.concatenate(
        [
            f_rgb[:4, :, :].reshape(-1, 3),
            f_rgb[-4:, :, :].reshape(-1, 3),
            f_rgb[:, :4, :].reshape(-1, 3),
            f_rgb[:, -4:, :].reshape(-1, 3),
        ],
        axis=0,
    )
    bg_med = np.median(b_pix, axis=0)
    b_dist = np.linalg.norm(b_pix - bg_med[None, :], axis=1)
    border_match_frac = float((b_dist <= tol).mean())

    # Check if border forms a smooth low-gradient backdrop (e.g., studio vertical/radial gradient)
    # where >55% of border pixels have very low V5 boundary energy and small local step
    b_bnd = np.concatenate([v5_bnd[:3, :].ravel(), v5_bnd[-3:, :].ravel(), v5_bnd[:, :3].ravel(), v5_bnd[:, -3:].ravel()])
    is_smooth_grad = (border_match_frac < 0.72) and (float((b_bnd < 0.18).mean()) >= 0.55)

    dist = np.linalg.norm(f_rgb - bg_med[None, None, :], axis=2)

    if is_smooth_grad:
        # Smooth-gradient geodesic flood-fill: allow smooth pixel-to-pixel drift blocked strictly by V5 walls & local steps
        gx = np.linalg.norm(f_rgb[:, 1:, :] - f_rgb[:, :-1, :], axis=2)
        gy = np.linalg.norm(f_rgb[1:, :, :] - f_rgb[:-1, :], axis=2)
        step_map = np.zeros((h, w), dtype=np.float32)
        step_map[:, 1:] = np.maximum(step_map[:, 1:], gx)
        step_map[:, :-1] = np.maximum(step_map[:, :-1], gx)
        step_map[1:, :] = np.maximum(step_map[1:, :], gy)
        step_map[:-1, :] = np.maximum(step_map[:-1, :], gy)

        # Smooth-interior passable mask: strictly stopped by V5 outline walls and crisp color jumps
        passable = (v5_bnd < 0.22) & (step_map <= max(8.0, tol * 0.40)) & (dist <= max(95.0, tol * 3.5))
        # Seed ONLY from smooth border pixels (never from foreground limbs touching the bottom edge!)
        n_cc, cc = cv2.connectedComponents(passable.astype(np.uint8), connectivity=4)
        border_ring = np.zeros((h, w), dtype=bool)
        border_ring[0, :] = True
        border_ring[-1, :] = True
        border_ring[:, 0] = True
        border_ring[:, -1] = True
        smooth_seeds = border_ring & passable & (v5_bnd < 0.15)
        seed_ids = set(np.unique(cc[smooth_seeds]).tolist()) - {0}
        # Only keep large background components connected to border (>= 2% of image area or largest border component)
        if seed_ids:
            cc_areas = np.bincount(cc.ravel())
            max_seed_area = max(int(cc_areas[s]) for s in seed_ids)
            keep_ids = [s for s in seed_ids if int(cc_areas[s]) >= max(200, int(0.15 * max_seed_area))]
            bg = np.isin(cc, keep_ids)
        else:
            bg = np.zeros((h, w), dtype=bool)
        mode_desc = f"gradient({bg_med.astype(int).tolist()})"
    else:
        # Solid / near-solid background blocked strictly by V5 outline walls
        cand_bg = (dist <= tol) & (v5_bnd < 0.28)
        n_cc, cc = cv2.connectedComponents(cand_bg.astype(np.uint8), connectivity=4)
        border_ids = set(np.unique(np.concatenate([cc[0, :], cc[-1, :], cc[:, 0], cc[:, -1]])).tolist()) - {0}
        bg = np.isin(cc, list(border_ids))
        mode_desc = f"solid({bg_med.astype(int).tolist()}, border={border_match_frac * 100:.0f}%)"

    # Safety: never erase > 96% of image (prevents accidental blank output on empty/mismatched images)
    if float(bg.mean()) > 0.96:
        return np.zeros((h, w), dtype=bool), "skipped(too_large)"

    # Clean tiny JPEG/ringing dust specks completely inside exterior bg (never drop high-contrast stars/dots!)
    fg_tmp = ~bg
    n_f, cc_f = cv2.connectedComponents(fg_tmp.astype(np.uint8), connectivity=4)
    if n_f > 2:
        f_areas = np.bincount(cc_f.ravel())
        for fid in range(1, n_f):
            a = int(f_areas[fid])
            if a <= 32:
                mf = cc_f == fid
                if float(dist[mf].mean()) <= max(tol * 1.4, 34.0):
                    bg |= mf

    # Optional enclosed interior background holes (between arms, ribbons, dragon tail, letters)
    if remove_holes and not is_smooth_grad:
        hole_cand = (dist <= min(tol * 0.65, 16.0)) & (v5_bnd < 0.24) & (~bg)
        n_h, cc_h = cv2.connectedComponents(hole_cand.astype(np.uint8), connectivity=4)
        k3 = np.ones((3, 3), dtype=np.uint8)
        for hid in range(1, n_h):
            mh = cc_h == hid
            if int(mh.sum()) < 36:
                continue
            if float(dist[mh].mean()) <= 10.0 and float(dist[mh].max()) <= 18.0:
                dil = cv2.dilate(mh.astype(np.uint8), k3) > 0
                rim = dil & (~mh)
                if float(v5_bnd[rim].mean()) >= 0.36:
                    bg |= mh

    # Absorb 1px outer AA transition pixels touching bg ONLY when clearly background-colored & off-edge
    # (strict v5_bnd < 0.35 prevents uneven 1x nibbling into slanted foreground AA silhouettes)
    dil_bg = cv2.dilate(bg.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    bg |= dil_bg & (~bg) & (dist <= tol * 0.90) & (v5_bnd < 0.35)

    return bg, mode_desc


def despill_foreground_2x(sr_2x: np.ndarray, trans_2x: np.ndarray, *, max_dist_2x: float = 5.0) -> np.ndarray:
    """Replace 1–2 subpx outer foreground transition collar touching `trans_2x` with nearest pure interior
    foreground color -> eliminates white/gray/checkerboard AA fringes on cutout & RGBA silhouettes."""
    if not np.any(trans_2x) or np.all(trans_2x):
        return sr_2x
    fg = ~trans_2x
    k5 = np.ones((5, 5), dtype=np.uint8)
    core = cv2.erode(fg.astype(np.uint8), k5) > 0
    if not np.any(core):
        return sr_2x

    dist, labels = cv2.distanceTransformWithLabels(
        (~core).astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL
    )
    ys_c, xs_c = np.nonzero(core)
    clabs = labels[ys_c, xs_c]
    lut = np.zeros((int(clabs.max()) + 1, 3), dtype=np.uint8)
    lut[clabs] = sr_2x[ys_c, xs_c]
    nearest_rgb = lut[labels]

    # Outer 1-2 subpx collar strictly touching transparent background
    outer1 = fg & (cv2.dilate(trans_2x.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0) & (dist <= max_dist_2x)
    out = sr_2x.copy()
    out_f = sr_2x.astype(np.float32) * 0.22 + nearest_rgb.astype(np.float32) * 0.78
    out[outer1] = np.clip(np.rint(out_f[outer1]), 0, 255).astype(np.uint8)
    return out


def snap_bg_mask_to_planar_regions_2x(
    reg_2x: np.ndarray,
    bg_mask_1x: np.ndarray,
    *,
    small_area_2x: int = 1600,
) -> np.ndarray:
    """Snap 1x background mask cleanly to 2x planar regions `reg_2x`.

    - Small/medium regions (`area <= small_area_2x`, e.g. thin outlines & hair) snap wholesale -> zero nibbling!
    - Giant regions spanning BOTH exterior background and internal dark panel borders (`0.08 < mean_bg < 0.88`,
      like black-framed comic posters) cut cleanly along the exact 2x background contour instead of absorbing
      either side wholesale!
    """
    h2, w2 = reg_2x.shape
    bg_prob_2x = cv2.resize(bg_mask_1x.astype(np.float32), (w2, h2), interpolation=cv2.INTER_LINEAR)
    n_reg = int(reg_2x.max()) + 1
    flat_r = reg_2x.ravel()
    cnt_r = np.maximum(np.bincount(flat_r, minlength=n_reg).astype(np.float64), 1.0)
    mean_bg = np.bincount(flat_r, weights=bg_prob_2x.ravel(), minlength=n_reg) / cnt_r

    is_small = cnt_r <= float(small_area_2x)
    reg_drop = (mean_bg >= 0.88) | (is_small & (mean_bg >= 0.52))
    reg_keep = (mean_bg <= 0.08) | (is_small & (mean_bg < 0.52))
    # Smooth fallback cut so any rare giant mixed region never falls back to a raw 1x staircase
    bg_fallback_2x = cv2.GaussianBlur(bg_prob_2x, (5, 5), 1.0) >= 0.50
    return np.where(reg_drop[reg_2x], True, np.where(reg_keep[reg_2x], False, bg_fallback_2x))


def add_colored_outer_border_2x(
    reg_2x: np.ndarray,
    reg_pal: np.ndarray,
    pal_hexes: list[str],
    trans_2x: np.ndarray,
    sr_2x: np.ndarray,
    v5_bnd_1x: np.ndarray,
    *,
    border_width_px: float,
    border_color: str = "#ffffff",
) -> tuple[np.ndarray, np.ndarray, list[str], np.ndarray, np.ndarray, np.ndarray]:
    """Expand a smooth, constant-Euclidean-distance colored die-cut border into `trans_2x` around the
    outermost foreground silhouette as a first-class zero-overlap planar region in `reg_2x`.

    Also paints clean anti-aliased synthetic edge guidance onto `sr_2x` strictly inside the original
    transparent exterior so `extract_subpixel_planar_graph` (both C++17 & pure Python) produces silky
    G1 circular-arc / Bézier outer contours with zero background noise interference.
    """
    bw = float(max(0.0, min(60.0, border_width_px)))
    if bw <= 0.0 or not np.any(trans_2x) or np.all(trans_2x):
        return reg_2x, reg_pal, pal_hexes, trans_2x, sr_2x, v5_bnd_1x

    h2, w2 = reg_2x.shape
    fg_2x = ~trans_2x
    radius_2x = bw * 2.0

    # Exact Euclidean distance from every transparent subpixel to the nearest foreground subpixel
    dist_2x = cv2.distanceTransform((~fg_2x).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    # Gentle smoothing on distance field eliminates micro-notches in sharp concave valleys while preserving exact radius
    sig_sm = max(0.6, min(2.0, radius_2x * 0.08))
    dist_sm = cv2.GaussianBlur(dist_2x, (0, 0), sig_sm)
    # Re-anchor distance strictly inside fg_2x so foreground never shrinks
    dist_eff = np.where(fg_2x, 0.0, np.minimum(dist_2x, dist_sm + 0.35))

    border_mask_2x = trans_2x & (dist_eff <= radius_2x)
    if not np.any(border_mask_2x):
        return reg_2x, reg_pal, pal_hexes, trans_2x, sr_2x, v5_bnd_1x

    new_trans_2x = trans_2x & (~border_mask_2x)

    # Inject the colored outer border as a clean planar region with the exact user hex color
    hx = normalize_hex_color(border_color, default="#ffffff")
    br, bg_c, bb = hex_to_rgb_u8(hx)
    border_pal_idx = len(pal_hexes)
    new_pal_hexes = list(pal_hexes) + [hx]
    border_rid = int(reg_2x.max()) + 1
    new_reg_2x = np.where(border_mask_2x, border_rid, reg_2x).astype(np.int32)
    new_reg_pal = np.append(reg_pal, np.int32(border_pal_idx)).astype(np.int32)

    # Paint synthetic anti-aliased edge on `sr_2x` ONLY near the OUTER contour of the colored border
    # (`dist_eff >= inner_keep`), leaving the INNER foreground-to-border AA transition 100% untouched
    # so planar graph subpixel iso-contour pull reconstructs silky-smooth curves on BOTH inner & outer seams!
    luma_b = 0.299 * br + 0.587 * bg_c + 0.114 * bb
    outer_bg_val = 28.0 if luma_b >= 128.0 else 228.0
    aa_cov = np.clip(0.5 + (radius_2x - dist_eff) * 0.75, 0.0, 1.0)
    b_col = np.array([float(br), float(bg_c), float(bb)], dtype=np.float32)
    out_col = np.array([outer_bg_val, outer_bg_val, outer_bg_val], dtype=np.float32)
    synth_rgb = np.clip(
        np.rint(aa_cov[:, :, None] * b_col[None, None, :] + (1.0 - aa_cov[:, :, None]) * out_col[None, None, :]),
        0,
        255,
    ).astype(np.uint8)
    inner_keep = max(0.5, min(radius_2x - 4.0, radius_2x * 0.50)) if radius_2x >= 5.0 else (radius_2x * 0.45)
    ramp_w = max(0.6, min(2.0, radius_2x - inner_keep - 1.0))
    outer_w = np.where(trans_2x, np.clip((dist_eff - inner_keep) / ramp_w, 0.0, 1.0), 0.0).astype(np.float32)
    new_sr_2x = np.clip(
        np.rint(
            sr_2x.astype(np.float32) * (1.0 - outer_w[:, :, None])
            + synth_rgb.astype(np.float32) * outer_w[:, :, None]
        ),
        0,
        255,
    ).astype(np.uint8)

    # Mark crisp silhouette boundary at the outer edge of the colored border in 1x v5 boundary field
    h1, w1 = v5_bnd_1x.shape
    new_trans_1x = cv2.resize(new_trans_2x.astype(np.uint8), (w1, h1), interpolation=cv2.INTER_AREA) > 0
    k3 = np.ones((3, 3), dtype=np.uint8)
    outer_rim_1x = (cv2.dilate(new_trans_1x.astype(np.uint8), k3) != cv2.erode(new_trans_1x.astype(np.uint8), k3)).astype(
        np.float32
    )
    new_v5_bnd_1x = np.maximum(v5_bnd_1x, outer_rim_1x * 0.96)

    return new_reg_2x, new_reg_pal, new_pal_hexes, new_trans_2x, new_sr_2x, new_v5_bnd_1x

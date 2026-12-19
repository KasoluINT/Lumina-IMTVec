"""Stage 3 unified single-layer planar segmentation orchestrator (100% readable Python).

Pipeline at 2x resolution (V5 7+2ch CNN Skeleton First-Class Citizens + Plan A Bayesian S-CIELAB):
  1. Two-scale pyramid V5-blocked anisotropic diffusion inside smooth interiors (`sr_base`)
  2. CNN Topological Line Skeleton Extraction (`core/line_skeleton.py`): elevates lines, hairlines
     & outlines to First-Class Citizens (`skel_2x` & `stroke_body_2x`)
  3. Plateau-guarded bilinear AA unmixing along V5 normal (100% protects `skel_2x`)
  4. Phase F1 (`core/atomic_faces.py`): V5-wall-blocked atomic faces with First-Class stroke isolation
  5. Plan A (`core/perceptual_merge.py`): First-Class Line + Bayesian S-CIELAB Mumford-Shah merge
     + optical colinear AA-sliver split + Pass-2 convergence
  6. Pure Color & Palette (`core/inverse_color.py`): matrix-free inverse-PSF color reconstruction
     + O(P) Mesopic CIEDE2000 perceptual palette consolidation
  7. Per-gradient-domain step cap / Ultra PCA sub-stratification (`低3 / 中5 / 高8 / 极致14`)
"""
from __future__ import annotations

import heapq
import cv2
import numpy as np
from scipy import ndimage as ndi
from skimage.measure import label as sk_label

from .atomic_faces import grow_atomic_faces_2x
from .cavity_color import srgb_to_toe_oklab
from .inverse_color import (
    calibrate_soft_gradient_domes_2x,
    consolidate_palette_jnd,
    solve_inverse_psf_colors_2x,
)
from .jnd_color import ciede2000_scalar
from .line_skeleton import extract_cnn_line_skeleton_2x
from .perceptual_merge import (
    _extract_rag_and_perim,
    absorb_dark_glow_clouds_2x,
    absorb_same_hue_shadow_terminator_rims_2x,
    clean_micro_islands_and_specks_2x,
    complete_stroke_and_rim_paths_2x,
    flatten_low_span_soft_compartments_2x,
    flatten_soft_inner_glow_bands_2x,
    merge_parallel_optical_split_bands_2x,
    mumford_shah_scielab_merge_2x,
    prune_cnn_boundary_slivers_2x,
    refine_rim_contacts_2x,
    regularize_rim_bands_2x,
    smooth_label_boundaries_2x,
    stabilize_rim_chains_2x,
    split_aa_slivers_energy_2x,
    unify_same_stroke_colors_2x,
)
from .scielab import rgb_to_mesopic_cielab
from .stroke_integrity import (
    clean_stroke_crosstalk_smudges_2x,
    enforce_min_stroke_width_2x,
    merge_non_stroke_fills_2x,
    unify_bleached_bead_chains_2x,
    unify_colinear_stroke_segments_2x,
)


def _diffuse_level(
    img: np.ndarray,
    bnd: np.ndarray,
    *,
    n_iters: int,
    sigma_b: float,
    sigma_c: float,
) -> np.ndarray:
    """Conductance-weighted anisotropic diffusion strictly blocked by Stage 1 V4 boundary walls."""
    from .subpixel_accel_cpp import diffuse_level_cpp

    res_cpp = diffuse_level_cpp(img, bnd, n_iters=n_iters, sigma_b=sigma_b, sigma_c=sigma_c)
    if res_cpp is not None:
        return res_cpp

    inv_sb2 = 1.0 / (float(sigma_b) ** 2)
    inv_2sc2 = 1.0 / (2.0 * float(sigma_c) ** 2)
    bh = np.maximum(bnd[:-1, :], bnd[1:, :])
    bv = np.maximum(bnd[:, :-1], bnd[:, 1:])
    gb_h = np.exp(-(bh * bh) * inv_sb2).astype(np.float32)
    gb_v = np.exp(-(bv * bv) * inv_sb2).astype(np.float32)

    cur = img.copy()
    dt = 0.22
    for _ in range(n_iters):
        dh = cur[1:, :, :] - cur[:-1, :, :]
        dv = cur[:, 1:, :] - cur[:, :-1, :]
        d2_h = np.sum(dh * dh, axis=2)
        d2_v = np.sum(dv * dv, axis=2)
        gh = (gb_h * np.exp(-d2_h * inv_2sc2))[:, :, None]
        gv = (gb_v * np.exp(-d2_v * inv_2sc2))[:, :, None]
        fh = gh * dh
        fv = gv * dv
        cur[:-1, :, :] += dt * fh
        cur[1:, :, :] -= dt * fh
        cur[:, :-1, :] += dt * fv
        cur[:, 1:, :] -= dt * fv
    return cur


def _diffuse_gradient_interiors_2x(
    sr_2x: np.ndarray,
    bnd_2x: np.ndarray,
    *,
    n_iters_half: int = 18,
    n_iters_1x: int = 10,
    sigma_b: float = 0.14,
    sigma_c: float = 0.085,
) -> np.ndarray:
    """Two-scale pyramid boundary-blocked anisotropic gradient diffusion strictly inside V4 interiors."""
    h2, w2 = sr_2x.shape[:2]
    h1, w1 = max(4, h2 // 2), max(4, w2 // 2)
    img1 = cv2.resize(sr_2x, (w1, h1), interpolation=cv2.INTER_AREA).astype(np.float32) * (1.0 / 255.0)

    # Max-dilate V4 walls before downsampling so thin 1-px lines never leak at 0.5x
    k3 = np.ones((3, 3), dtype=np.uint8)
    bnd1 = cv2.resize(bnd_2x, (w1, h1), interpolation=cv2.INTER_AREA).astype(np.float32)
    bnd1_max = cv2.dilate(bnd1, k3)

    hh, wh = max(4, h1 // 2), max(4, w1 // 2)
    img_h = cv2.resize(img1, (wh, hh), interpolation=cv2.INTER_AREA)
    bnd_h = cv2.dilate(cv2.resize(bnd1_max, (wh, hh), interpolation=cv2.INTER_AREA), k3)

    diff_h = _diffuse_level(img_h, bnd_h, n_iters=n_iters_half, sigma_b=sigma_b, sigma_c=sigma_c)
    up_h = cv2.resize(diff_h, (w1, h1), interpolation=cv2.INTER_CUBIC)
    w_deep = np.clip((0.15 - bnd1_max) / 0.10, 0.0, 1.0)[:, :, None]
    img1_seeded = w_deep * up_h + (1.0 - w_deep) * img1

    diff_1x = _diffuse_level(img1_seeded, bnd1, n_iters=n_iters_1x, sigma_b=sigma_b, sigma_c=sigma_c)
    diff_2x = cv2.resize(diff_1x, (w2, h2), interpolation=cv2.INTER_CUBIC)
    diff_u8 = np.clip(np.rint(diff_2x * 255.0), 0, 255).astype(np.uint8)

    w_smooth = np.clip((0.22 - bnd_2x) / 0.12, 0.0, 1.0)[:, :, None]
    out = w_smooth * diff_u8.astype(np.float32) + (1.0 - w_smooth) * sr_2x.astype(np.float32)
    return np.clip(np.rint(out), 0, 255).astype(np.uint8)


def _smooth_edge_normal_2x(
    img_f: np.ndarray,
    tx_2x: np.ndarray,
    ty_2x: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute a 180-degree-invariant smoothed unit edge normal `(nx, ny)` and luminance gradient."""
    tlen = np.hypot(tx_2x, ty_2x)
    vt = tlen > 1e-4
    ux = np.where(vt, tx_2x / np.maximum(tlen, 1e-6), 0.0).astype(np.float32)
    uy = np.where(vt, ty_2x / np.maximum(tlen, 1e-6), 0.0).astype(np.float32)
    # Double-angle tensor smoothing prevents 180-deg tangent flip cancellation and removes normal jitter
    c2 = cv2.GaussianBlur((ux * ux - uy * uy) * tlen, (0, 0), 1.4)
    s2 = cv2.GaussianBlur((2.0 * ux * uy) * tlen, (0, 0), 1.4)
    ang = 0.5 * np.arctan2(s2, c2)
    has_t = np.hypot(c2, s2) > 1e-3
    nx = np.where(has_t, -np.sin(ang), 0.0).astype(np.float32)
    ny = np.where(has_t, np.cos(ang), 0.0).astype(np.float32)

    gray = 0.2126 * img_f[:, :, 0] + 0.7152 * img_f[:, :, 1] + 0.0722 * img_f[:, :, 2]
    gray_s = cv2.GaussianBlur(gray, (0, 0), 0.8)
    gx = cv2.Sobel(gray_s, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray_s, cv2.CV_32F, 0, 1, ksize=3)
    glen = np.hypot(gx, gy)
    use_g = (~has_t) & (glen > 1e-4)
    nx = np.where(use_g, gx / np.maximum(glen, 1e-6), nx)
    ny = np.where(use_g, gy / np.maximum(glen, 1e-6), ny)
    return nx, ny, glen


def _remap_bilinear(img: np.ndarray, map_x: np.ndarray, map_y: np.ndarray) -> np.ndarray:
    return cv2.remap(img, map_x, map_y, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def unmix_aa_edges_2x(
    sr_2x: np.ndarray,
    bnd_2x: np.ndarray,
    tx_2x: np.ndarray,
    ty_2x: np.ndarray,
    *,
    ink_center_2x: np.ndarray | None = None,
    skel_2x: np.ndarray | None = None,
    iters: int = 2,
    plateau_ratio: float = 0.06,
) -> np.ndarray:
    """Plateau-guarded tangential-smoothed bilinear AA unmixer along Stage 1 V4 normal.

    1. Applies 1 gentle pass of color-gated 1D bilateral smoothing strictly ALONG the smooth V4 edge
       tangent (`±1.0 px @ 2x = ±0.5 px @ 1x`, `sigma_c = 0.06`) to quiet along-contour JPEG wiggle
       without softening across edges or tight corners.
    2. Checks whether both outer endpoints (`±1.5` vs `±3.0`) lie on genuine flat color plateaus
       (`||c(±3.0) - c(±1.5)||^2 <= plateau_ratio * ||c(+1.5) - c(-1.5)||^2`).
       - True crisp 1-px AA edges pass -> cleanly unmixed via continuous bilinear sampling (`cv2.remap`).
       - Soft multi-pixel Gaussian glows (e.g. neon star rims) and thin chromatic rims fail the
         plateau check -> NEVER bitten/scalloped by hard 0/1 snapping and trace as silky smooth curves!
    """
    h2, w2 = sr_2x.shape[:2]
    src_raw = sr_2x.astype(np.float32) * (1.0 / 255.0)
    nx, ny, glen = _smooth_edge_normal_2x(src_raw, tx_2x, ty_2x)

    from .subpixel_accel_cpp import unmix_aa_edges_cpp

    res_cpp = unmix_aa_edges_cpp(
        sr_2x,
        bnd_2x,
        nx,
        ny,
        glen,
        ink_center_2x=ink_center_2x,
        skel_2x=skel_2x,
        iters=iters,
        plateau_ratio=plateau_ratio,
    )
    if res_cpp is not None:
        return res_cpp

    yy, xx = np.mgrid[0:h2, 0:w2].astype(np.float32)

    # 1. Gentle 1-pass color-gated tangential smoothing along V4 contour (`±0.5 px @ 1x`)
    tx_u, ty_u = ny, -nx
    t_zone = (bnd_2x >= 0.16) | (glen >= 0.04)
    inv_2sc2 = 1.0 / (2.0 * (0.06 ** 2))
    acc = src_raw.copy()
    wsum = np.ones((h2, w2), dtype=np.float32)
    for s_t in (-1.0, 1.0):
        nb = _remap_bilinear(src_raw, xx + s_t * tx_u, yy + s_t * ty_u)
        w_eff = 0.70 * np.exp(-np.sum((nb - src_raw) ** 2, axis=2) * inv_2sc2)
        acc += nb * w_eff[:, :, None]
        wsum += w_eff
    src_f = np.where(t_zone[:, :, None], acc / wsum[:, :, None], src_raw)

    img = src_f.copy()
    gray = 0.2126 * src_f[:, :, 0] + 0.7152 * src_f[:, :, 1] + 0.0722 * src_f[:, :, 2]
    edge_zone = (bnd_2x >= 0.18) | (glen >= 0.05)

    # 2. Compute outer plateau mask ONCE on `src_f` so iterative snapping cannot fabricate false plateaus
    xp, yp = xx + 1.5 * nx, yy + 1.5 * ny
    xn, yn = xx - 1.5 * nx, yy - 1.5 * ny
    xp2, yp2 = xx + 3.0 * nx, yy + 3.0 * ny
    xn2, yn2 = xx - 3.0 * nx, yy - 3.0 * ny

    sp_0, sn_0 = _remap_bilinear(src_f, xp, yp), _remap_bilinear(src_f, xn, yn)
    sp2_0, sn2_0 = _remap_bilinear(src_f, xp2, yp2), _remap_bilinear(src_f, xn2, yn2)
    v0 = sp_0 - sn_0
    v2_0 = np.sum(v0 * v0, axis=2)
    plat_p = np.sum((sp2_0 - sp_0) ** 2, axis=2) <= float(plateau_ratio) * v2_0
    plat_n = np.sum((sn2_0 - sn_0) ** 2, axis=2) <= float(plateau_ratio) * v2_0
    is_crisp_aa_zone = edge_zone & (v2_0 >= 0.005) & plat_p & plat_n

    # 3. Continuous bilinear 1-px AA unmixing strictly on verified flat-plateau edges
    for _ in range(max(1, int(iters))):
        c_p, c_n = _remap_bilinear(img, xp, yp), _remap_bilinear(img, xn, yn)
        v = c_p - c_n
        v2 = np.sum(v * v, axis=2)
        has_span = is_crisp_aa_zone & (v2 >= 0.005)
        if not np.any(has_span):
            break
        inv_v2 = 1.0 / np.maximum(v2, 1e-6)
        alpha = np.sum((img - c_n) * v, axis=2) * inv_v2
        proj = c_n + np.clip(alpha, 0.0, 1.0)[:, :, None] * v
        perp2 = np.sum((img - proj) ** 2, axis=2)
        is_aa = has_span & (alpha > 0.05) & (alpha < 0.95) & (perp2 <= 0.012 * v2) & (perp2 <= 0.0036)
        if not np.any(is_aa):
            break
        alpha_src = np.sum((src_f - c_n) * v, axis=2) * inv_v2
        snap_p = is_aa & (alpha_src >= 0.50)
        snap_n = is_aa & (alpha_src < 0.50)
        img = np.where(snap_p[:, :, None], c_p, np.where(snap_n[:, :, None], c_n, img))

    # First-class CNN skeleton & dark ridge protection: never let AA unmixing erase a detected line spine
    if skel_2x is not None and np.any(skel_2x):
        img = np.where(skel_2x[:, :, None], src_f, img)
    elif ink_center_2x is not None:
        g_clean = 0.2126 * img[:, :, 0] + 0.7152 * img[:, :, 1] + 0.0722 * img[:, :, 2]
        g_nb_mean = 0.5 * (_remap_bilinear(gray, xp2, yp2) + _remap_bilinear(gray, xn2, yn2))
        is_erased_ridge = (
            (ink_center_2x >= 0.35)
            & (g_clean > gray + (6.0 / 255.0))
            & (gray < g_nb_mean - (4.0 / 255.0))
        )
        if np.any(is_erased_ridge):
            img = np.where(is_erased_ridge[:, :, None], src_f, img)

    return np.clip(np.rint(img * 255.0), 0, 255).astype(np.uint8)


def _weighted_oklab_image_f32(lab_img: np.ndarray, cw: float = 2.4) -> np.ndarray:
    out = np.empty_like(lab_img, dtype=np.float32)
    out[:, :, 0] = np.clip(lab_img[:, :, 0], 0.0, 1.0)
    out[:, :, 1] = lab_img[:, :, 1] * float(cw)
    out[:, :, 2] = lab_img[:, :, 2] * float(cw)
    return out


def _dedup_faces_to_palette(
    face_id: np.ndarray,
    n_f: int,
    sr_clean: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute exact per-face rounded mean RGB, deduplicate identical colors, and relabel 4-connected regions."""
    fl = face_id.ravel()
    rf = sr_clean.reshape(-1, 3).astype(np.float64)
    ar = np.bincount(fl, minlength=n_f)
    face_rgbs = np.zeros((n_f, 3), dtype=np.uint8)
    for c in range(3):
        face_rgbs[:, c] = np.clip(
            np.rint(np.bincount(fl, weights=rf[:, c], minlength=n_f) / np.maximum(ar, 1)), 0, 255
        ).astype(np.uint8)

    rgb_keys = (
        (face_rgbs[:, 0].astype(np.int32) << 16)
        | (face_rgbs[:, 1].astype(np.int32) << 8)
        | face_rgbs[:, 2].astype(np.int32)
    )
    uniq_k, inv_k = np.unique(rgb_keys, return_inverse=True)
    pal_rgbs = np.stack([(uniq_k >> 16) & 255, (uniq_k >> 8) & 255, uniq_k & 255], axis=1).astype(np.uint8)
    pal_labs = srgb_to_toe_oklab(pal_rgbs)

    pal_grid = inv_k[face_id].astype(np.int32)
    reg_2x = (sk_label(pal_grid + 1, connectivity=1) - 1).astype(np.int32)
    n_reg = int(reg_2x.max()) + 1
    reg_pal = np.zeros(n_reg, dtype=np.int32)
    reg_pal[reg_2x.ravel()] = pal_grid.ravel()
    return reg_2x, reg_pal, pal_rgbs, pal_labs


def _enforce_gradient_step_cap_2x(
    reg_2x: np.ndarray,
    reg_pal: np.ndarray,
    pal_rgbs: np.ndarray,
    pal_plabs: np.ndarray,
    sr_smooth_2x: np.ndarray,
    bnd_2x: np.ndarray,
    *,
    ic_2x: np.ndarray | None = None,
    skel_2x: np.ndarray | None = None,
    stroke_body_2x: np.ndarray | None = None,
    max_grad_steps: int = 8,
    allow_subdivide: bool = False,
    exact_target_colors: int | None = None,
    jnd_base: float = 3.0,
    pal_merge_jnd: float = 2.8,
    a_ricco: float = 16.0,
    y_flare: float = 0.025,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Enforce per-gradient-domain maximum step count (`低=3阶 / 中=5阶 / 高=8阶 / 极致=14阶`)."""
    n_reg = int(reg_2x.max()) + 1
    pal_list = [tuple(int(c) for c in row) for row in pal_rgbs.tolist()]
    if n_reg < 2 or max_grad_steps <= 0:
        return reg_2x, reg_pal, [f"#{r:02x}{g:02x}{b:02x}" for r, g, b in pal_list]

    dh = reg_2x[:-1, :] != reg_2x[1:, :]
    ra_h, rb_h = reg_2x[:-1, :][dh], reg_2x[1:, :][dh]
    bh = np.maximum(bnd_2x[:-1, :][dh], bnd_2x[1:, :][dh])

    dv = reg_2x[:, :-1] != reg_2x[:, 1:]
    ra_v, rb_v = reg_2x[:, :-1][dv], reg_2x[:, 1:][dv]
    bv = np.maximum(bnd_2x[:, :-1][dv], bnd_2x[:, 1:][dv])

    ra = np.concatenate([ra_h, ra_v]).astype(np.int64)
    rb = np.concatenate([rb_h, rb_v]).astype(np.int64)
    sb = np.concatenate([bh, bv]).astype(np.float64)
    if len(ra) == 0:
        return reg_2x, reg_pal, [f"#{r:02x}{g:02x}{b:02x}" for r, g, b in pal_list]

    lo = np.minimum(ra, rb)
    hi = np.maximum(ra, rb)
    keys = (lo << 32) | hi
    uk, inv, cnt = np.unique(keys, return_inverse=True, return_counts=True)
    bnd_sum = np.bincount(inv, weights=sb, minlength=len(uk))
    ea = (uk >> 32).astype(np.int32)
    eb = (uk & 0xFFFFFFFF).astype(np.int32)
    seam_b = (bnd_sum / np.maximum(cnt, 1)).astype(np.float32)

    areas = np.bincount(reg_2x.ravel(), minlength=n_reg).astype(np.int64)
    perim = np.bincount(ea, weights=cnt, minlength=n_reg) + np.bincount(eb, weights=cnt, minlength=n_reg)
    perim += np.bincount(reg_2x[0, :].ravel(), minlength=n_reg)
    perim += np.bincount(reg_2x[-1, :].ravel(), minlength=n_reg)
    perim += np.bincount(reg_2x[:, 0].ravel(), minlength=n_reg)
    perim += np.bincount(reg_2x[:, -1].ravel(), minlength=n_reg)
    r_m = (2.0 * areas.astype(np.float64)) / np.maximum(perim.astype(np.float64), 1.0)
    mean_ic = (
        (np.bincount(reg_2x.ravel(), weights=ic_2x.ravel(), minlength=n_reg) / np.maximum(areas, 1))
        if ic_2x is not None
        else None
    )
    mean_skel = (
        (np.bincount(reg_2x.ravel(), weights=skel_2x.ravel(), minlength=n_reg) / np.maximum(areas, 1))
        if skel_2x is not None
        else None
    )
    mean_sb = (
        (np.bincount(reg_2x.ravel(), weights=stroke_body_2x.ravel(), minlength=n_reg) / np.maximum(areas, 1))
        if stroke_body_2x is not None
        else None
    )

    la = pal_plabs[reg_pal[ea]]
    lb = pal_plabs[reg_pal[eb]]
    de = np.sqrt((la[:, 0] - lb[:, 0]) ** 2 + 4.0 * ((la[:, 1] - lb[:, 1]) ** 2 + (la[:, 2] - lb[:, 2]) ** 2))

    # Build V4-interior smooth gradient domains via Union-Find over soft seams only (excluding V5 strokes/ridges)
    dom_par = list(range(n_reg))

    def _dfind(x: int) -> int:
        while dom_par[x] != x:
            dom_par[x] = dom_par[dom_par[x]]
            x = dom_par[x]
        return x

    soft_mask = (seam_b < 0.20) & (de < 0.22) & (r_m[ea] >= 2.2) & (r_m[eb] >= 2.2)
    if mean_ic is not None:
        soft_mask &= (mean_ic[ea] < 0.24) & (mean_ic[eb] < 0.24)
    if mean_skel is not None:
        soft_mask &= (mean_skel[ea] < 0.14) & (mean_skel[eb] < 0.14)
    soft_edges: list[tuple[int, int]] = []
    for a, b in zip(ea[soft_mask].tolist(), eb[soft_mask].tolist()):
        soft_edges.append((a, b))
        ra_d, rb_d = _dfind(a), _dfind(b)
        if ra_d != rb_d:
            dom_par[rb_d] = ra_d

    dom_members: dict[int, list[int]] = {}
    for r in range(n_reg):
        dom_members.setdefault(_dfind(r), []).append(r)
    dom_edges: dict[int, list[tuple[int, int]]] = {}
    for a, b in soft_edges:
        dom_edges.setdefault(_dfind(a), []).append((a, b))

    # --- Case A: Down-Cap domains that exceed `max_grad_steps` distinct color steps ---
    r_flat = reg_2x.ravel()
    rgb_f = sr_smooth_2x.reshape(-1, 3).astype(np.float64)
    reg_rgb_sum = np.zeros((n_reg, 3), dtype=np.float64)
    for c in range(3):
        reg_rgb_sum[:, c] = np.bincount(r_flat, weights=rgb_f[:, c], minlength=n_reg)

    cur_pal = reg_pal.copy()
    reg_par = list(range(n_reg))

    def _rfind(x: int) -> int:
        while reg_par[x] != x:
            reg_par[x] = reg_par[reg_par[x]]
            x = reg_par[x]
        return x

    any_capped = False
    for d_root, members in dom_members.items():
        if len(members) <= max_grad_steps or len({int(cur_pal[r]) for r in members}) <= max_grad_steps:
            continue
        edges_d = dom_edges.get(d_root, [])
        if not edges_d:
            continue

        live_plab = {r: pal_plabs[int(cur_pal[r])].astype(np.float64) for r in members}
        live_rgb_s = {r: reg_rgb_sum[r].copy() for r in members}
        live_a = {r: int(areas[r]) for r in members}
        ver = {r: 0 for r in members}
        adj: dict[int, set[int]] = {r: set() for r in members}
        for u, v in edges_d:
            if u != v:
                adj[u].add(v)
                adj[v].add(u)

        def _edge_cost(u: int, v: int) -> float:
            pu, pv = live_plab[u], live_plab[v]
            dl, da, db = pu[0] - pv[0], pu[1] - pv[1], pu[2] - pv[2]
            au, av = live_a[u], live_a[v]
            return ((au * av) / max(float(au + av), 1.0)) * (dl * dl + 4.0 * (da * da + db * db))

        heap: list[tuple[float, int, int, int, int]] = []
        for u, v in edges_d:
            if u != v:
                heapq.heappush(heap, (_edge_cost(u, v), u, v, 0, 0))

        live_roots = set(members)
        pal_ref_cnt: dict[int, int] = {}
        for r in members:
            p_r = int(cur_pal[r])
            pal_ref_cnt[p_r] = pal_ref_cnt.get(p_r, 0) + 1

        while len(live_roots) > max_grad_steps and len(pal_ref_cnt) > max_grad_steps and heap:
            _, u0, v0, vu, vv = heapq.heappop(heap)
            ru, rv = _rfind(u0), _rfind(v0)
            if ru == rv:
                continue
            if ver[ru] != vu or ver[rv] != vv:
                heapq.heappush(heap, (_edge_cost(ru, rv), ru, rv, ver[ru], ver[rv]))
                continue
            if live_a[ru] < live_a[rv]:
                ru, rv = rv, ru

            reg_par[rv] = ru
            live_roots.discard(rv)
            p_rv = int(cur_pal[rv])
            pal_ref_cnt[p_rv] -= 1
            if pal_ref_cnt[p_rv] <= 0:
                del pal_ref_cnt[p_rv]

            live_a[ru] += live_a[rv]
            live_rgb_s[ru] += live_rgb_s[rv]
            mean_u8 = np.clip(np.rint(live_rgb_s[ru] / max(live_a[ru], 1)), 0, 255).astype(np.uint8)
            live_plab[ru] = srgb_to_toe_oklab(mean_u8).astype(np.float64)
            ver[ru] += 1
            any_capped = True

            for nb in list(adj[rv]):
                rnb = _rfind(nb)
                if rnb != ru:
                    adj[ru].add(rnb)
                    adj[rnb].add(ru)
            adj[rv].clear()
            for nb in list(adj[ru]):
                rnb = _rfind(nb)
                if rnb != ru:
                    heapq.heappush(heap, (_edge_cost(ru, rnb), ru, rnb, ver[ru], ver[rnb]))

        for root in live_roots:
            if live_a[root] > int(areas[root]):
                mean_u8 = np.clip(np.rint(live_rgb_s[root] / max(live_a[root], 1)), 0, 255).astype(np.uint8)
                cur_pal[root] = len(pal_list)
                pal_list.append((int(mean_u8[0]), int(mean_u8[1]), int(mean_u8[2])))

    if any_capped:
        lut = np.array([_rfind(r) for r in range(n_reg)], dtype=np.int32)
        pal_grid_new = cur_pal[lut[reg_2x]]
        reg_2x = (sk_label(pal_grid_new + 1, connectivity=1) - 1).astype(np.int32)
        n_reg = int(reg_2x.max()) + 1
        reg_pal = np.zeros(n_reg, dtype=np.int32)
        reg_pal[reg_2x.ravel()] = pal_grid_new.ravel()

    # --- Case B: Up-Stratify (`ultra` 14-step solid mode) along smooth in-domain 1st Color-PCA field ---
    if allow_subdivide and max_grad_steps >= 10 and not any_capped:
        h2_u, w2_u = reg_2x.shape
        pal_grid_u = reg_pal[reg_2x].copy()
        changed_u = False
        erode_k = np.ones((7, 7), dtype=np.uint8)
        for _, members in dom_members.items():
            tot_a = sum(int(areas[r]) for r in members)
            if tot_a < 4500 or len(members) >= max_grad_steps:
                continue
            # Never subdivide thin strokes, lineart networks, or near-black ink into fake gradient bands
            if len(members) == 1:
                r0 = members[0]
                if r_m[r0] < 5.0:
                    continue
                if max(pal_list[int(reg_pal[r0])]) <= 44:
                    continue
            if mean_ic is not None:
                dom_ic = sum(float(mean_ic[r]) * int(areas[r]) for r in members) / float(tot_a)
                if dom_ic >= 0.16:
                    continue
            if mean_skel is not None:
                dom_sk = sum(float(mean_skel[r]) * int(areas[r]) for r in members) / float(tot_a)
                if dom_sk >= 0.08:
                    continue
            if mean_sb is not None:
                dom_sb = sum(float(mean_sb[r]) * int(areas[r]) for r in members) / float(tot_a)
                if dom_sb >= 0.22:
                    continue

            dom_mask = np.isin(reg_2x, members)
            ys, xs = np.nonzero(dom_mask)
            if len(ys) < 4000:
                continue

            # Measure gradient energy strictly inside the 3-subpx eroded interior (ignoring AA border shoulders
            # so pure flat cel-shaded fills are never sliced into false concentric halos on Ultra!)
            y0, y1 = int(ys.min()), int(ys.max()) + 1
            x0, x1 = int(xs.min()), int(xs.max()) + 1
            py0, py1 = max(0, y0 - 3), min(h2_u, y1 + 3)
            px0, px1 = max(0, x0 - 3), min(w2_u, x1 + 3)
            m_pad = dom_mask[py0:py1, px0:px1].astype(np.uint8)
            m_er_pad = cv2.erode(m_pad, erode_k, borderType=cv2.BORDER_REPLICATE)
            m_int_loc = (m_er_pad[y0 - py0 : y1 - py0, x0 - px0 : x1 - px0] > 0) & (
                bnd_2x[y0:y1, x0:x1] < 0.16
            )
            int_in_dom = m_int_loc[ys - y0, xs - x0]
            if int(int_in_dom.sum()) < 2500:
                continue

            pix = sr_smooth_2x[ys, xs].astype(np.float64)
            cur_rgb_arr = np.asarray(pal_list, dtype=np.float64)[pal_grid_u[ys, xs]]
            pix_int = pix[int_in_dom]
            cur_int = cur_rgb_arr[int_in_dom]
            if float(np.sqrt(np.mean((pix_int - cur_int) ** 2))) < 2.6:
                continue

            mu = np.mean(pix_int, axis=0)
            dc_int = pix_int - mu[None, :]
            _, eigvecs = np.linalg.eigh((dc_int.T @ dc_int) / float(len(pix_int)))
            proj = ((pix - mu[None, :]) @ eigvecs[:, 2]).astype(np.float32)

            # Spatially smooth scalar projection strictly inside domain bbox via normalized Gaussian
            # convolution (preferring clean interior samples to eliminate AA border contamination).
            m_loc = dom_mask[y0:y1, x0:x1].astype(np.float32)
            w_loc = np.where(m_int_loc, 1.0, 0.15 * m_loc).astype(np.float32)
            p_loc = np.zeros((y1 - y0, x1 - x0), dtype=np.float32)
            p_loc[ys - y0, xs - x0] = proj
            num_s = cv2.GaussianBlur(p_loc * w_loc, (0, 0), sigmaX=4.5, sigmaY=4.5, borderType=cv2.BORDER_REPLICATE)
            den_s = cv2.GaussianBlur(w_loc, (0, 0), sigmaX=4.5, sigmaY=4.5, borderType=cv2.BORDER_REPLICATE)
            proj_s = (num_s / np.maximum(den_s, 1e-6))[ys - y0, xs - x0]

            p_lo = float(np.percentile(proj_s[int_in_dom], 1.0))
            p_hi = float(np.percentile(proj_s[int_in_dom], 99.0))
            span = p_hi - p_lo
            if span < 12.0:
                continue
            k_target = min(int(max_grad_steps), max(len(members) + 2, int(round(span / 5.5))))
            if k_target <= len(members):
                continue
            bins = np.floor(np.clip((proj_s - p_lo) / span, 0.0, 0.9999) * k_target).astype(np.int32)
            # Clean tiny quantization crumbs inside domain (< 48 subpixels) into adjacent smooth band
            b_loc = np.full((y1 - y0, x1 - x0), -1, dtype=np.int32)
            b_loc[ys - y0, xs - x0] = bins
            cc_b = sk_label(b_loc + 1, connectivity=1)
            cc_cnt_b = np.bincount(cc_b.ravel())
            small_c = (cc_cnt_b < 48)
            small_c[0] = False
            if bool(np.any(small_c)):
                tiny_m = small_c[cc_b] & (b_loc >= 0)
                if bool(np.any(tiny_m)):
                    good_m = (b_loc >= 0) & (~tiny_m)
                    if bool(np.any(good_m)):
                        _, idx_nn = ndi.distance_transform_edt(~good_m, return_indices=True)
                        b_loc[tiny_m] = b_loc[idx_nn[0][tiny_m], idx_nn[1][tiny_m]]
                        bins = b_loc[ys - y0, xs - x0]

            bin_to_pid = np.zeros(k_target, dtype=np.int32)
            for b_i in np.unique(bins).tolist():
                bm_int = (bins == b_i) & int_in_dom
                src_pix = pix[bm_int] if int(bm_int.sum()) >= 32 else pix[bins == b_i]
                m_c = np.clip(np.rint(np.mean(src_pix, axis=0)), 0, 255).astype(np.uint8)
                bin_to_pid[b_i] = len(pal_list)
                pal_list.append((int(m_c[0]), int(m_c[1]), int(m_c[2])))
            pal_grid_u[ys, xs] = bin_to_pid[bins]
            changed_u = True

        if changed_u:
            # Preserve 100% of already-solved pure de-bleeded stroke & fill colors outside subdivided smooth
            # gradient domains, and deduplicate newly created PCA gradient swatches without re-measuring pixels.
            reg_2x = (sk_label(pal_grid_u + 1, connectivity=1) - 1).astype(np.int32)
            n_reg = int(reg_2x.max()) + 1
            reg_pal = np.zeros(n_reg, dtype=np.int32)
            reg_pal[reg_2x.ravel()] = pal_grid_u.ravel()
            pal_arr = np.asarray(pal_list, dtype=np.uint8)
            frgb_u = pal_arr[reg_pal]
            reg_2x, reg_pal, pal_rgbs_u, _ = consolidate_palette_jnd(
                reg_2x,
                n_reg,
                frgb_u,
                bnd_2x=bnd_2x,
                pal_merge_jnd=max(1.2, float(pal_merge_jnd) * 0.90),
                target_colors=exact_target_colors,
                small_boost=0.35,
                disconnected_mult=1.0,
                enable_pass2=False,
                y_flare=float(y_flare),
            )
            pal_list = [tuple(int(c) for c in row) for row in pal_rgbs_u.tolist()]

    # Compact used palette entries
    used_p = np.unique(reg_pal)
    remap = np.full(len(pal_list), -1, dtype=np.int32)
    final_hexes: list[str] = []
    for ni, op in enumerate(used_p.tolist()):
        remap[op] = ni
        r, g, b = pal_list[op]
        final_hexes.append(f"#{r:02x}{g:02x}{b:02x}")
    reg_pal = remap[reg_pal].astype(np.int32)
    return reg_2x.astype(np.int32), reg_pal, final_hexes


def absorb_small_regions_2x(
    reg_2x: np.ndarray,
    reg_pal: np.ndarray,
    pal_hexes: list[str],
    *,
    min_region_area_px: float = 0.0,
    max_speck_area_2x: int = 4,
    skel_2x: np.ndarray | None = None,
    y_flare: float = 0.025,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Perceptually absorb tiny crumbs/specks into their closest larger neighboring region.

    Two modes:
    - **Smart Auto (`min_region_area_px <= 0.0`, default)**:
      Always absorbs degenerate specks (`<= max_speck_area_2x`, default `4 subpx = 1.0 px^2`), plus
      multi-neighbor boundary AA caps (`<= 16 subpx = 4.0 px^2`, `min_dE <= 36.0`) and low-contrast
      1-neighbor noise blotches (`<= 16 subpx`, `dE <= 18.0`), while preserving isolated high-contrast
      artistic dots (e.g. tiny nose dots & eye catchlights).
    - **Explicit Hard Minimum Area (`min_region_area_px > 0.0`, in 1x `px^2`)**:
      Iteratively merges EVERY region with `area_2x < round(4 * min_region_area_px)` into its
      perceptually closest larger neighboring region (`CIEDE2000 - 2.0 * shared_border_ratio`) and
      compacts unused palette entries.
    """
    if reg_2x.size == 0 or len(pal_hexes) == 0:
        return reg_2x, reg_pal, pal_hexes
    explicit = float(min_region_area_px) > 0.0
    if not explicit and int(max_speck_area_2x) <= 0:
        return reg_2x, reg_pal, pal_hexes

    hard_min_2x = max(2, int(round(4.0 * float(min_region_area_px)))) if explicit else max(0, int(max_speck_area_2x))
    auto_crumb_max_2x = 16  # 4.0 px^2 smart boundary-crumb ceiling in Auto mode
    auto_blister_max_2x = 80  # 20.0 px^2 ultra-low-contrast boundary blister ceiling (kills shading spikes)
    max_passes = 12 if explicit else 2

    cur = reg_2x.astype(np.int32).copy()
    cur_pal = reg_pal.astype(np.int32).copy()
    pal_rgbs = np.array(
        [[int(hx[1:3], 16), int(hx[3:5], 16), int(hx[5:7], 16)] for hx in pal_hexes],
        dtype=np.float64,
    )
    pal_labs = rgb_to_mesopic_cielab(pal_rgbs, y_flare=float(y_flare)).astype(np.float64)
    zeros_e = np.zeros(cur.shape, dtype=np.float32)
    sk_flat = skel_2x.astype(np.uint8).ravel() if skel_2x is not None else None

    for _ in range(max_passes):
        n_reg = int(cur.max()) + 1
        if n_reg < 2:
            break
        areas = np.bincount(cur.ravel(), minlength=n_reg).astype(np.int64)
        cand_lim = hard_min_2x if explicit else max(hard_min_2x + 1, auto_blister_max_2x + 1)
        small_ids = np.nonzero((areas > 0) & (areas < cand_lim))[0]
        if len(small_ids) == 0:
            break

        ea, eb, w_arr, _, perim_arr = _extract_rag_and_perim(cur, zeros_e, n_reg)
        if len(ea) == 0:
            break
        adj: list[list[tuple[int, int]]] = [[] for _ in range(n_reg)]
        for u, v, w_uv in zip(ea.tolist(), eb.tolist(), w_arr.tolist()):
            adj[u].append((v, w_uv))
            adj[v].append((u, w_uv))

        sk_m = (
            (np.bincount(cur.ravel(), weights=sk_flat, minlength=n_reg) / np.maximum(areas, 1))
            if (sk_flat is not None and not explicit)
            else None
        )

        # Sort smallest-first so clusters of tiny specks coalesce outward cleanly into surrounding large regions
        small_sorted = sorted(small_ids.tolist(), key=lambda r: (int(areas[r]), r))
        par = np.arange(n_reg, dtype=np.int32)
        merged = False

        for r in small_sorted:
            nbs = adj[r]
            if not nbs:
                continue
            ar = int(areas[r])
            pr = float(max(int(perim_arr[r]), 1))
            lr = pal_labs[int(cur_pal[r])]

            if explicit:
                # Prefer neighbors that already meet `hard_min_2x`, else strictly larger neighbors, else tie-break
                pool = [(nb, w_rn) for nb, w_rn in nbs if int(areas[nb]) >= hard_min_2x]
                if not pool:
                    pool = [(nb, w_rn) for nb, w_rn in nbs if int(areas[nb]) > ar or (int(areas[nb]) == ar and nb < r)]
                if not pool:
                    continue
                best_nb = min(
                    pool,
                    key=lambda t: (
                        ciede2000_scalar(*lr, *pal_labs[int(cur_pal[t[0]])]) - 2.0 * (float(t[1]) / pr),
                        -int(areas[t[0]]),
                    ),
                )[0]
                par[r] = best_nb
                merged = True
            else:
                # Smart Auto mode
                larger_pool = [(nb, w_rn) for nb, w_rn in nbs if int(areas[nb]) > ar]
                if not larger_pool:
                    if ar <= hard_min_2x:
                        larger_pool = [(nb, w_rn) for nb, w_rn in nbs if nb < r]
                    if not larger_pool:
                        continue
                scored = [
                    (
                        ciede2000_scalar(*lr, *pal_labs[int(cur_pal[nb])]),
                        ciede2000_scalar(*lr, *pal_labs[int(cur_pal[nb])]) - 2.0 * (float(w_rn) / pr),
                        nb,
                    )
                    for nb, w_rn in larger_pool
                ]
                best_de, _, best_nb = min(scored, key=lambda x: (x[1], -int(areas[x[2]])))

                if ar <= hard_min_2x:
                    par[r] = best_nb
                    merged = True
                elif ar <= auto_crumb_max_2x:
                    if len(nbs) == 1:
                        # Enclosed 1-neighbor dot: absorb only low-contrast noise; preserve nose dots / eye highlights!
                        if best_de <= 18.0:
                            par[r] = best_nb
                            merged = True
                    else:
                        max_nb_a = max(int(areas[nb]) for nb, _ in nbs)
                        is_sk_line = sk_m is not None and float(sk_m[r]) >= 0.30 and ar > 10
                        # Protect strict bright specular catchlight peaks (e.g. eye catchlight sitting on the
                        # dark lash/pupil border: strictly brighter than EVERY neighbor by >= 12 L*), while
                        # still absorbing all dark/intermediate boundary crumbs around eye corners & lashes!
                        nb_Ls = [float(pal_labs[int(cur_pal[nb]), 0]) for nb, _ in nbs]
                        lr_L = float(lr[0])
                        is_bright_catchlight = (
                            ar >= 6
                            and best_de >= 18.0
                            and lr_L > max(nb_Ls) + 12.0
                        )
                        if max_nb_a >= 3 * ar and (not is_sk_line) and (not is_bright_catchlight) and best_de <= 36.0:
                            par[r] = best_nb
                            merged = True
                elif ar <= auto_blister_max_2x and len(nbs) >= 2:
                    # Ultra-low-contrast boundary blister (e.g. 12 px^2 faint sweat/JPEG dent sitting on a soft
                    # chest/skin shading seam): absorbs cleanly into its nearly identical massive host so it
                    # never creates a spiky T-junction dent along smooth shading contours!
                    max_nb_a = max(int(areas[nb]) for nb, _ in nbs)
                    is_sk_line = sk_m is not None and float(sk_m[r]) >= 0.25
                    if max_nb_a >= 15 * ar and (not is_sk_line) and best_de <= 6.5:
                        par[r] = best_nb
                        merged = True

        if not merged:
            break

        # Flatten Union-Find paths and rebuild connected components by palette color
        for i in range(n_reg):
            root = int(par[i])
            while par[root] != root:
                root = int(par[root])
            par[i] = root
        pal_grid = cur_pal[par[cur]]
        cur = (sk_label(pal_grid + 1, connectivity=1) - 1).astype(np.int32)
        n_new = int(cur.max()) + 1
        cur_pal = np.zeros(n_new, dtype=np.int32)
        cur_pal[cur.ravel()] = pal_grid.ravel()

    # Compact surviving palette entries (drops orphan colors used exclusively by absorbed specks!)
    used_p = np.unique(cur_pal)
    remap = np.full(len(pal_hexes), -1, dtype=np.int32)
    new_hexes: list[str] = []
    for ni, op in enumerate(used_p.tolist()):
        remap[op] = ni
        new_hexes.append(pal_hexes[op])
    cur_pal = remap[cur_pal].astype(np.int32)
    return cur.astype(np.int32), cur_pal, new_hexes


def absorb_gradient_edge_blisters_2x(
    reg_2x: np.ndarray,
    reg_pal: np.ndarray,
    pal_hexes: list[str],
    bnd_2x: np.ndarray,
    *,
    skel_2x: np.ndarray | None = None,
    locked_pids: set[int] | None = None,
    max_blister_area_2x: int = 260,
    y_flare: float = 0.015,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Eliminate single-sided semi-circular edge blisters clinging to the hard side wall of a gradient slice.

    Unlike genuine transverse gradient bands (which span between >=2 hard walls or form full-width steps),
    a side-wall blister touches ONLY ONE hard outer wall (`B`, mean_bnd >= 0.38) and is cupped inside ONE
    dominant soft-walled host slice (`A`, mean_bnd < 0.34, area >= 3.5x), with either same-gradient color
    (`dE00 <= 18.0`) or optical AA blend between `A` and `B`. Strictly protects V5 strokes, transverse
    gradient slices, enclosed details, and bright specular catchlights!
    """
    n_reg_init = int(reg_2x.max()) + 1
    if n_reg_init < 3:
        return reg_2x, reg_pal, pal_hexes

    cur = reg_2x.astype(np.int32).copy()
    cur_pal = reg_pal.astype(np.int32).copy()
    pal_rgbs = np.array(
        [[int(hx[1:3], 16), int(hx[3:5], 16), int(hx[5:7], 16)] for hx in pal_hexes],
        dtype=np.float64,
    )
    pal_labs = rgb_to_mesopic_cielab(pal_rgbs, y_flare=float(y_flare)).astype(np.float64)
    pal_ok = srgb_to_toe_oklab(pal_rgbs.astype(np.uint8).reshape(-1, 1, 3)).reshape(-1, 3).astype(np.float64) * 100.0
    sk_flat = skel_2x.astype(np.uint8).ravel() if skel_2x is not None else None
    locked_set = locked_pids or set()

    for _ in range(3):
        n_reg = int(cur.max()) + 1
        if n_reg < 3:
            break
        areas = np.bincount(cur.ravel(), minlength=n_reg).astype(np.int64)
        cand_ids = np.nonzero((areas > 0) & (areas <= int(max_blister_area_2x)))[0]
        if len(cand_ids) == 0:
            break

        ea, eb, w_arr, mb_arr, perim_arr = _extract_rag_and_perim(cur, bnd_2x, n_reg)
        if len(ea) == 0:
            break
        adj: list[list[tuple[int, int, float]]] = [[] for _ in range(n_reg)]
        for u, v, w_uv, mb_uv in zip(ea.tolist(), eb.tolist(), w_arr.tolist(), mb_arr.tolist()):
            adj[u].append((v, w_uv, mb_uv))
            adj[v].append((u, w_uv, mb_uv))

        sk_m = (
            (np.bincount(cur.ravel(), weights=sk_flat, minlength=n_reg) / np.maximum(areas, 1))
            if sk_flat is not None
            else None
        )

        par = np.arange(n_reg, dtype=np.int32)
        merged = False
        for r in sorted(cand_ids.tolist(), key=lambda x: (int(areas[x]), x)):
            if int(cur_pal[r]) in locked_set:
                continue
            if sk_m is not None and float(sk_m[r]) >= 0.22:
                continue
            nbs = adj[r]
            if len(nbs) < 2:
                continue
            ar = int(areas[r])
            pr = float(max(int(perim_arr[r]), 1))
            # Classify edges into hard exterior walls vs soft interior gradient seams
            hard_nbs = [(nb, w_rn, mb) for nb, w_rn, mb in nbs if mb >= 0.38 and w_rn >= max(3, int(0.12 * pr))]
            soft_nbs = [
                (nb, w_rn, mb)
                for nb, w_rn, mb in nbs
                if mb < 0.34 and int(areas[nb]) >= max(3 * ar, ar + 120) and int(cur_pal[nb]) not in locked_set
            ]
            # Key topological invariant (Image 2): a side-wall blister touches ONLY 1 hard wall (`B`) and is
            # cupped by a single dominant soft host slice (`A`); transverse gradient slices touch >=2 hard walls!
            if len(hard_nbs) != 1 or not soft_nbs:
                continue
            b_nb, w_b, _ = hard_nbs[0]
            a_nb, w_a, _ = max(soft_nbs, key=lambda t: (t[1], int(areas[t[0]])))
            if (float(w_b) / pr) < 0.22 or (float(w_a) / pr) < 0.32:
                continue
            # Shallow semi-circular / sliver profile against wall B (mean depth <= 5.0 subpx)
            if (float(ar) / max(float(w_b), 1.0)) > 5.2:
                continue

            lr = pal_labs[int(cur_pal[r])]
            la = pal_labs[int(cur_pal[a_nb])]
            de_a = ciede2000_scalar(*lr, *la)
            # Strictly protect bright specular catchlights
            nb_Ls = [float(pal_labs[int(cur_pal[nb]), 0]) for nb, _, _ in nbs if int(cur_pal[nb]) not in locked_set]
            if nb_Ls and float(lr[0]) > max(nb_Ls) + 12.0 and de_a >= 16.0:
                continue

            absorb_ok = False
            if de_a <= 18.5:
                absorb_ok = True
            elif int(cur_pal[b_nb]) not in locked_set:
                # Optical AA blend test along linear Oklab segment A -- B
                ok_r = pal_ok[int(cur_pal[r])]
                ok_a = pal_ok[int(cur_pal[a_nb])]
                ok_b = pal_ok[int(cur_pal[b_nb])]
                ab = ok_b - ok_a
                ab_l = float(np.linalg.norm(ab))
                if ab_l >= 10.0:
                    t_p = float(np.dot(ok_r - ok_a, ab)) / (ab_l * ab_l)
                    d_perp = float(np.linalg.norm(ok_r - (ok_a + np.clip(t_p, 0.0, 1.0) * ab)))
                    if 0.02 <= t_p <= 0.98 and d_perp <= 7.5:
                        absorb_ok = True

            if absorb_ok:
                par[r] = a_nb
                merged = True

        if not merged:
            break

        for i in range(n_reg):
            root = int(par[i])
            while par[root] != root:
                root = int(par[root])
            par[i] = root
        pal_grid = cur_pal[par[cur]]
        cur = (sk_label(pal_grid + 1, connectivity=1) - 1).astype(np.int32)
        n_new = int(cur.max()) + 1
        cur_pal = np.zeros(n_new, dtype=np.int32)
        cur_pal[cur.ravel()] = pal_grid.ravel()

    used_p = np.unique(cur_pal)
    remap = np.full(len(pal_hexes), -1, dtype=np.int32)
    new_hexes: list[str] = []
    for ni, op in enumerate(used_p.tolist()):
        remap[op] = ni
        new_hexes.append(pal_hexes[op])
    cur_pal = remap[cur_pal].astype(np.int32)
    return cur.astype(np.int32), cur_pal, new_hexes


def _absorb_degenerate_specks_2x(
    reg_2x: np.ndarray,
    reg_pal: np.ndarray,
    pal_hexes: list[str],
    *,
    max_speck_area_2x: int = 4,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Backwards-compatible wrapper around `absorb_small_regions_2x`."""
    return absorb_small_regions_2x(
        reg_2x, reg_pal, pal_hexes, min_region_area_px=0.0, max_speck_area_2x=int(max_speck_area_2x),
    )


def segment_unified_planar_2x(
    sr_2x: np.ndarray,
    v4,
    *,
    target_colors: int = 128,
    exact_target_colors: int | None = None,
    unmix_iters: int = 2,
    rd_scale: float = 1.0,
    min_pal_dist: float = 0.015,
    max_grad_steps: int = 8,
    subdivide_gradients: bool = False,
    jnd_base: float = 3.0,
    pal_merge_jnd: float = 2.8,
    a_ricco: float = 16.0,
    csf_small_gain: float = 8.0,
    y_flare: float = 0.025,
    span_mult: float = 1.45,
    min_region_area_2x: int = 4,
    min_region_area_px: float = 0.0,
    adaptive_cfg=None,
    exclude_mask_2x: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, list[str], np.ndarray]:
    """Unified single-layer planar color partition at 2x resolution (V5 CNN Skeleton + Plan A S-CIELAB).

    When `exclude_mask_2x` is supplied (verified super-gradient overlay cavities), World 1 partitions
    STRICTLY `~exclude_mask_2x` (V5 clear contours, strokes, text, frames) with zero palette theft and
    zero border-to-gradient merging, leaving `exclude_mask_2x` as an immutable locked sentinel void.
    """
    del target_colors, rd_scale, min_pal_dist, csf_small_gain, span_mult
    h2, w2 = sr_2x.shape[:2]
    eff_jb = float(jnd_base) * (float(adaptive_cfg.jnd_base_mult) if adaptive_cfg is not None else 1.0)
    eff_pal_jnd = float(pal_merge_jnd) * (float(adaptive_cfg.pal_jnd_mult) if adaptive_cfg is not None else 1.0)
    eff_a_ricco = float(a_ricco) * (float(adaptive_cfg.a_ricco_mult) if adaptive_cfg is not None else 1.0)
    # Tier-invariant stroke/topology reference: ALL 4 tiers (`low`/`medium`/`high`/`ultra`) extract
    # identical, unbroken, minimal-color lines at `topo_jb` (`~3.0`); `low`/`medium` then coarsen ONLY
    # non-stroke fills via `merge_non_stroke_fills_2x`, while `ultra` refines ONLY smooth gradient fills
    # via PCA sub-stratification (`subdivide_gradients=True`, `pal_merge_jnd=1.7`).
    topo_jb = 3.0 * (float(adaptive_cfg.jnd_base_mult) if adaptive_cfg is not None else 1.0)
    topo_a_ricco = 16.0 * (float(adaptive_cfg.a_ricco_mult) if adaptive_cfg is not None else 1.0)
    base_jb = topo_jb
    base_a_ricco = topo_a_ricco
    bnd_2x = np.ascontiguousarray(
        cv2.resize(v4.boundary.astype(np.float32), (w2, h2), interpolation=cv2.INTER_LINEAR), dtype=np.float32
    )
    tx_2x = cv2.resize(v4.tx.astype(np.float32), (w2, h2), interpolation=cv2.INTER_LINEAR)
    ty_2x = cv2.resize(v4.ty.astype(np.float32), (w2, h2), interpolation=cv2.INTER_LINEAR)

    has_excl = (
        exclude_mask_2x is not None
        and exclude_mask_2x.shape == (h2, w2)
        and bool(np.any(exclude_mask_2x))
    )
    excl_m = exclude_mask_2x.astype(bool, copy=False) if has_excl else None
    sentinel_rgb: np.ndarray | None = None
    if has_excl and excl_m is not None:
        k3_ex = np.ones((3, 3), dtype=np.uint8)
        excl_in_rim = excl_m & (cv2.dilate((~excl_m).astype(np.uint8), k3_ex) > 0)
        excl_out_rim = (cv2.dilate(excl_m.astype(np.uint8), k3_ex) > 0) & (~excl_m)
        # Hard V5 perimeter wall right on the inside edge of `exclude_mask_2x` blocks any bleed between World 1 & World 2
        bnd_2x = bnd_2x.copy()
        bnd_2x[excl_m] = 0.0
        bnd_2x[excl_in_rim] = 1.0
        # Choose a bright cube-corner sentinel RGB maximally distant in Oklab from World-1 border pixels
        rim_ok = (
            srgb_to_toe_oklab(sr_2x[excl_out_rim].reshape(-1, 1, 3)).reshape(-1, 3)
            if excl_out_rim.any()
            else np.zeros((1, 3), dtype=np.float32)
        )
        bright_cands = np.array(
            [[0, 255, 0], [0, 255, 255], [255, 255, 0], [255, 0, 255], [120, 255, 180]],
            dtype=np.uint8,
        )
        cand_ok = srgb_to_toe_oklab(bright_cands.reshape(-1, 1, 3)).reshape(-1, 3)
        best_ci, best_d = 0, -1.0
        for ci in range(len(bright_cands)):
            d_ci = float(np.percentile(np.linalg.norm(rim_ok - cand_ok[ci : ci + 1], axis=1), 5))
            if d_ci > best_d:
                best_d, best_ci = d_ci, ci
        sentinel_rgb = bright_cands[best_ci]

    # 1. Pyramid boundary-blocked anisotropic gradient interior smoothing
    sr_base = _diffuse_gradient_interiors_2x(sr_2x, bnd_2x, n_iters_half=18, n_iters_1x=10, sigma_b=0.14, sigma_c=0.085)

    # 2. CNN Topological Line Skeleton Extraction (elevates lines, hairlines & outlines to First-Class Citizens!)
    skel_field = extract_cnn_line_skeleton_2x(v4, sr_base)
    if has_excl and excl_m is not None:
        skel_field.skel_2x = skel_field.skel_2x & (~excl_m)
        skel_field.stroke_body_2x = skel_field.stroke_body_2x & (~excl_m)
        skel_field.ic_2x = np.where(excl_m, np.float32(0.0), skel_field.ic_2x)
    ic_2x = skel_field.ic_2x

    # 3. Plateau-guarded bilinear AA/blur unmixing along smooth V5 normal (100% protects `skel_2x`)
    if unmix_iters > 0:
        sr_clean_real = np.ascontiguousarray(
            unmix_aa_edges_2x(
                sr_base, bnd_2x, tx_2x, ty_2x,
                ink_center_2x=ic_2x,
                skel_2x=skel_field.skel_2x,
                iters=unmix_iters,
            ),
            dtype=np.uint8,
        )
    else:
        sr_clean_real = np.ascontiguousarray(sr_base, dtype=np.uint8)

    if has_excl and excl_m is not None and sentinel_rgb is not None:
        sr_clean = sr_clean_real.copy()
        sr_clean[excl_m] = sentinel_rgb
    else:
        sr_clean = sr_clean_real

    # 4. Phase F1: V5-Wall-Blocked Atomic Faces with First-Class CNN Stroke Isolation ("先成面")
    plab_2x = srgb_to_toe_oklab(sr_clean)
    plab_w = np.ascontiguousarray(_weighted_oklab_image_f32(plab_2x, cw=2.4), dtype=np.float32)
    sr_srgb_2x = np.ascontiguousarray(sr_2x.astype(np.float32) * (1.0 / 255.0), dtype=np.float32)
    if has_excl and excl_m is not None and sentinel_rgb is not None:
        sr_srgb_2x = sr_srgb_2x.copy()
        sr_srgb_2x[excl_m] = sentinel_rgb.astype(np.float32) * (1.0 / 255.0)
    cur_fid, n_f = grow_atomic_faces_2x(
        plab_w, sr_srgb_2x, bnd_2x, ic_2x,
        skel_2x=skel_field.skel_2x,
        stroke_body_2x=skel_field.stroke_body_2x,
        tau_step=0.040, tau_diam=0.036, tau_ridge_diam=0.150,
    )

    # 5. Plan A Pass 1: First-Class Line + Bayesian S-CIELAB Mumford-Shah Active Merging (tier-invariant on strokes)
    cur_fid, n_f = mumford_shah_scielab_merge_2x(
        cur_fid, sr_clean, bnd_2x, n_f,
        ic_2x=ic_2x,
        skel_2x=skel_field.skel_2x,
        stroke_body_2x=skel_field.stroke_body_2x,
        jnd_base=base_jb,
        a_ricco=base_a_ricco,
        along_stroke_mult=1.0,
        y_flare=float(y_flare),
    )

    # 5b. Early Dark Glow Cloud Absorption BEFORE AA-sliver splitting so vivid colored rims
    # (e.g. green outline next to dark-green glow cloud) see true pure-black background instead
    # of appearing colinear between yellow fill and dark-green glow!
    jb = topo_jb
    glow_mult = float(adaptive_cfg.glow_de_mult) if adaptive_cfg is not None else 1.0
    glow_de_cap = (4.5 if jb < 2.4 else min(15.5, 13.5 + 0.8 * max(0.0, jb - 3.0))) * glow_mult
    glow_kw = (
        dict(
            max_cloud_L=float(adaptive_cfg.glow_max_L),
            max_cloud_rgb=float(adaptive_cfg.glow_max_rgb),
            max_cloud_area=int(adaptive_cfg.glow_max_area),
            valley_max_L=float(adaptive_cfg.glow_valley_L),
            valley_max_rgb=float(adaptive_cfg.glow_valley_rgb),
        )
        if adaptive_cfg is not None
        else {}
    )
    cur_fid, n_f = absorb_dark_glow_clouds_2x(
        cur_fid, n_f, sr_clean, bnd_2x, ic_2x, skel_field.skel_2x, skel_field.stroke_body_2x,
        max_glow_de=glow_de_cap,
        max_passes=3,
        y_flare=float(y_flare),
        **glow_kw,
    )

    # 6. Plan A Move 2: Optical Colinear AA-Sliver Split (100% First-Class CNN Stroke immunity)
    cur_fid, n_f = split_aa_slivers_energy_2x(
        cur_fid, n_f, sr_clean, bnd_2x,
        ic_2x=ic_2x,
        skel_2x=skel_field.skel_2x,
        stroke_body_2x=skel_field.stroke_body_2x,
        jnd_base=base_jb,
        y_flare=float(y_flare),
        max_passes=5,
    )

    # 7. Plan A Pass 2: Mumford-Shah Convergence on newly exposed neighbors
    cur_fid, n_f = mumford_shah_scielab_merge_2x(
        cur_fid, sr_clean, bnd_2x, n_f,
        ic_2x=ic_2x,
        skel_2x=skel_field.skel_2x,
        stroke_body_2x=skel_field.stroke_body_2x,
        jnd_base=base_jb,
        a_ricco=base_a_ricco,
        along_stroke_mult=1.0,
        y_flare=float(y_flare),
    )

    # 7b. CNN Boundary-Constrained Color Filter + Follow-Up Dark Glow Absorption + Band & Stroke Unification
    cur_fid, n_f = prune_cnn_boundary_slivers_2x(
        cur_fid, n_f, sr_clean, bnd_2x, ic_2x,
        max_passes=4,
        y_flare=float(y_flare),
    )
    cur_fid, n_f = absorb_dark_glow_clouds_2x(
        cur_fid, n_f, sr_clean, bnd_2x, ic_2x, skel_field.skel_2x, skel_field.stroke_body_2x,
        max_glow_de=glow_de_cap,
        max_passes=2,
        y_flare=float(y_flare),
        **glow_kw,
    )
    # Re-run AA sliver split on newly exposed dark-background edges after glow cloud removal
    cur_fid, n_f = split_aa_slivers_energy_2x(
        cur_fid, n_f, sr_clean, bnd_2x,
        ic_2x=ic_2x,
        skel_2x=skel_field.skel_2x,
        stroke_body_2x=skel_field.stroke_body_2x,
        jnd_base=base_jb,
        y_flare=float(y_flare),
        max_passes=2,
    )
    cur_fid, n_f = mumford_shah_scielab_merge_2x(
        cur_fid, sr_clean, bnd_2x, n_f,
        ic_2x=ic_2x,
        skel_2x=skel_field.skel_2x,
        stroke_body_2x=skel_field.stroke_body_2x,
        jnd_base=base_jb,
        a_ricco=base_a_ricco,
        along_stroke_mult=1.0,
        y_flare=float(y_flare),
    )
    # Tier-invariant stroke color simplification: ALWAYS runs at full `topo_jb` unification strength across
    # low/medium/high/ultra so thin lines keep the fewest, cleanest colors regardless of target_colors!
    band_mult = float(adaptive_cfg.band_de_mult) if adaptive_cfg is not None else 1.0
    stroke_mult = float(adaptive_cfg.stroke_de_mult) if adaptive_cfg is not None else 1.0
    band_de_cap = min(17.5, 16.0 + 1.0 * max(0.0, topo_jb - 3.0)) * band_mult
    cur_fid, n_f = merge_parallel_optical_split_bands_2x(
        cur_fid, n_f, sr_clean, bnd_2x, skel_field.stroke_body_2x,
        max_band_de=band_de_cap,
        max_hue_deg=32.0,
        max_band_r=2.3,
        max_band_area=2400,
        max_passes=2,
        y_flare=float(y_flare),
    )
    stroke_de_cap = min(18.0, max(14.5, 16.0 + 1.5 * max(0.0, topo_jb - 3.0))) * stroke_mult
    stroke_hue_cap = 22.0
    cur_fid, n_f = unify_same_stroke_colors_2x(
        cur_fid, n_f, sr_clean, bnd_2x, skel_field.skel_2x, skel_field.stroke_body_2x,
        max_stroke_de=stroke_de_cap,
        max_hue_deg=stroke_hue_cap,
        min_shared_flank_cov=0.58,
        max_frag_area=int(adaptive_cfg.stroke_max_frag_area) if adaptive_cfg is not None else 600,
        max_passes=2,
        y_flare=float(y_flare),
    )
    cur_fid, n_f = complete_stroke_and_rim_paths_2x(
        cur_fid, n_f, sr_clean, bnd_2x, ic_2x, skel_field.skel_2x,
        max_passes=3,
        max_sandwich_w=float(adaptive_cfg.sandwich_max_w) if adaptive_cfg is not None else 6.5,
        dist_dark_rim=float(adaptive_cfg.sandwich_dist_dark) if adaptive_cfg is not None else 3.6,
        interior_max_w=float(adaptive_cfg.sandwich_interior_max_w) if adaptive_cfg is not None else 18.0,
        y_flare=float(y_flare),
    )
    # Self-judging crosstalk stain cleanup + spiral bead-chain unification + co-linear stroke stitching
    cur_fid, n_f = clean_stroke_crosstalk_smudges_2x(
        cur_fid, n_f, sr_clean, bnd_2x, ic_2x, skel_field.skel_2x,
        max_passes=4,
        y_flare=float(y_flare),
    )
    cur_fid, n_f = unify_bleached_bead_chains_2x(
        cur_fid, n_f, sr_clean, bnd_2x, ic_2x, skel_field.skel_2x,
        max_passes=3,
        y_flare=float(y_flare),
    )
    cur_fid, n_f = unify_colinear_stroke_segments_2x(
        cur_fid, n_f, sr_clean, bnd_2x, ic_2x, skel_field.skel_2x,
        max_gap_px=3.5,
        y_flare=float(y_flare),
    )
    if topo_jb >= 2.4:
        cur_fid, n_f = flatten_soft_inner_glow_bands_2x(
            cur_fid, n_f, sr_clean, bnd_2x, ic_2x,
            skel_2x=skel_field.skel_2x,
            max_inner_de=min(17.5, 16.0 + 0.8 * max(0.0, topo_jb - 3.0)) * stroke_mult,
            max_inner_dl=13.5,
            min_outer_dl=22.0,
            y_flare=float(y_flare),
        )
        cur_fid, n_f = absorb_same_hue_shadow_terminator_rims_2x(
            cur_fid, n_f, sr_clean, bnd_2x,
            y_flare=float(y_flare),
        )
    # Unify wall-free low-span 2-3 piece cel-flat wobbles & small corner smudges (preserves multi-step gradients)
    cur_fid, n_f = flatten_low_span_soft_compartments_2x(
        cur_fid, n_f, sr_clean, bnd_2x, ic_2x,
        skel_2x=skel_field.skel_2x,
        jnd_base=base_jb,
        y_flare=float(y_flare),
    )
    # Post-unification AA-sliver sweep: cleans residual 2-flank AA rims exposed once strokes/rings unify
    cur_fid, n_f = split_aa_slivers_energy_2x(
        cur_fid, n_f, sr_clean, bnd_2x,
        ic_2x=ic_2x,
        skel_2x=skel_field.skel_2x,
        stroke_body_2x=skel_field.stroke_body_2x,
        jnd_base=base_jb,
        y_flare=float(y_flare),
        max_passes=2,
    )
    # Purify enclosed multi-piece dirty dot clusters (e.g. AA-fractured beauty marks) & absorb sub-pixel crumbs
    cur_fid, n_f = clean_micro_islands_and_specks_2x(
        cur_fid, n_f, sr_clean, bnd_2x,
        skel_2x=skel_field.skel_2x,
        jnd_base=base_jb,
        y_flare=float(y_flare),
    )
    # Tier-specific fill/gradient coarsening (`low` / `medium`): strictly locks all verified strokes so
    # lowering color count simplifies ONLY fills & gradients without ever degrading or recoloring thin lines!
    if eff_jb > base_jb + 0.05:
        cur_fid, n_f = merge_non_stroke_fills_2x(
            cur_fid, n_f, sr_clean, bnd_2x, ic_2x, skel_field.skel_2x, skel_field.stroke_body_2x,
            jnd_base=eff_jb,
            a_ricco=eff_a_ricco,
            y_flare=float(y_flare),
        )
    # Constant-width smooth rim bands around bright fills + short rim-gap bridging (geometry only)
    pre_fid, n_pre = cur_fid, n_f
    refine_halos = adaptive_cfg is not None and adaptive_cfg.refine_halos
    if adaptive_cfg is None or adaptive_cfg.rim_reg_enabled:
        rim_kw = (
            dict(
                sigma_w=float(adaptive_cfg.rim_sigma_w),
                fill_sigma=float(adaptive_cfg.rim_fill_sigma),
                outer_sigma=float(adaptive_cfg.rim_outer_sigma),
                max_gap_reach=float(adaptive_cfg.rim_max_gap_reach),
                refine_halos=refine_halos,
            )
            if adaptive_cfg is not None
            else {}
        )
        cur_fid, n_f, rim_parent = regularize_rim_bands_2x(cur_fid, n_f, sr_clean, return_parent=True, **rim_kw)
    else:
        rim_parent = np.arange(n_f, dtype=np.int64)
    # Guarantee local minimum stroke width (`>= 2 subpx` = `1.0 px` in SVG) before & after boundary smoothing
    # so verified thin strokes never collapse into hair-thin pinched necks or 0-width diagonal bowties.
    cur_fid, n_f, sw1_parent = enforce_min_stroke_width_2x(
        cur_fid, n_f, sr_clean, ic_2x, skel_field.skel_2x, return_parent=True,
    )
    rim_parent = rim_parent[sw1_parent]
    # Global soft-vote smoothing of every shared sub-pixel boundary (knobs / notches / wedges / stair bumps)
    sm_kw = (
        dict(
            sigma=float(adaptive_cfg.bnd_smooth_sigma),
            n_iters=int(adaptive_cfg.bnd_smooth_iters),
            protect_area=int(adaptive_cfg.bnd_protect_area),
        )
        if adaptive_cfg is not None
        else {}
    )
    cur_fid, n_f, sm_parent = smooth_label_boundaries_2x(
        cur_fid, n_f, skel_2x=skel_field.skel_2x, **sm_kw
    )
    rim_parent = rim_parent[sm_parent]
    cur_fid, n_f, sw2_parent = enforce_min_stroke_width_2x(
        cur_fid, n_f, sr_clean, ic_2x, skel_field.skel_2x, return_parent=True,
    )
    rim_parent = rim_parent[sw2_parent]

    # 8. Core-Eroded & Spine-Weighted Inverse-PSF Pure Color Reconstruction + O(P) Mesopic JND Palette Consolidation
    # Colours are solved on the pre-regularization faces (true pixels, never sentinel!) and inherited by regularized geometry
    debleed_s = float(adaptive_cfg.debleed_scale) if adaptive_cfg is not None else 1.0
    vivid_c_ratio = float(adaptive_cfg.vivid_chroma_ratio) if adaptive_cfg is not None else 0.72
    face_rgbs = solve_inverse_psf_colors_2x(
        pre_fid,
        n_pre,
        sr_base,
        sr_clean_real,
        skel_2x=skel_field.skel_2x,
        bnd_2x=bnd_2x,
        n_iters=5,
        debleed_scale=debleed_s,
    )[rim_parent]
    if refine_halos:
        cur_fid, face_rgbs = refine_rim_contacts_2x(
            cur_fid, sr_clean, face_rgbs, bnd_2x, float(adaptive_cfg.rim_max_gap_reach),
        )
        cur_fid, face_rgbs = stabilize_rim_chains_2x(
            cur_fid, sr_clean, face_rgbs, bnd_2x, float(adaptive_cfg.rim_max_gap_reach),
        )
        n_f = len(face_rgbs)

    exact_cap_w1 = exact_target_colors
    if has_excl and excl_m is not None and sentinel_rgb is not None:
        # Keep the exact `exclude_mask_2x` void footprint 100% invariant after rim/boundary smoothing!
        tot_f = np.bincount(cur_fid.ravel(), minlength=n_f)
        hit_f = np.bincount(cur_fid[excl_m].ravel(), minlength=n_f)
        is_excl_f = (tot_f > 0) & (hit_f > 0.5 * tot_f)
        leaked_out = (~excl_m) & is_excl_f[cur_fid]
        if leaked_out.any():
            valid_w1 = (~excl_m) & (~leaked_out)
            if valid_w1.any():
                _, nn_l = cv2.distanceTransformWithLabels(
                    (~valid_w1).astype(np.uint8), cv2.DIST_L2, 3, labelType=cv2.DIST_LABEL_PIXEL,
                )
                vy, vx = np.where(valid_w1)
                ly, lx = np.where(leaked_out)
                li = nn_l[ly, lx] - 1
                ok_l = (li >= 0) & (li < len(vy))
                cur_fid = cur_fid.copy()
                cur_fid[ly[ok_l], lx[ok_l]] = cur_fid[vy[li[ok_l]], vx[li[ok_l]]]
        excl_fid_id = len(face_rgbs)
        cur_fid = np.where(excl_m, excl_fid_id, cur_fid).astype(np.int32)
        face_rgbs = np.vstack([face_rgbs, sentinel_rgb.reshape(1, 3)]).astype(np.uint8)
        n_f = len(face_rgbs)
        if exact_target_colors is not None:
            exact_cap_w1 = int(exact_target_colors) + 1

    reg_2x, reg_pal, pal_rgbs, pal_labs = consolidate_palette_jnd(
        cur_fid,
        n_f,
        face_rgbs,
        bnd_2x=bnd_2x,
        pal_merge_jnd=eff_pal_jnd,
        target_colors=exact_cap_w1,
        vivid_chroma_ratio=vivid_c_ratio,
        y_flare=float(y_flare),
    )

    # 9. Per-Gradient-Domain Step Cap / Ultra Sub-Stratification (`低3 / 中5 / 高8 / 极致14`) + Final Palette Dedup
    n_pre_cap = len(pal_rgbs)
    reg_2x, reg_pal, pal_hexes = _enforce_gradient_step_cap_2x(
        reg_2x,
        reg_pal,
        pal_rgbs,
        pal_labs,
        sr_clean,
        bnd_2x,
        ic_2x=ic_2x,
        skel_2x=skel_field.skel_2x,
        stroke_body_2x=skel_field.stroke_body_2x,
        max_grad_steps=int(max_grad_steps),
        allow_subdivide=bool(subdivide_gradients),
        exact_target_colors=exact_cap_w1,
        jnd_base=eff_jb,
        pal_merge_jnd=eff_pal_jnd,
        a_ricco=eff_a_ricco,
        y_flare=float(y_flare),
    )
    over_color_cap = exact_cap_w1 is not None and len(pal_hexes) > int(exact_cap_w1)
    need_post_dedup = len(pal_hexes) > 1 and (
        over_color_cap or ((not subdivide_gradients) and len(pal_hexes) > n_pre_cap)
    )
    if need_post_dedup:
        cap_rgbs = np.array(
            [[int(hx[1:3], 16), int(hx[3:5], 16), int(hx[5:7], 16)] for hx in pal_hexes],
            dtype=np.uint8,
        )[reg_pal]
        reg_2x, reg_pal, fin_rgbs, _ = consolidate_palette_jnd(
            reg_2x,
            int(reg_2x.max()) + 1,
            cap_rgbs,
            bnd_2x=bnd_2x,
            pal_merge_jnd=eff_pal_jnd * 0.70,
            target_colors=exact_cap_w1,
            small_boost=0.40,
            disconnected_mult=1.0,
            enable_pass2=False,
            vivid_chroma_ratio=vivid_c_ratio,
            y_flare=float(y_flare),
        )
        pal_hexes = [f"#{int(r):02x}{int(g):02x}{int(b):02x}" for r, g, b in fin_rgbs.tolist()]
    if float(min_region_area_px) > 0.0 or int(min_region_area_2x) > 0:
        reg_2x, reg_pal, pal_hexes = absorb_small_regions_2x(
            reg_2x,
            reg_pal,
            pal_hexes,
            min_region_area_px=float(min_region_area_px),
            max_speck_area_2x=int(min_region_area_2x),
            skel_2x=skel_field.skel_2x,
            y_flare=float(y_flare),
        )
    locked_sent_pids: set[int] = set()
    if has_excl and sentinel_rgb is not None:
        sent_hx_b = f"#{int(sentinel_rgb[0]):02x}{int(sentinel_rgb[1]):02x}{int(sentinel_rgb[2]):02x}"
        locked_sent_pids = {i for i, hx in enumerate(pal_hexes) if hx.lower() == sent_hx_b.lower()}
    reg_2x, reg_pal, pal_hexes = absorb_gradient_edge_blisters_2x(
        reg_2x,
        reg_pal,
        pal_hexes,
        bnd_2x,
        skel_2x=skel_field.skel_2x,
        locked_pids=locked_sent_pids,
        y_flare=float(y_flare),
    )
    reg_2x, reg_pal, pal_hexes = calibrate_soft_gradient_domes_2x(
        reg_2x,
        reg_pal,
        pal_hexes,
        sr_base,
        bnd_2x,
        skel_2x=skel_field.skel_2x,
        y_flare=float(y_flare),
    )
    if has_excl and excl_m is not None and sentinel_rgb is not None:
        # Final post-step-cap invariance guard: guarantee 0 pixels outside `excl_m` ever inherit the
        # sentinel void color, and 100% of `excl_m` stays isolated in a dedicated sentinel region.
        sent_hex = f"#{int(sentinel_rgb[0]):02x}{int(sentinel_rgb[1]):02x}{int(sentinel_rgb[2]):02x}"
        sent_pids = {i for i, hx in enumerate(pal_hexes) if hx.lower() == sent_hex.lower()}
        if sent_pids:
            pix_is_sent = np.isin(reg_pal[reg_2x], list(sent_pids))
            leak_post = (~excl_m) & pix_is_sent
            if leak_post.any():
                valid_post = (~excl_m) & (~leak_post)
                if valid_post.any():
                    _, nn_p = cv2.distanceTransformWithLabels(
                        (~valid_post).astype(np.uint8), cv2.DIST_L2, 3, labelType=cv2.DIST_LABEL_PIXEL,
                    )
                    vy, vx = np.where(valid_post)
                    ly, lx = np.where(leak_post)
                    li = nn_p[ly, lx] - 1
                    ok_p = (li >= 0) & (li < len(vy))
                    reg_2x = reg_2x.copy()
                    reg_2x[ly[ok_p], lx[ok_p]] = reg_2x[vy[li[ok_p]], vx[li[ok_p]]]
    return reg_2x, reg_pal, pal_hexes, sr_clean_real

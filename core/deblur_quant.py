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
from .inverse_color import consolidate_palette_jnd, solve_inverse_psf_colors_2x
from .line_skeleton import extract_cnn_line_skeleton_2x
from .perceptual_merge import (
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
    mean_ic = (
        (np.bincount(reg_2x.ravel(), weights=ic_2x.ravel(), minlength=n_reg) / np.maximum(areas, 1))
        if ic_2x is not None
        else None
    )

    la = pal_plabs[reg_pal[ea]]
    lb = pal_plabs[reg_pal[eb]]
    de = np.sqrt((la[:, 0] - lb[:, 0]) ** 2 + 4.0 * ((la[:, 1] - lb[:, 1]) ** 2 + (la[:, 2] - lb[:, 2]) ** 2))

    # Build V4-interior smooth gradient domains via Union-Find over soft seams only (excluding V4 dark ridges)
    dom_par = list(range(n_reg))

    def _dfind(x: int) -> int:
        while dom_par[x] != x:
            dom_par[x] = dom_par[dom_par[x]]
            x = dom_par[x]
        return x

    soft_mask = (seam_b < 0.20) & (de < 0.22)
    if mean_ic is not None:
        soft_mask &= (mean_ic[ea] < 0.24) & (mean_ic[eb] < 0.24)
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
        for _, members in dom_members.items():
            tot_a = sum(int(areas[r]) for r in members)
            if tot_a < 4500 or len(members) >= max_grad_steps:
                continue
            dom_mask = np.isin(reg_2x, members)
            ys, xs = np.nonzero(dom_mask)
            if len(ys) < 4000:
                continue
            pix = sr_smooth_2x[ys, xs].astype(np.float64)
            cur_rgb_arr = np.asarray(pal_list, dtype=np.float64)[pal_grid_u[ys, xs]]
            if float(np.sqrt(np.mean((pix - cur_rgb_arr) ** 2))) < 2.6:
                continue
            mu = np.mean(pix, axis=0)
            dc = pix - mu[None, :]
            _, eigvecs = np.linalg.eigh((dc.T @ dc) / float(len(pix)))
            proj = (dc @ eigvecs[:, 2]).astype(np.float32)

            # Spatially smooth scalar projection strictly inside domain bbox via normalized Gaussian
            # convolution so pure flat-color gradient bands form silky contour ribbons (zero grain blotches!)
            y0, y1 = int(ys.min()), int(ys.max()) + 1
            x0, x1 = int(xs.min()), int(xs.max()) + 1
            m_loc = dom_mask[y0:y1, x0:x1].astype(np.float32)
            p_loc = np.zeros((y1 - y0, x1 - x0), dtype=np.float32)
            p_loc[ys - y0, xs - x0] = proj
            num_s = cv2.GaussianBlur(p_loc * m_loc, (0, 0), sigmaX=4.5, sigmaY=4.5, borderType=cv2.BORDER_REPLICATE)
            den_s = cv2.GaussianBlur(m_loc, (0, 0), sigmaX=4.5, sigmaY=4.5, borderType=cv2.BORDER_REPLICATE)
            proj_s = (num_s / np.maximum(den_s, 1e-6))[ys - y0, xs - x0]

            p_lo, p_hi = float(np.percentile(proj_s, 0.5)), float(np.percentile(proj_s, 99.5))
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
                m_c = np.clip(np.rint(np.mean(pix[bins == b_i], axis=0)), 0, 255).astype(np.uint8)
                bin_to_pid[b_i] = len(pal_list)
                pal_list.append((int(m_c[0]), int(m_c[1]), int(m_c[2])))
            pal_grid_u[ys, xs] = bin_to_pid[bins]
            changed_u = True

        if changed_u:
            cc_u = (sk_label(pal_grid_u + 1, connectivity=1) - 1).astype(np.int32)
            cc_u, n_u = mumford_shah_scielab_merge_2x(
                cc_u, sr_smooth_2x, bnd_2x, int(cc_u.max()) + 1,
                ic_2x=ic_2x,
                skel_2x=skel_2x,
                stroke_body_2x=stroke_body_2x,
                jnd_base=max(1.6, float(jnd_base) * 0.90),
                a_ricco=float(a_ricco),
                along_stroke_mult=1.0,
                y_flare=float(y_flare),
            )
            frgb_u = solve_inverse_psf_colors_2x(cc_u, n_u, sr_smooth_2x, sr_smooth_2x, n_iters=0)
            reg_2x, reg_pal, pal_rgbs_u, _ = consolidate_palette_jnd(
                cc_u, n_u, frgb_u, bnd_2x=bnd_2x, pal_merge_jnd=max(1.2, float(pal_merge_jnd) * 0.90), y_flare=float(y_flare),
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


def _absorb_degenerate_specks_2x(
    reg_2x: np.ndarray,
    reg_pal: np.ndarray,
    pal_hexes: list[str],
    *,
    max_speck_area_2x: int = 2,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Absorb 1-2 subpixel (<=0.5 px^2) orphan specks that otherwise collapse to zero-area SVG loops."""
    if max_speck_area_2x <= 0 or reg_2x.size == 0:
        return reg_2x, reg_pal, pal_hexes
    n_reg = int(reg_2x.max()) + 1
    if n_reg < 2:
        return reg_2x, reg_pal, pal_hexes
    areas = np.bincount(reg_2x.ravel(), minlength=n_reg)
    small_r = (areas > 0) & (areas <= int(max_speck_area_2x))
    if not bool(np.any(small_r)):
        return reg_2x, reg_pal, pal_hexes
    small_mask = small_r[reg_2x]
    good_mask = ~small_mask
    if not bool(np.any(good_mask)):
        return reg_2x, reg_pal, pal_hexes

    out = reg_2x.copy()
    # Strictly 4-connected neighbor absorption so no diagonal checkerboard pinches are ever created
    for _ in range(4):
        if not bool(np.any(small_mask)):
            break
        cand = np.full_like(out, -1)
        valid = ~small_mask
        for sy, sx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            src_y0, src_y1 = max(0, -sy), out.shape[0] - max(0, sy)
            dst_y0, dst_y1 = max(0, sy), out.shape[0] - max(0, -sy)
            src_x0, src_x1 = max(0, -sx), out.shape[1] - max(0, sx)
            dst_x0, dst_x1 = max(0, sx), out.shape[1] - max(0, -sx)
            take = (
                small_mask[dst_y0:dst_y1, dst_x0:dst_x1]
                & (cand[dst_y0:dst_y1, dst_x0:dst_x1] < 0)
                & valid[src_y0:src_y1, src_x0:src_x1]
            )
            cand[dst_y0:dst_y1, dst_x0:dst_x1][take] = out[src_y0:src_y1, src_x0:src_x1][take]
        filled = small_mask & (cand >= 0)
        if not bool(np.any(filled)):
            break
        out[filled] = cand[filled]
        small_mask[filled] = False
    if bool(np.any(small_mask)):
        _, idx_nn = ndi.distance_transform_edt(small_mask, return_indices=True)
        out[small_mask] = out[idx_nn[0][small_mask], idx_nn[1][small_mask]]

    # Re-index surviving regions and drop any now-unused palette entries
    uniq_r, inv_r = np.unique(out, return_inverse=True)
    new_reg = inv_r.reshape(reg_2x.shape).astype(np.int32)
    new_pal = reg_pal[uniq_r].astype(np.int32)
    used_p = np.unique(new_pal)
    remap = np.full(len(pal_hexes), -1, dtype=np.int32)
    new_hexes: list[str] = []
    for ni, op in enumerate(used_p.tolist()):
        remap[op] = ni
        new_hexes.append(pal_hexes[op])
    new_pal = remap[new_pal].astype(np.int32)
    return new_reg, new_pal, new_hexes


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
    min_region_area_2x: int = 2,
    adaptive_cfg=None,
) -> tuple[np.ndarray, np.ndarray, list[str], np.ndarray]:
    """Unified single-layer planar color partition at 2x resolution (V5 CNN Skeleton + Plan A S-CIELAB)."""
    del target_colors, rd_scale, min_pal_dist, csf_small_gain, span_mult
    h2, w2 = sr_2x.shape[:2]
    eff_jb = float(jnd_base) * (float(adaptive_cfg.jnd_base_mult) if adaptive_cfg is not None else 1.0)
    eff_pal_jnd = float(pal_merge_jnd) * (float(adaptive_cfg.pal_jnd_mult) if adaptive_cfg is not None else 1.0)
    eff_a_ricco = float(a_ricco) * (float(adaptive_cfg.a_ricco_mult) if adaptive_cfg is not None else 1.0)
    bnd_2x = np.ascontiguousarray(
        cv2.resize(v4.boundary.astype(np.float32), (w2, h2), interpolation=cv2.INTER_LINEAR), dtype=np.float32
    )
    tx_2x = cv2.resize(v4.tx.astype(np.float32), (w2, h2), interpolation=cv2.INTER_LINEAR)
    ty_2x = cv2.resize(v4.ty.astype(np.float32), (w2, h2), interpolation=cv2.INTER_LINEAR)

    # 1. Pyramid boundary-blocked anisotropic gradient interior smoothing
    sr_base = _diffuse_gradient_interiors_2x(sr_2x, bnd_2x, n_iters_half=18, n_iters_1x=10, sigma_b=0.14, sigma_c=0.085)

    # 2. CNN Topological Line Skeleton Extraction (elevates lines, hairlines & outlines to First-Class Citizens!)
    skel_field = extract_cnn_line_skeleton_2x(v4, sr_base)
    ic_2x = skel_field.ic_2x

    # 3. Plateau-guarded bilinear AA/blur unmixing along smooth V5 normal (100% protects `skel_2x`)
    if unmix_iters > 0:
        sr_clean = np.ascontiguousarray(
            unmix_aa_edges_2x(
                sr_base, bnd_2x, tx_2x, ty_2x,
                ink_center_2x=ic_2x,
                skel_2x=skel_field.skel_2x,
                iters=unmix_iters,
            ),
            dtype=np.uint8,
        )
    else:
        sr_clean = np.ascontiguousarray(sr_base, dtype=np.uint8)

    # 4. Phase F1: V5-Wall-Blocked Atomic Faces with First-Class CNN Stroke Isolation ("先成面")
    plab_2x = srgb_to_toe_oklab(sr_clean)
    plab_w = np.ascontiguousarray(_weighted_oklab_image_f32(plab_2x, cw=2.4), dtype=np.float32)
    sr_srgb_2x = np.ascontiguousarray(sr_2x.astype(np.float32) * (1.0 / 255.0), dtype=np.float32)
    cur_fid, n_f = grow_atomic_faces_2x(
        plab_w, sr_srgb_2x, bnd_2x, ic_2x,
        skel_2x=skel_field.skel_2x,
        stroke_body_2x=skel_field.stroke_body_2x,
        tau_step=0.040, tau_diam=0.036, tau_ridge_diam=0.150,
    )

    # 5. Plan A Pass 1: First-Class Line + Bayesian S-CIELAB Mumford-Shah Active Merging
    cur_fid, n_f = mumford_shah_scielab_merge_2x(
        cur_fid, sr_clean, bnd_2x, n_f,
        ic_2x=ic_2x,
        skel_2x=skel_field.skel_2x,
        stroke_body_2x=skel_field.stroke_body_2x,
        jnd_base=eff_jb,
        a_ricco=eff_a_ricco,
        along_stroke_mult=1.0,
        y_flare=float(y_flare),
    )

    # 5b. Early Dark Glow Cloud Absorption BEFORE AA-sliver splitting so vivid colored rims
    # (e.g. green outline next to dark-green glow cloud) see true pure-black background instead
    # of appearing colinear between yellow fill and dark-green glow!
    jb = eff_jb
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
        jnd_base=eff_jb,
        y_flare=float(y_flare),
        max_passes=5,
    )

    # 7. Plan A Pass 2: Mumford-Shah Convergence on newly exposed neighbors
    cur_fid, n_f = mumford_shah_scielab_merge_2x(
        cur_fid, sr_clean, bnd_2x, n_f,
        ic_2x=ic_2x,
        skel_2x=skel_field.skel_2x,
        stroke_body_2x=skel_field.stroke_body_2x,
        jnd_base=eff_jb,
        a_ricco=eff_a_ricco,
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
        jnd_base=eff_jb,
        y_flare=float(y_flare),
        max_passes=2,
    )
    cur_fid, n_f = mumford_shah_scielab_merge_2x(
        cur_fid, sr_clean, bnd_2x, n_f,
        ic_2x=ic_2x,
        skel_2x=skel_field.skel_2x,
        stroke_body_2x=skel_field.stroke_body_2x,
        jnd_base=eff_jb,
        a_ricco=eff_a_ricco,
        along_stroke_mult=1.0,
        y_flare=float(y_flare),
    )
    band_mult = float(adaptive_cfg.band_de_mult) if adaptive_cfg is not None else 1.0
    stroke_mult = float(adaptive_cfg.stroke_de_mult) if adaptive_cfg is not None else 1.0
    band_de_cap = (8.5 if jb < 2.4 else min(17.5, 16.0 + 1.0 * max(0.0, jb - 3.0))) * band_mult
    cur_fid, n_f = merge_parallel_optical_split_bands_2x(
        cur_fid, n_f, sr_clean, bnd_2x, skel_field.stroke_body_2x,
        max_band_de=band_de_cap,
        max_hue_deg=24.0 if jb < 2.4 else 32.0,
        max_band_r=2.3,
        max_band_area=2400,
        max_passes=2,
        y_flare=float(y_flare),
    )
    stroke_de_cap = min(18.0, max(12.0, 16.0 + 5.0 * min(0.0, jb - 3.0) + 1.5 * max(0.0, jb - 3.0))) * stroke_mult
    stroke_hue_cap = 18.0 if jb < 2.4 else 22.0
    cur_fid, n_f = unify_same_stroke_colors_2x(
        cur_fid, n_f, sr_clean, bnd_2x, skel_field.skel_2x, skel_field.stroke_body_2x,
        max_stroke_de=stroke_de_cap,
        max_hue_deg=stroke_hue_cap,
        min_shared_flank_cov=0.64 if jb < 2.4 else 0.58,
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
    if jb >= 2.4:
        cur_fid, n_f = flatten_soft_inner_glow_bands_2x(
            cur_fid, n_f, sr_clean, bnd_2x, ic_2x,
            skel_2x=skel_field.skel_2x,
            max_inner_de=min(17.5, 16.0 + 0.8 * max(0.0, jb - 3.0)) * stroke_mult,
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
        jnd_base=eff_jb,
        y_flare=float(y_flare),
    )
    # Post-unification AA-sliver sweep: cleans residual 2-flank AA rims exposed once strokes/rings unify
    cur_fid, n_f = split_aa_slivers_energy_2x(
        cur_fid, n_f, sr_clean, bnd_2x,
        ic_2x=ic_2x,
        skel_2x=skel_field.skel_2x,
        stroke_body_2x=skel_field.stroke_body_2x,
        jnd_base=eff_jb,
        y_flare=float(y_flare),
        max_passes=2,
    )
    # Purify enclosed multi-piece dirty dot clusters (e.g. AA-fractured beauty marks) & absorb sub-pixel crumbs
    cur_fid, n_f = clean_micro_islands_and_specks_2x(
        cur_fid, n_f, sr_clean, bnd_2x,
        skel_2x=skel_field.skel_2x,
        jnd_base=eff_jb,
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
    cur_fid, n_f, sm_parent = smooth_label_boundaries_2x(cur_fid, n_f, **sm_kw)
    rim_parent = rim_parent[sm_parent]

    # 8. Matrix-Free Inverse-PSF Pure Color Reconstruction + O(P) Mesopic Perceptual Palette Consolidation
    # Colours are solved on the pre-regularization faces (true pixels) and inherited by the regularized geometry
    debleed_s = float(adaptive_cfg.debleed_scale) if adaptive_cfg is not None else 1.0
    vivid_c_ratio = float(adaptive_cfg.vivid_chroma_ratio) if adaptive_cfg is not None else 0.72
    face_rgbs = solve_inverse_psf_colors_2x(
        pre_fid, n_pre, sr_base, sr_clean, skel_2x=None, n_iters=5, debleed_scale=debleed_s,
    )[rim_parent]
    if refine_halos:
        cur_fid, face_rgbs = refine_rim_contacts_2x(
            cur_fid, sr_clean, face_rgbs, bnd_2x, float(adaptive_cfg.rim_max_gap_reach),
        )
        cur_fid, face_rgbs = stabilize_rim_chains_2x(
            cur_fid, sr_clean, face_rgbs, bnd_2x, float(adaptive_cfg.rim_max_gap_reach),
        )
        n_f = len(face_rgbs)
    reg_2x, reg_pal, pal_rgbs, pal_labs = consolidate_palette_jnd(
        cur_fid,
        n_f,
        face_rgbs,
        bnd_2x=bnd_2x,
        pal_merge_jnd=eff_pal_jnd,
        target_colors=exact_target_colors,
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
        jnd_base=eff_jb,
        pal_merge_jnd=eff_pal_jnd,
        a_ricco=eff_a_ricco,
        y_flare=float(y_flare),
    )
    need_post_dedup = (not subdivide_gradients) and len(pal_hexes) > 1 and (
        len(pal_hexes) > n_pre_cap
        or (exact_target_colors is not None and len(pal_hexes) > int(exact_target_colors))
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
            target_colors=exact_target_colors,
            small_boost=0.40,
            disconnected_mult=1.0,
            enable_pass2=False,
            vivid_chroma_ratio=vivid_c_ratio,
            y_flare=float(y_flare),
        )
        pal_hexes = [f"#{int(r):02x}{int(g):02x}{int(b):02x}" for r, g, b in fin_rgbs.tolist()]
    if int(min_region_area_2x) > 0:
        reg_2x, reg_pal, pal_hexes = _absorb_degenerate_specks_2x(
            reg_2x, reg_pal, pal_hexes, max_speck_area_2x=int(min_region_area_2x),
        )
    return reg_2x, reg_pal, pal_hexes, sr_clean

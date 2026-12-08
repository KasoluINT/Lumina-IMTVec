"""Neural-guided monotonic AA/blur unmixing, uniform weak-area OKLab palette,
Potts MRF spatial regularization, and vectorized Rate-Distortion RAG merging
(unified single-layer planar segmentation, no separate ink layer)."""
from __future__ import annotations

import cv2
import numpy as np
from skimage.measure import label as sk_label

from .cavity_color import oklab_to_srgb_u8, srgb_to_oklab, srgb_to_toe_oklab


def _diffuse_level(
    img: np.ndarray,
    bnd: np.ndarray,
    *,
    n_iters: int,
    sigma_b: float,
    sigma_c: float,
) -> np.ndarray:
    """Conductance-weighted anisotropic diffusion strictly blocked by Stage 1 V4 boundary walls."""
    try:
        from .subpixel_accel_cpp import diffuse_level_cpp

        res_c = diffuse_level_cpp(img, bnd, n_iters=n_iters, sigma_b=sigma_b, sigma_c=sigma_c)
        if res_c is not None:
            return res_c
    except Exception:
        pass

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
    """Two-scale pyramid boundary-blocked anisotropic gradient diffusion.

    Coarse 0.5x pass (`max`-pooled V4 walls so thin lines NEVER leak!) gives ~12 px effective
    smoothing radius at 2x in ~0.03s -> erases JPEG 8x8 blocks & skin/satin mottling completely,
    making solid-fill gradient iso-contours clean and continuous without blurring ANY V4 edge!
    """
    h2, w2 = sr_2x.shape[:2]
    h1, w1 = max(4, h2 // 2), max(4, w2 // 2)
    img1 = cv2.resize(sr_2x, (w1, h1), interpolation=cv2.INTER_AREA).astype(np.float32) * (1.0 / 255.0)
    # Dilate boundary slightly before downsampling (max-pool) so NO thin 1-px edge leaks at 0.5x!
    k3 = np.ones((3, 3), dtype=np.uint8)
    bnd1 = cv2.resize(bnd_2x, (w1, h1), interpolation=cv2.INTER_AREA).astype(np.float32)
    bnd1_max = cv2.dilate(bnd1, k3)

    hh, wh = max(4, h1 // 2), max(4, w1 // 2)
    img_h = cv2.resize(img1, (wh, hh), interpolation=cv2.INTER_AREA)
    bnd_h = cv2.resize(bnd1_max, (wh, hh), interpolation=cv2.INTER_AREA)
    bnd_h = cv2.dilate(bnd_h, k3)

    # Coarse pyramid diffusion (wipes out 6-14 px mottled skin/blush ripples!)
    diff_h = _diffuse_level(img_h, bnd_h, n_iters=n_iters_half, sigma_b=sigma_b, sigma_c=sigma_c)
    up_h = cv2.resize(diff_h, (w1, h1), interpolation=cv2.INTER_CUBIC)
    # Blend coarse diffusion ONLY into strictly deep non-boundary interiors (`bnd1_max < 0.15`)
    w_deep = np.clip((0.15 - bnd1_max) / 0.10, 0.0, 1.0)[:, :, None]
    img1_seeded = w_deep * up_h + (1.0 - w_deep) * img1

    # Fine 1x boundary-blocked refinement
    diff_1x = _diffuse_level(img1_seeded, bnd1, n_iters=n_iters_1x, sigma_b=sigma_b, sigma_c=sigma_c)
    diff_2x = cv2.resize(diff_1x, (w2, h2), interpolation=cv2.INTER_CUBIC)
    diff_u8 = np.clip(np.rint(diff_2x * 255.0), 0, 255).astype(np.uint8)

    # Blend smoothly ONLY inside non-boundary interiors (`bnd_2x < 0.22`); keep raw crisp `sr_2x` on edges!
    w_smooth = np.clip((0.22 - bnd_2x) / 0.12, 0.0, 1.0)[:, :, None]
    out = w_smooth * diff_u8.astype(np.float32) + (1.0 - w_smooth) * sr_2x.astype(np.float32)
    return np.clip(np.rint(out), 0, 255).astype(np.uint8)


def unmix_aa_edges_2x(
    sr_2x: np.ndarray,
    bnd_2x: np.ndarray,
    tx_2x: np.ndarray,
    ty_2x: np.ndarray,
    *,
    ink_center_2x: np.ndarray | None = None,
    iters: int = 2,
) -> np.ndarray:
    """Non-shifting monotonic multi-scale colinear AA/blur unmixer along Stage 1 V4 normal.

    Phase A (wide Gaussian blur, steps 3.0 & 2.0 @ 2x):
      ONLY snaps where the 5-point profile `p(-s) -> p(-1) -> p(0) -> p(+1) -> p(+s)` is
      STRICTLY MONOTONIC & colinear (true wide blur ramp like sigma=1.8). Mathematically
      NEVER touches crisp 0.5-1.5 px thin lines, parallel bars, or small circles!
    Phase B (local 1-px AA ramp, step 1.5 @ 2x):
      Snaps colinear anti-aliasing pixels cleanly toward the closer endpoint anchored to
      the original source intensity (zero edge drift!).
    """
    h2, w2 = sr_2x.shape[:2]
    # Work in perceptual sRGB [0..1] where standard 2D rasterizers (Cairo/PIL/Skia/resvg)
    # blend 50% geometric coverage right at 0.50 (linear light shifts 50% to sRGB 187 -> thickens dark lines!)
    src_f = sr_2x.astype(np.float32) * (1.0 / 255.0)
    img = src_f.copy()

    tlen = np.hypot(tx_2x, ty_2x)
    valid_t = tlen > 1e-4
    nx = np.where(valid_t, -ty_2x / np.maximum(tlen, 1e-6), 0.0).astype(np.float32)
    ny = np.where(valid_t, tx_2x / np.maximum(tlen, 1e-6), 0.0).astype(np.float32)

    gray = 0.2126 * img[:, :, 0] + 0.7152 * img[:, :, 1] + 0.0722 * img[:, :, 2]
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    glen = np.hypot(gx, gy)
    use_g = (~valid_t) & (glen > 1e-4)
    nx = np.where(use_g, gx / np.maximum(glen, 1e-6), nx)
    ny = np.where(use_g, gy / np.maximum(glen, 1e-6), ny)

    yy, xx = np.mgrid[0:h2, 0:w2].astype(np.float32)
    edge_zone = (bnd_2x >= 0.18) | (glen >= 0.05)

    # Precompute +/- 1 px normal neighbors for strict monotonicity test
    iy_p1 = np.clip(np.rint(yy + ny).astype(np.intp), 0, h2 - 1)
    ix_p1 = np.clip(np.rint(xx + nx).astype(np.intp), 0, w2 - 1)
    iy_n1 = np.clip(np.rint(yy - ny).astype(np.intp), 0, h2 - 1)
    ix_n1 = np.clip(np.rint(xx - nx).astype(np.intp), 0, w2 - 1)

    # Phase A: Strict monotonic wide-blur unmixing (3.0 -> 2.0 px @ 2x, 1 pass each)
    for step_px in (3.0, 2.0):
        iy_p = np.clip(np.rint(yy + step_px * ny).astype(np.intp), 0, h2 - 1)
        ix_p = np.clip(np.rint(xx + step_px * nx).astype(np.intp), 0, w2 - 1)
        iy_n = np.clip(np.rint(yy - step_px * ny).astype(np.intp), 0, h2 - 1)
        ix_n = np.clip(np.rint(xx - step_px * nx).astype(np.intp), 0, w2 - 1)

        c_p = img[iy_p, ix_p]
        c_n = img[iy_n, ix_n]
        c_p1 = img[iy_p1, ix_p1]
        c_n1 = img[iy_n1, ix_n1]

        v = c_p - c_n
        v2 = np.sum(v * v, axis=2)
        has_span = edge_zone & (v2 >= 0.008)
        if not np.any(has_span):
            continue
        inv_v2 = 1.0 / np.maximum(v2, 1e-6)
        a0 = np.sum((img - c_n) * v, axis=2) * inv_v2
        ap1 = np.sum((c_p1 - c_n) * v, axis=2) * inv_v2
        an1 = np.sum((c_n1 - c_n) * v, axis=2) * inv_v2

        proj = c_n + np.clip(a0, 0.0, 1.0)[:, :, None] * v
        perp2 = np.sum((img - proj) ** 2, axis=2)

        # Strict monotonicity across 5 points + wide-ramp test (not already crisp within +-1 px!)
        is_wide_blur = (
            has_span
            & (an1 > 0.03)
            & (a0 > an1 + 0.03)
            & (ap1 > a0 + 0.03)
            & (ap1 < 0.97)
            & ((ap1 - an1) < 0.82)
            & (perp2 <= 0.06 * v2)
        )
        if np.any(is_wide_blur):
            snap_p = is_wide_blur & (a0 >= 0.50)
            snap_n = is_wide_blur & (a0 < 0.50)
            img = np.where(snap_p[:, :, None], c_p, np.where(snap_n[:, :, None], c_n, img))

    # Phase B: Local 1-px AA unmixing (`step = 1.5 @ 2x`, anchored to `src_lin` for zero drift)
    step_local = 1.5
    iy_p = np.clip(np.rint(yy + step_local * ny).astype(np.intp), 0, h2 - 1)
    ix_p = np.clip(np.rint(xx + step_local * nx).astype(np.intp), 0, w2 - 1)
    iy_n = np.clip(np.rint(yy - step_local * ny).astype(np.intp), 0, h2 - 1)
    ix_n = np.clip(np.rint(xx - step_local * nx).astype(np.intp), 0, w2 - 1)

    for _ in range(max(1, int(iters))):
        c_p = img[iy_p, ix_p]
        c_n = img[iy_n, ix_n]
        v = c_p - c_n
        v2 = np.sum(v * v, axis=2)
        has_span = edge_zone & (v2 >= 0.005)
        if not np.any(has_span):
            break
        inv_v2 = 1.0 / np.maximum(v2, 1e-6)
        alpha = np.sum((img - c_n) * v, axis=2) * inv_v2
        proj = c_n + np.clip(alpha, 0.0, 1.0)[:, :, None] * v
        perp2 = np.sum((img - proj) ** 2, axis=2)
        is_aa = has_span & (alpha > 0.05) & (alpha < 0.95) & (perp2 <= 0.06 * v2)
        if not np.any(is_aa):
            break
        # Anchor decision to original source sRGB so edge midpoint never drifts!
        alpha_src = np.sum((src_f - c_n) * v, axis=2) * inv_v2
        snap_p = is_aa & (alpha_src >= 0.50)
        snap_n = is_aa & (alpha_src < 0.50)
        img = np.where(snap_p[:, :, None], c_p, np.where(snap_n[:, :, None], c_n, img))

    # Restore strictly darker thin colored lineart ridges (e.g. 1-1.5 px pastel hair outlines)
    # that AA unmixing accidentally brightened/erased, without touching monotonic wide blur ramps!
    if ink_center_2x is not None:
        iy_p2 = np.clip(np.rint(yy + 2.0 * ny).astype(np.intp), 0, h2 - 1)
        ix_p2 = np.clip(np.rint(xx + 2.0 * nx).astype(np.intp), 0, w2 - 1)
        iy_n2 = np.clip(np.rint(yy - 2.0 * ny).astype(np.intp), 0, h2 - 1)
        ix_n2 = np.clip(np.rint(xx - 2.0 * nx).astype(np.intp), 0, w2 - 1)
        g_clean = 0.2126 * img[:, :, 0] + 0.7152 * img[:, :, 1] + 0.0722 * img[:, :, 2]
        g_nb_mean = 0.5 * (gray[iy_p2, ix_p2] + gray[iy_n2, ix_n2])
        is_erased_ridge = (
            (ink_center_2x >= 0.38)
            & (g_clean > gray + (7.0 / 255.0))
            & (gray < g_nb_mean - (4.5 / 255.0))
        )
        if np.any(is_erased_ridge):
            img = np.where(is_erased_ridge[:, :, None], src_f, img)

    return np.clip(np.rint(img * 255.0), 0, 255).astype(np.uint8)


def _weighted_oklab_coords(labs: np.ndarray, cw: float = 2.4) -> np.ndarray:
    """Weighted CIE-toe OKLab coordinates (NO singular sqrt(L) blowup near pure black!)."""
    out = np.empty_like(labs, dtype=np.float64)
    out[:, 0] = np.clip(labs[:, 0].astype(np.float64), 0.0, 1.0)
    out[:, 1] = labs[:, 1].astype(np.float64) * float(cw)
    out[:, 2] = labs[:, 2].astype(np.float64) * float(cw)
    return out


def _weighted_oklab_image_f32(lab_img: np.ndarray, cw: float = 2.4) -> np.ndarray:
    out = np.empty_like(lab_img, dtype=np.float32)
    out[:, :, 0] = np.clip(lab_img[:, :, 0], 0.0, 1.0)
    out[:, :, 1] = lab_img[:, :, 1] * float(cw)
    out[:, :, 2] = lab_img[:, :, 2] * float(cw)
    return out


def quantize_palette_weak_area_oklab(
    sr_u8_2x: np.ndarray,
    target_colors: int = 96,
    *,
    cw: float = 2.4,
    area_alpha: float = 0.32,
    pin_pure_black: bool = True,
    min_pal_dist: float = 0.015,
    min_dark_dist: float = 0.042,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Uniform weak-area-weighted CIE-toe OKLab palette with dual separation floors:
      - Strong dark floor (`min_dark_dist = 0.042` near `#000000`) -> all black outlines stay ONE continuous `#000000`
      - Fine midtone/highlight floor (`min_pal_dist = 0.015`) -> smooth skin/blush/satin gradients get rich, silky steps!
    """
    h2, w2 = sr_u8_2x.shape[:2]
    plab_2x = srgb_to_toe_oklab(sr_u8_2x)
    flat_p = plab_2x.reshape(-1, 3)
    flat_rgb = sr_u8_2x.reshape(-1, 3).astype(np.float64)

    q_l = np.clip(np.rint(flat_p[:, 0] * 96.0).astype(np.int32), 0, 96)
    q_a = np.clip(np.rint((flat_p[:, 1] + 0.45) * 120.0).astype(np.int32), 0, 108)
    q_b = np.clip(np.rint((flat_p[:, 2] + 0.45) * 120.0).astype(np.int32), 0, 108)
    keys = (q_l.astype(np.int64) << 16) | (q_a.astype(np.int64) << 8) | q_b.astype(np.int64)

    uniq_k, inv_bin, bin_cnt = np.unique(keys, return_inverse=True, return_counts=True)
    n_bins = len(uniq_k)
    bin_w = bin_cnt.astype(np.float64)
    bin_plabs = np.zeros((n_bins, 3), dtype=np.float64)
    bin_rgbs = np.zeros((n_bins, 3), dtype=np.float64)
    for ch in range(3):
        bin_plabs[:, ch] = np.bincount(inv_bin, weights=flat_p[:, ch].astype(np.float64), minlength=n_bins) / np.maximum(bin_w, 1.0)
        bin_rgbs[:, ch] = np.bincount(inv_bin, weights=flat_rgb[:, ch], minlength=n_bins) / np.maximum(bin_w, 1.0)

    cap = max(8, min(256, int(target_colors)))
    pts_w = _weighted_oklab_coords(bin_plabs, cw=cw)
    w_weak = np.power(np.maximum(bin_w, 1.0), float(area_alpha))
    # Per-bin separation floor: stricter near pure black (`L < 0.11`), fine for midtones/gradients!
    is_near_blk_bin = bin_plabs[:, 0] < 0.11
    bin_floor2 = np.where(is_near_blk_bin, float(min_dark_dist) ** 2, float(min_pal_dist) ** 2)

    selected: list[np.ndarray] = []
    selected_w: list[np.ndarray] = []
    pinned_count = 0

    if pin_pure_black and float(np.min(bin_plabs[:, 0])) < 0.08:
        blk = np.array([0.0, 0.0, 0.0], dtype=np.float64)
        selected.append(blk)
        selected_w.append(_weighted_oklab_coords(blk[None, :], cw=cw)[0])
        pinned_count = 1
        min_d2 = np.sum((pts_w - selected_w[0][None, :]) ** 2, axis=1)
    else:
        first_i = int(np.argmax(bin_w))
        selected.append(bin_plabs[first_i].copy())
        selected_w.append(pts_w[first_i].copy())
        min_d2 = np.sum((pts_w - selected_w[0][None, :]) ** 2, axis=1)

    used = np.zeros(n_bins, dtype=bool)
    while len(selected) < cap:
        elig = (~used) & (min_d2 >= bin_floor2)
        if not np.any(elig):
            break
        score = np.where(elig, np.sqrt(np.maximum(min_d2, 0.0)) * w_weak, -1.0)
        best_i = int(np.argmax(score))
        if score[best_i] <= 1e-7:
            break
        used[best_i] = True
        selected.append(bin_plabs[best_i].copy())
        sw = pts_w[best_i].copy()
        selected_w.append(sw)
        new_d2 = np.sum((pts_w - sw[None, :]) ** 2, axis=1)
        min_d2 = np.minimum(min_d2, new_d2)

    pal_arr = np.asarray(selected, dtype=np.float64)
    n_pal = len(pal_arr)

    def _assign_bins(p_arr: np.ndarray) -> np.ndarray:
        pw = _weighted_oklab_coords(p_arr, cw=cw)
        out_inv = np.empty(n_bins, dtype=np.int32)
        chunk = 512
        for s0 in range(0, n_bins, chunk):
            s1 = min(n_bins, s0 + chunk)
            diff = pts_w[s0:s1, None, :] - pw[None, :, :]
            out_inv[s0:s1] = np.argmin(np.sum(diff * diff, axis=2), axis=1).astype(np.int32)
        return out_inv

    bin_to_pal = _assign_bins(pal_arr)
    for _ in range(3):
        for k in range(pinned_count, n_pal):
            mk = bin_to_pal == k
            if np.any(mk):
                wk = bin_w[mk]
                pal_arr[k] = np.sum(bin_plabs[mk] * wk[:, None], axis=0) / float(np.sum(wk))
        bin_to_pal = _assign_bins(pal_arr)

    pal_area = np.bincount(bin_to_pal, weights=bin_w, minlength=n_pal)
    alive = pal_area > 0
    merge_thr2 = (0.85 * float(min_pal_dist)) ** 2
    dark_thr2 = float(min_dark_dist) ** 2
    pw_all = _weighted_oklab_coords(pal_arr, cw=cw)
    order_k = list(range(pinned_count)) + sorted(range(pinned_count, n_pal), key=lambda k: -pal_area[k])
    kept: list[int] = []
    for k in order_k:
        if not alive[k]:
            continue
        too_close = False
        for kk in kept:
            d2 = float(np.sum((pw_all[k] - pw_all[kk]) ** 2))
            thr_here = dark_thr2 if (kk < pinned_count and pal_arr[k, 0] < 0.11) else merge_thr2
            if d2 < thr_here:
                too_close = True
                break
        if not too_close:
            kept.append(k)

    pal_kept = pal_arr[kept]
    bin_to_final = _assign_bins(pal_kept)

    # Recompute exact mean RGB per kept palette cluster (keeping Pure Black exact `#000000`!)
    n_final = len(pal_kept)
    final_rgbs = np.zeros((n_final, 3), dtype=np.uint8)
    final_plabs = np.zeros((n_final, 3), dtype=np.float32)
    used_mask = np.zeros(n_final, dtype=bool)
    for k in range(n_final):
        mk = bin_to_final == k
        if not np.any(mk):
            continue
        used_mask[k] = True
        if k < pinned_count:
            final_rgbs[k] = np.array([0, 0, 0], dtype=np.uint8)
            final_plabs[k] = np.array([0.0, 0.0, 0.0], dtype=np.float32)
        else:
            wk = bin_w[mk]
            mrgb = np.sum(bin_rgbs[mk] * wk[:, None], axis=0) / float(np.sum(wk))
            final_rgbs[k] = np.clip(np.rint(mrgb), 0, 255).astype(np.uint8)
            final_plabs[k] = srgb_to_toe_oklab(final_rgbs[k])

    keep_idx = np.flatnonzero(used_mask)
    remap = np.full(n_final, -1, dtype=np.int32)
    remap[keep_idx] = np.arange(len(keep_idx), dtype=np.int32)
    bin_to_compact = remap[bin_to_final].astype(np.int32)
    pal_grid = bin_to_compact[inv_bin].reshape(h2, w2)
    return pal_grid, final_plabs[keep_idx], final_rgbs[keep_idx], plab_2x


def _collapse_colinear_aa_sandwiches_2x(
    pal_grid: np.ndarray,
    pal_lin: np.ndarray,
    sr_lin_2x: np.ndarray,
    *,
    ink_center_2x: np.ndarray | None = None,
    n_passes: int = 2,
) -> np.ndarray:
    """Strictly 1-px (horizontal, vertical, diagonal) colinear AA sandwich eliminator.

    Never uses span >= 2 so 1.0-px thin faint lines & parallel bars are 100% preserved.
    """
    grid = pal_grid.copy()
    h2, w2 = grid.shape

    def _pass_axis(g: np.ndarray, dy: int, dx: int) -> np.ndarray:
        out = g.copy()
        y0 = abs(dy)
        y1 = h2 - y0
        x0 = abs(dx)
        x1 = w2 - x0
        if y1 <= y0 or x1 <= x0:
            return out
        c_id = g[y0:y1, x0:x1]
        a_id = g[y0 - dy : y1 - dy, x0 - dx : x1 - dx]
        b_id = g[y0 + dy : y1 + dy, x0 + dx : x1 + dx]
        cand = (a_id != b_id) & (c_id != a_id) & (c_id != b_id)
        if not np.any(cand):
            return out
        cy, cx = np.nonzero(cand)
        ca = pal_lin[a_id[cy, cx]]
        cb = pal_lin[b_id[cy, cx]]
        cc = pal_lin[c_id[cy, cx]]
        v = cb - ca
        v2 = np.sum(v * v, axis=1)
        u = cc - ca
        alpha = np.sum(u * v, axis=1) / np.maximum(v2, 1e-6)
        proj = ca + np.clip(alpha, 0.0, 1.0)[:, None] * v
        perp2 = np.sum((cc - proj) ** 2, axis=1)
        is_aa = (v2 >= 0.010) & (alpha > 0.10) & (alpha < 0.90) & (perp2 <= 0.07 * v2)
        if ink_center_2x is not None:
            ic_c = ink_center_2x[y0:y1, x0:x1][cy, cx]
            ic_a = ink_center_2x[y0 - dy : y1 - dy, x0 - dx : x1 - dx][cy, cx]
            ic_b = ink_center_2x[y0 + dy : y1 + dy, x0 + dx : x1 + dx][cy, cx]
            is_aa &= ~((ic_c >= 0.30) & (ic_c >= np.maximum(ic_a, ic_b) - 0.02))
        if not np.any(is_aa):
            return out
        cy_a = cy[is_aa]
        cx_a = cx[is_aa]
        src_p = sr_lin_2x[y0 + cy_a, x0 + cx_a]
        da2 = np.sum((src_p - ca[is_aa]) ** 2, axis=1)
        db2 = np.sum((src_p - cb[is_aa]) ** 2, axis=1)
        pick = np.where(da2 <= db2, a_id[cy_a, cx_a], b_id[cy_a, cx_a])
        out[y0 + cy_a, x0 + cx_a] = pick
        return out

    for _ in range(n_passes):
        grid = _pass_axis(grid, 0, 1)
        grid = _pass_axis(grid, 1, 0)
        grid = _pass_axis(grid, 1, 1)
        grid = _pass_axis(grid, 1, -1)
    return grid


def _potts_mrf_refine_2x(
    pal_grid: np.ndarray,
    lab_2x: np.ndarray,
    pal_labs: np.ndarray,
    bnd_2x: np.ndarray,
    *,
    cw: float = 2.6,
    lam_flat: float = 0.0055,
    lam_edge: float = 0.0007,
    n_iters: int = 4,
) -> np.ndarray:
    """Fast vectorized red-black checkerboard Potts MRF spatial label smoother.

    Uses Stage 1 V4 `bnd_2x` to modulate smoothness:
      - Smooth interior/gradient regions (`bnd_2x < 0.22`) get `lam_flat` -> wipes out
        gradient dithering & salt-and-pepper noise cleanly.
      - Crisp neural boundaries (`bnd_2x >= 0.45`) get tiny `lam_edge` -> removes 1-px
        low-contrast zipper teeth while mathematically preserving 0.5-1.5 px thin lines,
        tiny pupils, and bright highlights.
    """
    h2, w2 = pal_grid.shape
    if h2 < 3 or w2 < 3:
        return pal_grid
    lab_w = _weighted_oklab_image_f32(lab_2x, cw=cw)
    pal_w = _weighted_oklab_coords(pal_labs, cw=cw).astype(np.float32)

    try:
        from .subpixel_accel_cpp import potts_mrf_refine_2x_cpp

        res_c = potts_mrf_refine_2x_cpp(
            pal_grid, lab_w, pal_w, bnd_2x, lam_flat=lam_flat, lam_edge=lam_edge, n_iters=n_iters,
        )
        if res_c is not None:
            return res_c
    except Exception:
        pass

    grid = pal_grid.copy()

    # Smooth boundary-modulated Potts weight per pixel (interior slice [1:-1, 1:-1])
    t_b = np.clip((bnd_2x[1:-1, 1:-1] - 0.22) / 0.23, 0.0, 1.0)
    lam = (lam_flat * (1.0 - t_b) + lam_edge * t_b).astype(np.float32)

    yy, xx = np.ogrid[1 : h2 - 1, 1 : w2 - 1]
    parity_masks = (((yy + xx) & 1) == 0, ((yy + xx) & 1) == 1)
    lw_mid = lab_w[1:-1, 1:-1]

    for _ in range(n_iters):
        for pmask in parity_masks:
            c0 = grid[1:-1, 1:-1]
            u = grid[:-2, 1:-1]
            d = grid[2:, 1:-1]
            lf = grid[1:-1, :-2]
            rt = grid[1:-1, 2:]

            # Only evaluate pixels that actually border at least one different label!
            active = pmask & ((c0 != u) | (c0 != d) | (c0 != lf) | (c0 != rt))
            if not np.any(active):
                continue
            ay, ax = np.nonzero(active)
            pix_w = lw_mid[ay, ax]          # (M, 3)
            lam_a = lam[ay, ax]             # (M,)
            n_u = u[ay, ax]
            n_d = d[ay, ax]
            n_l = lf[ay, ax]
            n_r = rt[ay, ax]
            cands = (c0[ay, ax], n_u, n_d, n_l, n_r)

            best_lbl = cands[0].copy()
            # Initial energy for current label
            diff0 = pix_w - pal_w[cands[0]]
            dis0 = (
                (n_u != cands[0]).astype(np.float32)
                + (n_d != cands[0]).astype(np.float32)
                + (n_l != cands[0]).astype(np.float32)
                + (n_r != cands[0]).astype(np.float32)
            )
            best_e = np.sum(diff0 * diff0, axis=1) + lam_a * dis0

            for cand in cands[1:]:
                diff = pix_w - pal_w[cand]
                dis = (
                    (n_u != cand).astype(np.float32)
                    + (n_d != cand).astype(np.float32)
                    + (n_l != cand).astype(np.float32)
                    + (n_r != cand).astype(np.float32)
                )
                e = np.sum(diff * diff, axis=1) + lam_a * dis
                better = e < best_e
                if np.any(better):
                    best_e = np.where(better, e, best_e)
                    best_lbl = np.where(better, cand, best_lbl)

            grid[ay + 1, ax + 1] = best_lbl
    return grid


def _rag_extract_edges(cc: np.ndarray, n_reg: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """100% vectorized Region-Adjacency Graph (RAG) edge list & per-region perimeter."""
    dh = cc[:-1, :] != cc[1:, :]
    ra_h, rb_h = cc[:-1, :][dh], cc[1:, :][dh]
    dv = cc[:, :-1] != cc[:, 1:]
    ra_v, rb_v = cc[:, :-1][dv], cc[:, 1:][dv]
    ra = np.concatenate([ra_h, ra_v]).astype(np.int64)
    rb = np.concatenate([rb_h, rb_v]).astype(np.int64)
    if len(ra) == 0:
        return (
            np.empty(0, dtype=np.int32),
            np.empty(0, dtype=np.int32),
            np.empty(0, dtype=np.int32),
            np.zeros(n_reg, dtype=np.int32),
        )
    lo = np.minimum(ra, rb)
    hi = np.maximum(ra, rb)
    keys = (lo << 32) | hi
    uk, w_cnt = np.unique(keys, return_counts=True)
    ea = (uk >> 32).astype(np.int32)
    eb = (uk & 0xFFFFFFFF).astype(np.int32)
    ew = w_cnt.astype(np.int32)
    perim = np.bincount(ea, weights=ew, minlength=n_reg).astype(np.int32)
    perim += np.bincount(eb, weights=ew, minlength=n_reg).astype(np.int32)
    return ea, eb, ew, perim


def _split_thin_colinear_slivers_rag(
    grid: np.ndarray,
    pal_lin: np.ndarray,
    sr_lin_2x: np.ndarray,
    *,
    ink_center_2x: np.ndarray | None = None,
    max_area: int = 320,
    max_thickness_ratio: float = 1.25,
) -> tuple[np.ndarray, bool]:
    """Vectorized RAG detection & linear-RGB splitting of thin colinear AA transition ribbons.

    Replaces slow per-component `cv2.dilate` / `distance_transform_edt` loops:
    `area / perim <= 1.25` identifies thin 1-2.5 px ribbons in O(1), and the RAG immediately
    supplies each region's top-2 bordering neighbors `(A, B)`.
    """
    cc = sk_label(grid + 1, connectivity=1) - 1
    n_reg = int(cc.max()) + 1
    if n_reg < 3:
        return grid, False

    areas = np.bincount(cc.ravel(), minlength=n_reg)
    reg_pal = np.zeros(n_reg, dtype=np.int32)
    reg_pal[cc.ravel()] = grid.ravel()

    ea, eb, ew, perim = _rag_extract_edges(cc, n_reg)
    if len(ea) == 0:
        return grid, False

    # Build top-2 neighbors (by shared perimeter) per region using vectorized directed edge sort
    src = np.concatenate([ea, eb])
    dst = np.concatenate([eb, ea])
    wgt = np.concatenate([ew, ew])
    # Lexicographical sort by (src asc, wgt desc)
    order = np.lexsort((-wgt, src))
    src_s = src[order]
    dst_s = dst[order]
    wgt_s = wgt[order]

    # Locate start index & neighbor count for each region
    deg = np.bincount(src_s, minlength=n_reg)
    starts = np.zeros(n_reg, dtype=np.int64)
    starts[1:] = np.cumsum(deg[:-1])

    cand_mask = (areas < max_area) & (deg >= 2) & (areas <= max_thickness_ratio * np.maximum(perim, 1))
    cand_r = np.flatnonzero(cand_mask)
    if len(cand_r) == 0:
        return grid, False

    s0 = starts[cand_r]
    nb1 = dst_s[s0]
    w1 = wgt_s[s0]
    nb2 = dst_s[s0 + 1]
    w2 = wgt_s[s0 + 1]

    # Top-2 neighbors must cover >= 68% of sliver perimeter and both be strictly larger than sliver
    ok_topo = (
        ((w1 + w2) >= 0.68 * np.maximum(perim[cand_r], 1))
        & (areas[nb1] > areas[cand_r])
        & (areas[nb2] > areas[cand_r])
    )
    if ink_center_2x is not None:
        mean_ic = np.bincount(cc.ravel(), weights=ink_center_2x.ravel(), minlength=n_reg) / np.maximum(areas, 1)
        is_line_spine = (mean_ic[cand_r] >= 0.36) & (mean_ic[cand_r] > np.maximum(mean_ic[nb1], mean_ic[nb2]) + 0.08)
        ok_topo &= ~is_line_spine
    if not np.any(ok_topo):
        return grid, False

    cand_r = cand_r[ok_topo]
    nb1 = nb1[ok_topo]
    nb2 = nb2[ok_topo]

    pid_c = reg_pal[cand_r]
    pid_a = reg_pal[nb1]
    pid_b = reg_pal[nb2]
    diff_ab = (pid_a != pid_b) & (pid_a != pid_c) & (pid_b != pid_c)
    if not np.any(diff_ab):
        return grid, False

    cand_r = cand_r[diff_ab]
    pid_c = pid_c[diff_ab]
    pid_a = pid_a[diff_ab]
    pid_b = pid_b[diff_ab]

    va = pal_lin[pid_a]
    vb = pal_lin[pid_b]
    vc = pal_lin[pid_c]
    v = vb - va
    v2 = np.sum(v * v, axis=1)
    alpha = np.sum((vc - va) * v, axis=1) / np.maximum(v2, 1e-6)
    proj = va + np.clip(alpha, 0.0, 1.0)[:, None] * v
    perp2 = np.sum((vc - proj) ** 2, axis=1)
    is_colin = (v2 >= 0.010) & (alpha > 0.12) & (alpha < 0.88) & (perp2 <= 0.09 * v2)
    if not np.any(is_colin):
        return grid, False

    sliver_r = cand_r[is_colin]
    sliver_pa = pid_a[is_colin]
    sliver_pb = pid_b[is_colin]

    # Vectorized split of ALL sliver pixels at once using original source linear RGB!
    lut_a = np.full(n_reg, -1, dtype=np.int32)
    lut_b = np.full(n_reg, -1, dtype=np.int32)
    lut_a[sliver_r] = sliver_pa
    lut_b[sliver_r] = sliver_pb

    pa_map = lut_a[cc]
    mask_px = pa_map >= 0
    if not np.any(mask_px):
        return grid, False

    out = grid.copy()
    py, px = np.nonzero(mask_px)
    pa_px = pa_map[py, px]
    pb_px = lut_b[cc[py, px]]
    src_px = sr_lin_2x[py, px]
    da2 = np.sum((src_px - pal_lin[pa_px]) ** 2, axis=1)
    db2 = np.sum((src_px - pal_lin[pb_px]) ** 2, axis=1)
    out[py, px] = np.where(da2 <= db2, pa_px, pb_px)
    return out, True


def _rate_distortion_rag_merge_2x(
    grid: np.ndarray,
    pal_labs: np.ndarray,
    bnd_2x: np.ndarray,
    *,
    ink_center_2x: np.ndarray | None = None,
    rd_scale: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Principled Rate-Distortion Region-Adjacency Graph (RAG) merging.

    Merges a small region `r` into its COLOR-CLOSEST touching larger neighbor `nb`
    when total perceptual distortion `area_r * dE^2` is below the neural-guided budget:
      - Flat/gradient interior (`mean_bnd < 0.30`): `rd_budget = 3.2 * rd_scale`
      - Crisp boundary zone (`mean_bnd >= 0.30`): `rd_budget = 1.15 * rd_scale`
      - Plus microscopic sub-pixel dust (`area <= 2 @ 2x`, i.e. <= 0.5 px^2 @ 1x)

    Mathematically protects:
      - r=0.8 px black dot on white (`area=8 @ 2x, dE=1.0 -> cost=8.0 >> 1.15`)
      - r=0.5 px black dot on white (`area=3.1 @ 2x, dE=1.0 -> cost=3.1 >> 1.15`)
      - tiny eye highlights (`area=10-20 @ 2x, dE=0.7 -> cost=5-10 >> 1.15`)
      - 0.5 px faint hairline (`area=120 @ 2x, dE=0.25 -> cost=7.5 >> 1.15`)
    While cleanly collapsing 90%+ of low-contrast gradient dither & diagonal AA crumbs!
    """
    cur_grid = grid.copy()
    for _ in range(4):
        cc = sk_label(cur_grid + 1, connectivity=1) - 1
        n_reg = int(cc.max()) + 1
        if n_reg < 2:
            break

        areas = np.bincount(cc.ravel(), minlength=n_reg)
        reg_pal = np.zeros(n_reg, dtype=np.int32)
        reg_pal[cc.ravel()] = cur_grid.ravel()
        mean_bnd = np.bincount(cc.ravel(), weights=bnd_2x.ravel(), minlength=n_reg) / np.maximum(areas, 1)
        mean_ic = (
            (np.bincount(cc.ravel(), weights=ink_center_2x.ravel(), minlength=n_reg) / np.maximum(areas, 1))
            if ink_center_2x is not None
            else None
        )

        ea, eb, ew, _ = _rag_extract_edges(cc, n_reg)
        if len(ea) == 0:
            break

        # Compute exact OKLab perceptual distance `dE` for every adjacent edge
        la = pal_labs[reg_pal[ea]]
        lb = pal_labs[reg_pal[eb]]
        dl = la[:, 0] - lb[:, 0]
        da = la[:, 1] - lb[:, 1]
        db = la[:, 2] - lb[:, 2]
        de2 = (dl * dl + 4.0 * (da * da + db * db)).astype(np.float32)

        # Build directed edges from smaller region -> larger (or equal) neighbor, sorted by `de2` asc!
        src = np.concatenate([ea, eb])
        dst = np.concatenate([eb, ea])
        d2_dir = np.concatenate([de2, de2])
        w_dir = np.concatenate([ew, ew])

        # Only consider merging into a neighbor at least as large (tie-break by higher ID to prevent 2-cycles)
        valid_dir = (areas[dst] > areas[src]) | ((areas[dst] == areas[src]) & (dst > src))
        src = src[valid_dir]
        dst = dst[valid_dir]
        d2_dir = d2_dir[valid_dir]
        w_dir = w_dir[valid_dir]
        if len(src) == 0:
            break

        # For each `src`, find its single best (lowest `d2_dir`, tie-break highest `w_dir`) neighbor!
        order = np.lexsort((-w_dir, d2_dir, src))
        src_s = src[order]
        dst_s = dst[order]
        d2_s = d2_dir[order]
        first = np.empty(len(src_s), dtype=bool)
        first[0] = True
        first[1:] = src_s[1:] != src_s[:-1]

        r_ids = src_s[first]
        nb_ids = dst_s[first]
        best_d2 = d2_s[first]
        a_r = areas[r_ids]
        b_r = mean_bnd[r_ids]

        rd_cost = a_r.astype(np.float32) * best_d2
        # Smooth adaptive RD budget based on neural boundary confidence
        t_b = np.clip((b_r - 0.18) / 0.22, 0.0, 1.0)
        budget = ((4.5 * (1.0 - t_b) + 1.15 * t_b) * float(rd_scale)).astype(np.float32)

        if mean_ic is not None:
            l_r = pal_labs[reg_pal[r_ids], 0]
            l_nb = pal_labs[reg_pal[nb_ids], 0]
            is_dark_line = (
                (mean_ic[r_ids] >= 0.36)
                & (mean_ic[r_ids] > mean_ic[nb_ids] + 0.10)
                & (l_r < l_nb - 0.020)
                & (a_r >= 10)
            )
            budget = np.where(is_dark_line, np.float32(0.20 * float(rd_scale)), budget)

        # Merge if within RD budget OR microscopic sub-pixel dust (`area <= 2 @ 2x`, i.e. <= 0.5 px^2 @ 1x)
        max_a_merge = np.where(b_r < 0.18, 650, 400)
        do_merge = (
            ((a_r < max_a_merge) & (rd_cost <= budget))
            | (a_r <= 2)
            | ((a_r <= 6) & (best_d2 < 0.25))  # <= 1.5 px^2 @ 1x with dE < 0.50
        )
        if not np.any(do_merge):
            break

        # Resolve transitive merge chains safely via parent array (no cycles since area strictly rises or id rises)
        parent = np.arange(n_reg, dtype=np.int32)
        m_r = r_ids[do_merge]
        m_nb = nb_ids[do_merge]
        parent[m_r] = m_nb
        # Path compression
        for _step in range(12):
            nxt = parent[parent]
            if np.array_equal(nxt, parent):
                break
            parent = nxt

        new_pal = reg_pal[parent]
        cur_grid = new_pal[cc]

    cc_final = sk_label(cur_grid + 1, connectivity=1) - 1
    n_reg = int(cc_final.max()) + 1
    reg_pal = np.zeros(n_reg, dtype=np.int32)
    reg_pal[cc_final.ravel()] = cur_grid.ravel()
    return cc_final.astype(np.int32), reg_pal


def _enforce_gradient_step_cap_2x(
    reg_2x: np.ndarray,
    reg_pal: np.ndarray,
    pal_rgbs: np.ndarray,
    pal_plabs: np.ndarray,
    sr_smooth_2x: np.ndarray,
    bnd_2x: np.ndarray,
    *,
    max_grad_steps: int = 8,
    allow_subdivide: bool = False,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Enforce per-gradient-domain maximum step count (`低=3阶 / 中=5阶 / 高=8阶 / 极致=14阶`).

    1. Groups regions into V4-interior smooth gradient domains (connected ONLY across soft seams
       where `seam_bnd < 0.20` and `dE < 0.22`; hard V4 linework & borders are NEVER crossed!).
    2. Down-cap (`low=3`, `medium=5`, `high=8`): if a gradient domain has more than `max_grad_steps`
       distinct color steps, greedily merges the lowest visual-distortion adjacent soft-seam pair
       until that domain has `<= max_grad_steps` clean, balanced steps.
    3. Up-stratify (`ultra=14`, `allow_subdivide=True`): for large smooth gradient domains whose
       solid RMSE > 2.5 RGB, smoothly sub-stratifies along the domain's 1st color-PCA axis into up
       to `max_grad_steps` silky local iso-bands (works on linear, curved, AND radial shading!).
    """
    n_reg = int(reg_2x.max()) + 1
    pal_list = [tuple(int(c) for c in row) for row in pal_rgbs.tolist()]
    if n_reg < 2 or max_grad_steps <= 0:
        hexes = [f"#{r:02x}{g:02x}{b:02x}" for r, g, b in pal_list]
        return reg_2x, reg_pal, hexes

    # Extract RAG with mean Stage 1 V4 boundary strength on every seam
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
        hexes = [f"#{r:02x}{g:02x}{b:02x}" for r, g, b in pal_list]
        return reg_2x, reg_pal, hexes

    lo = np.minimum(ra, rb)
    hi = np.maximum(ra, rb)
    keys = (lo << 32) | hi
    uk, inv, cnt = np.unique(keys, return_inverse=True, return_counts=True)
    bnd_sum = np.bincount(inv, weights=sb, minlength=len(uk))
    ea = (uk >> 32).astype(np.int32)
    eb = (uk & 0xFFFFFFFF).astype(np.int32)
    seam_b = (bnd_sum / np.maximum(cnt, 1)).astype(np.float32)

    la = pal_plabs[reg_pal[ea]]
    lb = pal_plabs[reg_pal[eb]]
    de = np.sqrt((la[:, 0] - lb[:, 0]) ** 2 + 4.0 * ((la[:, 1] - lb[:, 1]) ** 2 + (la[:, 2] - lb[:, 2]) ** 2))

    # Build V4-interior smooth gradient domains via Union-Find over soft seams only
    dom_par = list(range(n_reg))

    def _dfind(x: int) -> int:
        while dom_par[x] != x:
            dom_par[x] = dom_par[dom_par[x]]
            x = dom_par[x]
        return x

    soft_edges: list[tuple[int, int, float]] = []
    for a, b, s_ab, d_ab in zip(ea.tolist(), eb.tolist(), seam_b.tolist(), de.tolist()):
        if s_ab < 0.20 and d_ab < 0.22:
            soft_edges.append((a, b, float(d_ab)))
            ra_d, rb_d = _dfind(a), _dfind(b)
            if ra_d != rb_d:
                dom_par[rb_d] = ra_d

    areas = np.bincount(reg_2x.ravel(), minlength=n_reg).astype(np.int64)
    dom_members: dict[int, list[int]] = {}
    for r in range(n_reg):
        dom_members.setdefault(_dfind(r), []).append(r)

    dom_edges: dict[int, list[tuple[int, int]]] = {}
    for a, b, _ in soft_edges:
        dom_edges.setdefault(_dfind(a), []).append((a, b))

    # --- Case A: Down-Cap domains that exceed `max_grad_steps` distinct color steps ---
    # Work on per-region RGB sums so merged bands get exact weighted-mean colors!
    r_flat = reg_2x.ravel()
    rgb_f = sr_smooth_2x.reshape(-1, 3).astype(np.float64)
    reg_rgb_sum = np.zeros((n_reg, 3), dtype=np.float64)
    for c in range(3):
        reg_rgb_sum[:, c] = np.bincount(r_flat, weights=rgb_f[:, c], minlength=n_reg)

    cur_pal = reg_pal.copy()
    reg_par = list(range(n_reg))
    reg_area_cur = areas.copy()

    def _rfind(x: int) -> int:
        while reg_par[x] != x:
            reg_par[x] = reg_par[reg_par[x]]
            x = reg_par[x]
        return x

    any_capped = False
    for d_root, members in dom_members.items():
        if len(members) <= max_grad_steps:
            continue
        uniq_p = {int(cur_pal[r]) for r in members}
        if len(uniq_p) <= max_grad_steps:
            continue
        edges_d = dom_edges.get(d_root, [])
        if not edges_d:
            continue

        # Build live region color in weighted toe-OKLab & iteratively merge lowest-distortion soft pair
        # inside this domain until distinct step count <= `max_grad_steps`!
        live_plab: dict[int, np.ndarray] = {r: pal_plabs[int(cur_pal[r])].astype(np.float64) for r in members}
        live_rgb_s: dict[int, np.ndarray] = {r: reg_rgb_sum[r].copy() for r in members}
        live_a: dict[int, int] = {r: int(areas[r]) for r in members}

        while True:
            roots_now = {_rfind(r) for r in members}
            pals_now = {int(cur_pal[r]) for r in roots_now}
            if len(pals_now) <= max_grad_steps or len(roots_now) <= max_grad_steps:
                break
            best_cost = 1e30
            best_pair: tuple[int, int] | None = None
            for u, v in edges_d:
                ru, rv = _rfind(u), _rfind(v)
                if ru == rv:
                    continue
                pu, pv = live_plab[ru], live_plab[rv]
                dl = pu[0] - pv[0]
                da = pu[1] - pv[1]
                db = pu[2] - pv[2]
                d2 = dl * dl + 4.0 * (da * da + db * db)
                # Rate-distortion merge cost = harmonic area weight * dE^2
                au, av = live_a[ru], live_a[rv]
                cost = ((au * av) / max(float(au + av), 1.0)) * d2
                if cost < best_cost:
                    best_cost = cost
                    best_pair = (ru, rv)
            if best_pair is None:
                break
            ru, rv = best_pair
            if live_a[ru] < live_a[rv]:
                ru, rv = rv, ru
            reg_par[rv] = ru
            live_a[ru] += live_a[rv]
            live_rgb_s[ru] += live_rgb_s[rv]
            mean_u8 = np.clip(np.rint(live_rgb_s[ru] / max(live_a[ru], 1)), 0, 255).astype(np.uint8)
            live_plab[ru] = srgb_to_toe_oklab(mean_u8).astype(np.float64)
            any_capped = True

        # Assign refined exact mean colors for merged bands in this domain
        for root in {_rfind(r) for r in members}:
            if live_a[root] > int(areas[root]):
                mean_u8 = np.clip(np.rint(live_rgb_s[root] / max(live_a[root], 1)), 0, 255).astype(np.uint8)
                new_pid = len(pal_list)
                pal_list.append((int(mean_u8[0]), int(mean_u8[1]), int(mean_u8[2])))
                cur_pal[root] = new_pid

    if any_capped:
        lut = np.array([_rfind(r) for r in range(n_reg)], dtype=np.int32)
        pal_grid_new = cur_pal[lut[reg_2x]]
        reg_2x = sk_label(pal_grid_new + 1, connectivity=1) - 1
        n_reg = int(reg_2x.max()) + 1
        reg_pal = np.zeros(n_reg, dtype=np.int32)
        reg_pal[reg_2x.ravel()] = pal_grid_new.ravel()

    # --- Case B: Up-Stratify (`ultra` 14-step solid mode!) along 1st Color-PCA axis inside smooth domains ---
    if allow_subdivide and max_grad_steps >= 10:
        pal_grid_u = reg_pal[reg_2x].copy()
        changed_u = False
        # Re-check large domains that were NOT capped
        for d_root, members in dom_members.items():
            tot_a = sum(int(areas[r]) for r in members)
            if tot_a < 4500 or len(members) >= max_grad_steps:
                continue
            # Check pixel-level RMSE of current solid bands inside this smooth domain
            mem_mask = np.isin(reg_2x, members) if not any_capped else None
            if mem_mask is None:
                continue
            ys, xs = np.nonzero(mem_mask)
            if len(ys) < 4000:
                continue
            pix = sr_smooth_2x[ys, xs].astype(np.float64)
            # Compute current solid approximation RMSE
            cur_rgb_arr = np.asarray(pal_list, dtype=np.float64)[pal_grid_u[ys, xs]]
            cur_rmse = float(np.sqrt(np.mean((pix - cur_rgb_arr) ** 2)))
            if cur_rmse < 2.6:
                continue
            # 1D Color-PCA projection captures exact smooth iso-contours for linear, curved, AND radial shading!
            mu = np.mean(pix, axis=0)
            dc = pix - mu[None, :]
            cov = (dc.T @ dc) / float(len(pix))
            eigvals, eigvecs = np.linalg.eigh(cov)
            axis = eigvecs[:, 2]  # leading color variance direction
            proj = dc @ axis
            p_lo = float(np.percentile(proj, 0.5))
            p_hi = float(np.percentile(proj, 99.5))
            span = p_hi - p_lo
            if span < 12.0:
                continue
            k_target = min(int(max_grad_steps), max(len(members) + 3, int(round(span / 4.8))))
            if k_target <= len(members):
                continue
            # Assign uniform iso-steps along `proj` -> clean evenly-spaced artistic gradient bands!
            t_norm = np.clip((proj - p_lo) / span, 0.0, 0.9999)
            bins = np.floor(t_norm * k_target).astype(np.int32)
            base_pid = len(pal_list)
            valid_bins = np.unique(bins)
            bin_to_pid = np.zeros(k_target, dtype=np.int32)
            for b_i in valid_bins.tolist():
                mb = bins == b_i
                m_c = np.clip(np.rint(np.mean(pix[mb], axis=0)), 0, 255).astype(np.uint8)
                bin_to_pid[b_i] = len(pal_list)
                pal_list.append((int(m_c[0]), int(m_c[1]), int(m_c[2])))
            pal_grid_u[ys, xs] = bin_to_pid[bins]
            changed_u = True

        if changed_u:
            # Clean tiny 1-2 px artifacts inside subdivided domains via quick RD cleanup
            pal_arr_u = np.asarray(pal_list, dtype=np.uint8)
            plabs_u = srgb_to_toe_oklab(pal_arr_u)
            reg_2x, reg_pal = _rate_distortion_rag_merge_2x(pal_grid_u, plabs_u, bnd_2x, rd_scale=0.55)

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


def segment_unified_planar_2x(
    sr_2x: np.ndarray,
    v4,
    *,
    target_colors: int = 128,
    unmix_iters: int = 2,
    rd_scale: float = 1.0,
    min_pal_dist: float = 0.015,
    max_grad_steps: int = 8,
    subdivide_gradients: bool = False,
) -> tuple[np.ndarray, np.ndarray, list[str], np.ndarray]:
    """Unified single-layer planar color partition at 2x resolution:
      1. Interior-only gentle flat-zone bilateral denoise (`bnd_2x < 0.15`)
      2. Non-shifting monotonic multi-scale AA/blur unmixing along V4 normal
      3. Uniform weak-area-weighted OKLab palette (Pure Black pinned only)
      4. 1-px colinear AA-sandwich collapse + neural-guided Potts MRF smoothing
      5. Vectorized RAG thin colinear sliver split + Rate-Distortion region merge
    """
    h2, w2 = sr_2x.shape[:2]
    bnd_2x = cv2.resize(v4.boundary.astype(np.float32), (w2, h2), interpolation=cv2.INTER_LINEAR)
    ic_2x = (
        cv2.resize(v4.ink_center.astype(np.float32), (w2, h2), interpolation=cv2.INTER_LINEAR)
        if getattr(v4, "ink_center", None) is not None
        else None
    )
    tx_2x = cv2.resize(v4.tx.astype(np.float32), (w2, h2), interpolation=cv2.INTER_LINEAR)
    ty_2x = cv2.resize(v4.ty.astype(np.float32), (w2, h2), interpolation=cv2.INTER_LINEAR)

    # Two-scale pyramid boundary-blocked anisotropic gradient diffusion strictly inside V4 smooth interiors
    sr_base = _diffuse_gradient_interiors_2x(sr_2x, bnd_2x, n_iters_half=18, n_iters_1x=10, sigma_b=0.14, sigma_c=0.085)

    if unmix_iters > 0:
        sr_clean = unmix_aa_edges_2x(sr_base, bnd_2x, tx_2x, ty_2x, ink_center_2x=ic_2x, iters=unmix_iters)
    else:
        sr_clean = sr_base

    pal_grid, pal_labs, pal_rgbs, plab_2x = quantize_palette_weak_area_oklab(
        sr_clean,
        target_colors=target_colors,
        cw=2.4,
        area_alpha=0.32,
        pin_pure_black=True,
        min_pal_dist=float(min_pal_dist),
        min_dark_dist=0.042,
    )
    pal_srgb = pal_rgbs.astype(np.float32) * (1.0 / 255.0)
    sr_srgb_2x = sr_2x.astype(np.float32) * (1.0 / 255.0)

    # Step 4a: 1-px colinear AA-sandwich collapse (in sRGB [0..1] anchored to original sr_2x for zero width bias!)
    grid = _collapse_colinear_aa_sandwiches_2x(pal_grid, pal_srgb, sr_srgb_2x, n_passes=2)

    # Step 4b: Neural-guided Potts MRF spatial regularization (stronger in V4-free gradient zones -> clean continuous bands!)
    grid = _potts_mrf_refine_2x(
        grid, plab_2x, pal_labs, bnd_2x, cw=2.4, lam_flat=0.0075, lam_edge=0.0007, n_iters=4,
    )

    # Step 5a: Vectorized RAG thin colinear AA-sliver split (2 passes, protects V4 thin lineart spines!)
    for _ in range(2):
        grid, changed = _split_thin_colinear_slivers_rag(
            grid, pal_srgb, sr_srgb_2x, ink_center_2x=ic_2x, max_area=320, max_thickness_ratio=1.25,
        )
        if not changed:
            break

    # Step 5b: Principled Rate-Distortion RAG merge (protects low-contrast colored hairlines & micro-pupils!)
    reg_2x, reg_pal = _rate_distortion_rag_merge_2x(
        grid, pal_labs, bnd_2x, ink_center_2x=ic_2x, rd_scale=rd_scale,
    )

    # Step 6: Per-Gradient-Domain Step Cap / Ultra Sub-Stratification (`低3阶 / 中5阶 / 高8阶 / 极致14阶`)
    reg_2x, reg_pal, pal_hexes = _enforce_gradient_step_cap_2x(
        reg_2x,
        reg_pal,
        pal_rgbs,
        pal_labs,
        sr_clean,
        bnd_2x,
        max_grad_steps=int(max_grad_steps),
        allow_subdivide=bool(subdivide_gradients),
    )
    return reg_2x, reg_pal, pal_hexes, sr_clean

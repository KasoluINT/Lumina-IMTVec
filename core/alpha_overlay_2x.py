"""Generalized Native 2x Physical Alpha-Layer Decomposition for Translucent Overlays on Smooth Gradients.

Solves the fundamental entanglement where a low-contrast, semi-transparent graphic/silhouette motif
(e.g. palm silhouettes, watermarks, subtle textured emblems, fading shadows/highlights) sits over
a strong multi-tone smooth background gradient (`I(x, y) = G(x, y) - alpha(x, y) * dC(y)`):

  1. Color- & polarity-agnostic border-free cavity discovery (V5 boundary + Oklab gradient + thin-frame
     ribbon exclusion; works identically under arbitrary hue rotations, dark or bright frames).
  2. 1x gradient-free 3-channel Poisson jump extraction + automatic 3D color-shift axis & polarity
     detection (handles darker overlays, brighter highlights/watermarks, and pure-chroma shifts).
  3. Strict physical translucency & bimodal step verification gates so pure smooth gradients, anime
     blushes, cel shadows, and oil brushwork return 0 false triggers (bit-identical fallback).
  4. Native 2x Lanczos continuous subpixel alpha field + smooth 2D spatial fade envelope `E_2x(x, y)`:
     - Solid (`平涂渐变`) mode: decouples smooth Oklab gradient bands (on unobstructed `G_2x`) from
       razor-sharp 2x motif silhouettes, and terminates fading sub-visible zones cleanly & flush along
       the silky sweeping color-band curve (or parallel smooth `G_2x` iso-arc when coarse tiers lack
       a lower band). Single-layer, zero-overlap, Lumina Layer Studio native.
     - True SVG (`svg_gradient`) mode: emits unobstructed `<linearGradient>` (+ localized corner glow
       `<radialGradient>` if needed) + clipped native 2x subpixel motif `<path>` whose fill gradient
       feathers `stop-opacity` smoothly down to `0.00` along the auto-discovered 2D fade axis.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve
from skimage.measure import find_contours

from .cavity_color import srgb_to_toe_oklab
from .planar_graph import SharedChain
from .primitive_fit import _fmt, fit_shared_chain, primitives_to_svg_d


@dataclass
class AlphaOverlayCavity:
    """Verified border-free smooth-gradient cavity carrying a crisp semi-transparent motif layer."""

    cavity_id: int
    cm_1x: np.ndarray  # (H, W) bool mask in 1x coordinates
    bbox_1x: tuple[int, int, int, int]  # (y0, y1, x0, x1)
    G_2x: np.ndarray  # (bh2, bw2, 3) float32 unobstructed smooth background gradient
    alpha_clean_2x: np.ndarray  # (bh2, bw2) float32 continuous normalized [0..1] alpha field
    sdrop_sm_2x: np.ndarray  # (bh2, bw2) float32 signed per-channel RMS contrast in RGB units (>0 on motif)
    palm_2x_init: np.ndarray  # (bh2, bw2) bool fade-guarded motif mask at 2x
    m_2x: np.ndarray  # (bh2, bw2) bool cavity mask at 2x
    dc_row: np.ndarray  # (bh2, 3) float32 signed RGB shift `G - I_motif` per 2x row (can be positive OR negative!)
    E_2x: np.ndarray  # (bh2, bw2) float32 smooth 2D spatial visibility envelope (RGB units)
    has_fade: bool  # True when motif genuinely fades into an unobstructed smooth gradient zone


def _norm_blur_2d(arr: np.ndarray, mask_f: np.ndarray, sigma: float) -> np.ndarray:
    """Normalized masked Gaussian blur (zero boundary bleed outside `mask_f`)."""
    ksize = int(max(3, round(sigma * 4.0) | 1))
    den = cv2.GaussianBlur(mask_f, (ksize, ksize), sigma, borderType=cv2.BORDER_CONSTANT)
    num = cv2.GaussianBlur(arr * mask_f, (ksize, ksize), sigma, borderType=cv2.BORDER_CONSTANT)
    return num / np.maximum(den, 1e-6)


def _find_candidate_gradient_cavities_1x(
    rgb_1x: np.ndarray,
    v5_bnd_1x: np.ndarray,
    trans_1x: np.ndarray | None = None,
    *,
    return_barriers: bool = False,
    return_anchors: bool = False,
):
    """Color- & hue-agnostic discovery of broad smooth-gradient interior cavities.

    Uses ONLY geometry + V5 boundary + Oklab gradient magnitude:
      - Thin decorative border frames & text stroke outlines (any color/hue) are rejected geometrically
        via padded inscribed-radius slenderness & border-hugging flat-ribbon detection.
      - Flat solid regions (black/white backgrounds, flat text, cel fills) are rejected by the
        smooth-gradient Oklab variance floor (`oklab_std >= 4.0`).
    """
    H, W = rgb_1x.shape[:2]
    empty_bar = np.zeros((H, W), dtype=bool)
    if H < 64 or W < 64:
        if return_anchors:
            return [], empty_bar, empty_bar
        return ([], empty_bar) if return_barriers else []

    ok = srgb_to_toe_oklab(rgb_1x).astype(np.float32) * 100.0
    gx = cv2.Sobel(ok, cv2.CV_32F, 1, 0, ksize=3) * 0.25
    gy = cv2.Sobel(ok, cv2.CV_32F, 0, 1, ksize=3) * 0.25
    gmag = np.hypot(np.linalg.norm(gx, axis=2), np.linalg.norm(gy, axis=2))

    excl = np.zeros((H, W), dtype=bool)
    if trans_1x is not None and trans_1x.shape == (H, W):
        excl |= trans_1x

    # 1. Partition by strict V5 + Oklab jump walls to detect flat solid components & thin frame ribbons.
    wall_strict = (v5_bnd_1x >= 0.42) | (gmag >= 11.0) | excl
    n_cc, cc, stats, _ = cv2.connectedComponentsWithStats((~wall_strict).astype(np.uint8), connectivity=4)

    # Identify genuinely flat/solid barriers (solid background, solid text, solid outer borders) purely
    # by near-zero interior variance, AND thin elongated border-frame ribbons (any color or hue!) purely
    # by padded geometric inscribed-radius slenderness (padding prevents FLT_MAX on 1-2px full-bbox lines!).
    flat_solid = np.zeros((H, W), dtype=bool)
    thin_ribbon = np.zeros((H, W), dtype=bool)
    non_flat_pieces: list[tuple[int, int, tuple[int, int, int, int], float, float, float]] = []
    k3 = np.ones((3, 3), dtype=np.uint8)
    for cid in range(1, n_cc):
        area = int(stats[cid, cv2.CC_STAT_AREA])
        if area < 25:
            continue
        x0 = int(stats[cid, cv2.CC_STAT_LEFT])
        y0 = int(stats[cid, cv2.CC_STAT_TOP])
        bw = int(stats[cid, cv2.CC_STAT_WIDTH])
        bh = int(stats[cid, cv2.CC_STAT_HEIGHT])
        sub_m = (cc[y0 : y0 + bh, x0 : x0 + bw] == cid)
        sub_pad = np.pad(sub_m.astype(np.uint8), 1, mode="constant", constant_values=0)
        dt_sub = cv2.distanceTransform(sub_pad, cv2.DIST_L2, 5)[1:-1, 1:-1]
        max_rad = float(dt_sub.max())
        p90_rad = float(np.percentile(dt_sub[sub_m], 90))
        slenderness = float(area) / max(1.0, p90_rad * p90_rad)

        # Elongated border/outline frame ribbon (e.g. outer dark frame, inner colored frame, or broken
        # bottom frame strips — ANY hue! Compact interior leaf tips have slenderness < 30 and stay intact!)
        if (p90_rad <= 9.5 and slenderness >= 110.0 and area >= 600) or (
            p90_rad <= 4.0 and slenderness >= 55.0 and area >= 100
        ):
            thin_ribbon[y0 : y0 + bh, x0 : x0 + bw] |= sub_m
            continue

        # Large uniform flat solid fill (e.g. solid background, solid bold letters, solid border panels)
        if area >= 1500:
            er = cv2.erode(sub_m.astype(np.uint8), k3) > 0
            sample_m = er if int(er.sum()) >= 30 else sub_m
            ok_sub = ok[y0 : y0 + bh, x0 : x0 + bw][sample_m]
            std_ok = float(np.sqrt(np.sum(np.var(ok_sub, axis=0))))
            if std_ok < 1.35:
                flat_solid[y0 : y0 + bh, x0 : x0 + bw] |= sub_m
                continue
        non_flat_pieces.append((cid, area, (y0, y0 + bh, x0, x0 + bw), max_rad, p90_rad, slenderness))

    if not non_flat_pieces:
        bar0 = flat_solid | thin_ribbon | excl
        if return_anchors:
            return [], bar0, bar0
        return ([], bar0) if return_barriers else []

    # Pass 2: Strictly exclude border-hugging thin text strokes & small flat outline fragments
    # (e.g. 2-4px colored letter glow strokes or short dark line segments hugging `flat_solid | thin_ribbon`)
    # BEFORE building `interior_mask`, while keeping ALL genuine interior motif pockets intact!
    # Keep `barrier_init` (Pass-1 unbroken high-contrast core shapes & main outlines) as geometric anchor
    # for 0-MB parallel-offset outer-stroke completion across same-hue melted gradient corners!
    barrier_init = flat_solid | thin_ribbon | excl
    dist_init = cv2.distanceTransform((~barrier_init).astype(np.uint8), cv2.DIST_L2, 5)
    interior_mask = np.zeros((H, W), dtype=bool)
    has_broad_seed = False
    for cid, area, (y0, y1, x0, x1), max_rad, p90_rad, slenderness in non_flat_pieces:
        sub_m = (cc[y0:y1, x0:x1] == cid)
        if area < 600 and p90_rad <= 3.5:
            dbar_p90 = float(np.percentile(dist_init[y0:y1, x0:x1][sub_m], 90))
            std_ok = float(np.sqrt(np.sum(np.var(ok[y0:y1, x0:x1][sub_m], axis=0))))
            if (p90_rad <= 3.0 and dbar_p90 <= 5.8 and (slenderness >= 12.0 or std_ok < 2.0)) or (
                p90_rad <= 3.0 and dbar_p90 <= 8.5 and slenderness >= 22.0 and std_ok < 1.8
            ):
                thin_ribbon[y0:y1, x0:x1] |= sub_m
                continue
        interior_mask[y0:y1, x0:x1] |= sub_m
        if max_rad >= 12.0 and p90_rad >= 8.0 and area >= 500:
            has_broad_seed = True

    barrier_flat = flat_solid | thin_ribbon | excl
    if not has_broad_seed:
        if return_anchors:
            return [], barrier_flat, barrier_init
        return ([], barrier_flat) if return_barriers else []

    # 2. Geodesically recover internal low-contrast motif V5 strips & border-touching concave wedges
    #    (where V5 Stage-2 weak-line rescue spans 4-8px across faint edges with low Oklab gradient `gmag < 7.5`),
    #    strictly halted by:
    #      - a 1px safety moat around `barrier_flat` (flat solids + ALL thin frame/text stroke ribbons),
    #      - crisp color walls (`gmag >= 7.5`), AND
    #      - crisp V5 stroke outlines hugging `barrier_flat` (`dist_from_barrier <= 5.5px & v5 >= 0.42`)
    #        so existing clear letter outlines & borders are NEVER invaded!
    moat_flat = cv2.dilate(barrier_flat.astype(np.uint8), k3) > 0
    dist_from_barrier = cv2.distanceTransform((~barrier_flat).astype(np.uint8), cv2.DIST_L2, 5)
    solid_stroke_guard = (dist_from_barrier <= 5.5) & (v5_bnd_1x >= 0.42)
    allowed_geo = (~moat_flat) & (~thin_ribbon) & (~solid_stroke_guard) & (gmag < 7.5)
    closed = interior_mask & (~moat_flat) & (~thin_ribbon)
    for _ in range(6):
        step_g = (cv2.dilate(closed.astype(np.uint8), k3) > 0) & (~closed) & allowed_geo
        if not step_g.any():
            break
        closed |= step_g

    n2, cc2, st2, _ = cv2.connectedComponentsWithStats(closed.astype(np.uint8), connectivity=4)
    cavities: list[tuple[int, np.ndarray]] = []
    k7 = np.ones((7, 7), dtype=np.uint8)
    for cid in range(1, n2):
        area = int(st2[cid, cv2.CC_STAT_AREA])
        if area < 2800:
            continue
        cm = (cc2 == cid)
        # Require genuine broad interior (not a thin long ribbon)
        y0 = int(st2[cid, cv2.CC_STAT_TOP])
        x0 = int(st2[cid, cv2.CC_STAT_LEFT])
        bh = int(st2[cid, cv2.CC_STAT_HEIGHT])
        bw = int(st2[cid, cv2.CC_STAT_WIDTH])
        cm_pad = np.pad(cm[y0 : y0 + bh, x0 : x0 + bw].astype(np.uint8), 1, mode="constant", constant_values=0)
        dt_c = cv2.distanceTransform(cm_pad, cv2.DIST_L2, 5)[1:-1, 1:-1]
        if float(dt_c.max()) < 10.0:
            continue

        # Fill small internal holes completely enclosed inside `cm` (e.g. thick motif stems),
        # strictly excluding flat-solid text/cutouts and border-touching exterior.
        inv = (~cm).astype(np.uint8)
        nh, hc, hst, _ = cv2.connectedComponentsWithStats(inv, connectivity=4)
        for hid in range(1, nh):
            h_area = int(hst[hid, cv2.CC_STAT_AREA])
            if h_area >= 1500:
                continue
            hx0 = int(hst[hid, cv2.CC_STAT_LEFT])
            hy0 = int(hst[hid, cv2.CC_STAT_TOP])
            hbw = int(hst[hid, cv2.CC_STAT_WIDTH])
            hbh = int(hst[hid, cv2.CC_STAT_HEIGHT])
            if hx0 == 0 or hy0 == 0 or (hx0 + hbw) >= W or (hy0 + hbh) >= H:
                continue
            hm = (hc[hy0 : hy0 + hbh, hx0 : hx0 + hbw] == hid)
            if float(barrier_flat[hy0 : hy0 + hbh, hx0 : hx0 + hbw][hm].mean()) > 0.12:
                continue
            cm[hy0 : hy0 + hbh, hx0 : hx0 + hbw] |= hm

        er = cv2.erode(cm.astype(np.uint8), k7) > 0
        if int(er.sum()) < 1100:
            continue
        ok_er = ok[er]
        ok_std = float(np.sqrt(np.sum(np.var(ok_er, axis=0))))
        ok_span = float(np.linalg.norm(np.percentile(ok_er, 98, axis=0) - np.percentile(ok_er, 2, axis=0)))
        if ok_std >= 4.0 and ok_span >= 14.0:
            cavities.append((len(cavities) + 1, cm))

    if return_anchors:
        return cavities, barrier_flat, barrier_init
    return (cavities, barrier_flat) if return_barriers else cavities


def _fit_smooth_fade_envelope_2x(
    sdrop_sm_2x: np.ndarray,
    motif_2x: np.ndarray,
    m_2x: np.ndarray,
) -> tuple[np.ndarray, bool]:
    """Fit a smooth 2D spatial visibility envelope `E_2x(x, y)` (planar regression on interior core).

    Because `E_2x` is linear in `(x, y)`, it has zero quadratic overshoot/wiggle and smoothly tracks
    any spatial fade-out axis (e.g. fading into a bright sun glow or dark shadow corner).
    """
    bh2, bw2 = sdrop_sm_2x.shape
    k5 = np.ones((5, 5), dtype=np.uint8)
    core = (cv2.erode(motif_2x.astype(np.uint8), k5) > 0) & m_2x
    if int(core.sum()) < 200:
        core = motif_2x & m_2x
    if int(core.sum()) < 60:
        med_v = float(np.median(sdrop_sm_2x[core])) if core.any() else 12.0
        return np.full((bh2, bw2), med_v, dtype=np.float32), False

    ny = max(6, bh2 // 48)
    nx = max(4, bw2 // 48)
    pts_u: list[float] = []
    pts_v: list[float] = []
    pts_z: list[float] = []
    for iy in range(ny):
        ry0 = int(round(iy * bh2 / ny))
        ry1 = int(round((iy + 1) * bh2 / ny))
        for ix in range(nx):
            rx0 = int(round(ix * bw2 / nx))
            rx1 = int(round((ix + 1) * bw2 / nx))
            cm = core[ry0:ry1, rx0:rx1]
            if int(cm.sum()) >= 25:
                vals = sdrop_sm_2x[ry0:ry1, rx0:rx1][cm]
                z = float(np.percentile(vals, 80))
                cy_b, cx_b = np.where(cm)
                u = ((rx0 + float(np.mean(cx_b))) - bw2 * 0.5) / max(1.0, bw2 * 0.5)
                v = ((ry0 + float(np.mean(cy_b))) - bh2 * 0.5) / max(1.0, bh2 * 0.5)
                pts_u.append(u)
                pts_v.append(v)
                pts_z.append(z)

    if len(pts_z) < 6:
        return np.full((bh2, bw2), float(np.median(sdrop_sm_2x[core])), dtype=np.float32), False

    u = np.asarray(pts_u, dtype=np.float64)
    v = np.asarray(pts_v, dtype=np.float64)
    z = np.asarray(pts_z, dtype=np.float64)
    X = np.column_stack([np.ones_like(u), u, v])
    coef, _, _, _ = np.linalg.lstsq(X, z, rcond=None)

    yy, xx = np.mgrid[0:bh2, 0:bw2].astype(np.float64)
    ug = (xx - bw2 * 0.5) / max(1.0, bw2 * 0.5)
    vg = (yy - bh2 * 0.5) / max(1.0, bh2 * 0.5)
    E_2x = (coef[0] + coef[1] * ug + coef[2] * vg).astype(np.float32)

    p95_e = float(np.percentile(E_2x[m_2x], 95))
    p05_e = float(np.percentile(E_2x[m_2x], 5))
    # Scale-invariant fade check: strong plateau (>=10 RGB) that genuinely drops below 9.0 RGB (or <48% of peak)
    has_fade = (p95_e >= 10.0) and (p05_e <= 9.0 or p05_e <= 0.48 * p95_e)
    return E_2x, has_fade


def _clean_alpha_with_fade_guard(
    alpha_sm_2x: np.ndarray,
    sdrop_sm_2x: np.ndarray,
    m_2x: np.ndarray,
    level: float = 0.46,
    min_drop_rgb: float = 4.2,
    min_area_2x: int = 120,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Remove detached dust islands, dying fade crumbs, & edge-free polynomial-drift ghost hills."""
    raw_bin = (alpha_sm_2x >= level) & (sdrop_sm_2x >= min_drop_rgb) & m_2x
    n_cc, cc, stats, _ = cv2.connectedComponentsWithStats(raw_bin.astype(np.uint8), connectivity=8)
    keep_fg = np.zeros_like(raw_bin)
    dropped_fg = np.zeros_like(raw_bin)
    smooth_ghost = np.zeros_like(raw_bin)
    small_crisp_floor = max(40, min_area_2x // 3)

    # Measure local step-edge sharpness so edge-free background polynomial drift (e.g. an unobstructed
    # radial sun-glow corner where `G_2x` gently overshoots `sub_2x` with zero sharp boundary) is never
    # mistaken for a crisp semi-transparent graphic motif!
    k3 = np.ones((3, 3), dtype=np.uint8)
    m_in3 = cv2.erode(m_2x.astype(np.uint8), np.ones((7, 7), dtype=np.uint8)) > 0
    g_sd = np.hypot(
        cv2.Sobel(sdrop_sm_2x, cv2.CV_32F, 1, 0, ksize=3) * 0.25,
        cv2.Sobel(sdrop_sm_2x, cv2.CV_32F, 0, 1, ksize=3) * 0.25,
    )
    g_al = np.hypot(
        cv2.Sobel(alpha_sm_2x, cv2.CV_32F, 1, 0, ksize=3) * 0.25,
        cv2.Sobel(alpha_sm_2x, cv2.CV_32F, 0, 1, ksize=3) * 0.25,
    )

    for cid in range(1, n_cc):
        area = int(stats[cid, cv2.CC_STAT_AREA])
        cm = (cc == cid)
        p80_drop = float(np.percentile(sdrop_sm_2x[cm], 80))
        eb = ((cv2.dilate(cm.astype(np.uint8), k3) > 0) ^ (cv2.erode(cm.astype(np.uint8), k3) > 0)) & m_in3
        if int(eb.sum()) >= 30:
            al_p70 = float(np.percentile(g_al[eb], 70))
            sd_p70 = float(np.percentile(g_sd[eb], 70))
            if al_p70 < 0.11 and sd_p70 < 1.25:
                smooth_ghost |= cm
                dropped_fg |= cm
                continue
        if area >= min_area_2x and p80_drop >= 5.5:
            keep_fg |= cm
        elif area >= small_crisp_floor and p80_drop >= 9.0:
            keep_fg |= cm
        else:
            dropped_fg |= cm

    # Fill tiny interior pinholes (< 48 2x subpixels) not touching cavity border
    inv = (~keep_fg) & m_2x
    n_h, hc, hst, _ = cv2.connectedComponentsWithStats(inv.astype(np.uint8), connectivity=4)
    filled_holes = np.zeros_like(raw_bin)
    for hid in range(1, n_h):
        if int(hst[hid, cv2.CC_STAT_AREA]) < 48:
            hm = (hc == hid)
            if not ((cv2.dilate(hm.astype(np.uint8), k3) > 0) & (~m_2x)).any():
                keep_fg |= hm
                filled_holes |= hm

    clean_alpha = np.minimum(
        alpha_sm_2x,
        np.clip((sdrop_sm_2x - (min_drop_rgb - 2.0)) / 3.5, 0.0, 1.35),
    )
    if dropped_fg.any():
        k5 = np.ones((5, 5), dtype=np.uint8)
        drop_dil = (cv2.dilate(dropped_fg.astype(np.uint8), k5) > 0) & (~keep_fg)
        clean_alpha[drop_dil] = np.minimum(clean_alpha[drop_dil], 0.12)
    if smooth_ghost.any():
        ghost_dil = (cv2.dilate(smooth_ghost.astype(np.uint8), np.ones((11, 11), dtype=np.uint8)) > 0) & (~keep_fg)
        clean_alpha[ghost_dil] = 0.0
    if filled_holes.any():
        clean_alpha[filled_holes] = np.maximum(clean_alpha[filled_holes], 0.80)
    return keep_fg, clean_alpha, smooth_ghost


def _decompose_and_verify_cavity_2x(
    cid: int,
    rgb_1x: np.ndarray,
    rgb_clean_2x: np.ndarray,
    cm_1x: np.ndarray,
    min_region_area_px: float = 0.0,
    forced_luma_sign: float | None = None,
) -> AlphaOverlayCavity | None:
    """Polarity- & hue-agnostic 2x physical alpha-layer decomposition with strict zero-false-trigger gates.

    Returns `None` immediately whenever the cavity is a pure smooth gradient, soft anime blush/shading,
    or chaotic multi-color painting rather than a genuine semi-transparent graphic overlay.
    """
    H1, W1 = rgb_1x.shape[:2]
    ys, xs = np.where(cm_1x)
    # Pad bbox by 5px (10 subpx at 2x) so G_2x cleanly spans the 2-4 subpx rim snap up to border frames!
    y0, y1 = max(0, int(ys.min()) - 5), min(H1, int(ys.max()) + 6)
    x0, x1 = max(0, int(xs.min()) - 5), min(W1, int(xs.max()) + 6)
    sub1 = rgb_1x[y0:y1, x0:x1].astype(np.float32)
    m1 = cm_1x[y0:y1, x0:x1]
    h1, w1 = m1.shape

    k3 = np.ones((3, 3), dtype=np.uint8)
    k5 = np.ones((5, 5), dtype=np.uint8)
    m_core = cv2.erode(m1.astype(np.uint8), k5) > 0
    if int(m_core.sum()) < 500:
        m_core = cv2.erode(m1.astype(np.uint8), k3) > 0
    if int(m_core.sum()) < 300:
        return None

    # --- Stage 1: 1x Gradient-Free 3-Channel Poisson Jump Component M1 ---
    er1 = cv2.erode(m_core.astype(np.uint8), k3) > 0
    eh = m_core[:, :-1] & m_core[:, 1:]
    ev = m_core[:-1, :] & m_core[1:, :]
    idx = np.full((h1, w1), -1, dtype=np.int32)
    act = np.flatnonzero(m_core)
    N = len(act)
    idx.ravel()[act] = np.arange(N, dtype=np.int32)
    u_h, v_h = idx[:, :-1][eh], idx[:, 1:][eh]
    u_v, v_v = idx[:-1, :][ev], idx[1:, :][ev]
    if len(u_h) < 50 or len(u_v) < 50:
        return None

    rhs = np.zeros((N, 3), dtype=np.float64)
    jump_energy = 0.0
    for c in range(3):
        ch = sub1[:, :, c]
        gx = np.zeros((h1, w1), np.float32)
        gy = np.zeros((h1, w1), np.float32)
        gx[:, 1:-1] = 0.5 * (ch[:, 2:] - ch[:, :-2])
        gy[1:-1, :] = 0.5 * (ch[2:, :] - ch[:-2, :])
        gx[~er1] = 0.0
        gy[~er1] = 0.0
        wt = er1.astype(np.float32)
        for _ in range(3):
            ghx = _norm_blur_2d(gx, wt, 18.0)
            ghy = _norm_blur_2d(gy, wt, 18.0)
            wt = er1.astype(np.float32) / (1.0 + (np.hypot(gx - ghx, gy - ghy) / 1.2) ** 2)
        jx = np.zeros((h1, w1 - 1), np.float32)
        jy = np.zeros((h1 - 1, w1), np.float32)
        jx[eh] = (ch[:, 1:][eh] - ch[:, :-1][eh]) - 0.5 * (ghx[:, 1:][eh] + ghx[:, :-1][eh])
        jy[ev] = (ch[1:, :][ev] - ch[:-1, :][ev]) - 0.5 * (ghy[1:, :][ev] + ghy[:-1, :][ev])
        tau = 1.4
        sh_h = np.where(np.abs(jx) > tau, np.maximum(0.0, 1.0 - (tau / np.maximum(np.abs(jx), 1e-6)) ** 2), 0.0)
        sh_v = np.where(np.abs(jy) > tau, np.maximum(0.0, 1.0 - (tau / np.maximum(np.abs(jy), 1e-6)) ** 2), 0.0)
        jh_f = (jx * sh_h)[eh]
        jv_f = (jy * sh_v)[ev]
        jump_energy += float(np.mean(jh_f * jh_f) + np.mean(jv_f * jv_f))
        np.add.at(rhs[:, c], u_h, -jh_f)
        np.add.at(rhs[:, c], v_h, +jh_f)
        np.add.at(rhs[:, c], u_v, -jv_f)
        np.add.at(rhs[:, c], v_v, +jv_f)

    # FAST GATE #1: Pure smooth gradients / soft blushes / smooth radial shading have near-zero sharp jump energy!
    if jump_energy < 0.06:
        return None

    rows = np.concatenate([u_h, v_h, u_v, v_v, np.arange(N)])
    cols = np.concatenate([v_h, u_h, v_v, u_v, np.arange(N)])
    diag = np.full(N, 1e-5, dtype=np.float64)
    np.add.at(diag, u_h, 1.0)
    np.add.at(diag, v_h, 1.0)
    np.add.at(diag, u_v, 1.0)
    np.add.at(diag, v_v, 1.0)
    vals = np.concatenate([-np.ones(2 * len(u_h) + 2 * len(u_v)), diag])
    M_sol = spsolve(sparse.csc_matrix((vals, (rows, cols)), shape=(N, N)), rhs)
    M1 = np.zeros((h1, w1, 3), dtype=np.float32)
    M1[m_core] = M_sol.astype(np.float32)

    # --- Stage 2: Automatic 3D Overlay Axis & Polarity Discovery (Color- & Polarity-Agnostic!) ---
    M_pts = M1[m_core].astype(np.float64)
    M_med = np.median(M_pts, axis=0)
    M_ctr = M_pts - M_med[None, :]
    M_norm_p95 = float(np.percentile(np.linalg.norm(M_ctr, axis=1), 95))
    if M_norm_p95 < 4.5:
        return None

    # Dominant 3D RGB jump direction via SVD of centered Poisson field (exact invariance under hue rotation!)
    st_svd = max(1, len(M_ctr) // 12000)
    _, svals, vt = np.linalg.svd(M_ctr[::st_svd], full_matrices=False)
    # Require dominant primary axis (0.45 rejects isotropic 3D noise ~0.33 while allowing channel saturation
    # to gently rotate the shift vector from top-to-bottom of a vivid multi-hue sunset!)
    var_ratio_1 = float((svals[0] ** 2) / max(float(np.sum(svals ** 2)), 1e-9))
    if var_ratio_1 < 0.45:
        return None
    w_dir = vt[0].astype(np.float64)  # unit 3-vector in RGB

    # Orient `w_dir` & solve unobstructed background `G1` by evaluating BOTH polarities (+1 and -1)!
    # A Neumann Poisson field `M1` can drift across large cavities, so comparing a single global threshold
    # against `p10..p90` can invert reverse-polarity bright overlays. Testing both hypotheses (`high s1 = bg`
    # vs `low s1 = bg`) on the exact 1x polynomial sky fit takes ~4 ms and picks the physically exact
    # unobstructed background (lowest error on edge-free `calm_mask` + smallest overall 1x residual)!
    s1_raw = np.zeros((h1, w1), dtype=np.float32)
    s1_raw[m_core] = (M_ctr @ w_dir).astype(np.float32)
    p10_s, p90_s = float(np.percentile(s1_raw[m_core], 10)), float(np.percentile(s1_raw[m_core], 90))
    if (p90_s - p10_s) < 5.5:
        return None

    gs_x = cv2.Sobel(s1_raw, cv2.CV_32F, 1, 0, ksize=3) * 0.25
    gs_y = cv2.Sobel(s1_raw, cv2.CV_32F, 0, 1, ksize=3) * 0.25
    edge_act = _norm_blur_2d(np.hypot(gs_x, gs_y) * er1, er1.astype(np.float32), 10.0)
    calm_thr = float(np.percentile(edge_act[m_core], 22))
    calm_mask = m_core & (edge_act <= calm_thr)
    # Also compute drift-free local high-pass `s1_hp` to check which tail dominates open calm regions
    s1_hp = s1_raw - _norm_blur_2d(s1_raw, m_core.astype(np.float32), 24.0)

    yy1, xx1 = np.mgrid[0:h1, 0:w1].astype(np.float64)
    u_full = (xx1 - w1 * 0.5) / max(1.0, w1 * 0.5)
    v_full = (yy1 - h1 * 0.5) / max(1.0, h1 * 0.5)

    def _poly_basis(u: np.ndarray, v: np.ndarray) -> np.ndarray:
        cb = []
        for deg in range(5):
            for i in range(deg + 1):
                cb.append((u ** (deg - i)) * (v ** i))
        cb.extend([v ** 5, u * (v ** 4)])
        return np.column_stack(cb)

    X_all = _poly_basis(u_full.ravel(), v_full.ravel())
    n_strips = max(5, h1 // 24)
    perim_m = m_core & (~(cv2.erode(m_core.astype(np.uint8), np.ones((9, 9), dtype=np.uint8)) > 0))

    def _fit_polarity(sgn: float):
        w_try = w_dir * sgn
        s1_try = s1_raw * sgn
        sky_seed = np.zeros((h1, w1), dtype=bool)
        for bi in range(n_strips):
            by0 = int(round(bi * h1 / n_strips))
            by1 = int(round((bi + 1) * h1 / n_strips))
            bm = m_core[by0:by1, :]
            if int(bm.sum()) < 30:
                continue
            vals_b = s1_try[by0:by1, :][bm]
            thr_hi = float(np.percentile(vals_b, 88)) - 1.5
            sky_seed[by0:by1, :] = bm & (s1_try[by0:by1, :] >= thr_hi)
        sky_pure = cv2.erode(sky_seed.astype(np.uint8), k3) > 0
        if int(sky_pure.sum()) < 120:
            sky_pure = sky_seed
        if int(sky_pure.sum()) < 60:
            return None

        w_rms_try = (w_try * 0.62).astype(np.float32)
        cur_sky_try = sky_pure.copy()
        G1_try = np.zeros((h1, w1, 3), dtype=np.float32)
        for _ in range(4):
            sy, sx = np.where(cur_sky_try)
            if len(sy) < 40:
                break
            st = max(1, len(sy) // 15000)
            Xs = _poly_basis(u_full[sy[::st], sx[::st]], v_full[sy[::st], sx[::st]])
            Ys = sub1[sy[::st], sx[::st]].astype(np.float64)
            XtX = Xs.T @ Xs + 5e-2 * np.eye(Xs.shape[1])
            coef = np.linalg.solve(XtX, Xs.T @ Ys)
            G1_try = np.clip((X_all @ coef).reshape(h1, w1, 3), 0.0, 255.0).astype(np.float32)
            drop1 = np.tensordot(G1_try - sub1, w_rms_try, axes=([2], [0]))
            cur_sky_try = m_core & (drop1 <= 2.2) & (drop1 >= -6.0)
            cur_sky_try = cv2.erode(cur_sky_try.astype(np.uint8), k3) > 0
            if int(cur_sky_try.sum()) < 150:
                cur_sky_try = sky_pure

        # Evaluate physical unobstructed-background fit quality (open calm region + perimeter + sky RMSE + sky radius)
        sky_frac_try = float(cur_sky_try.sum()) / max(1, int(m_core.sum()))
        if sky_frac_try < 0.10:
            return None
        calm_err = float(np.sqrt(np.mean(np.sum((sub1[calm_mask] - G1_try[calm_mask]) ** 2, axis=1)))) if calm_mask.any() else 99.0
        perim_err = float(np.sqrt(np.mean(np.sum((sub1[perim_m] - G1_try[perim_m]) ** 2, axis=1)))) if int(perim_m.sum()) >= 40 else calm_err
        sky_err = float(np.sqrt(np.mean(np.sum((sub1[cur_sky_try] - G1_try[cur_sky_try]) ** 2, axis=1))))
        drop_all = np.tensordot(G1_try - sub1, w_rms_try, axes=([2], [0]))
        mot_m = m_core & (drop_all >= 4.5)
        sky_m = m_core & (~mot_m)
        sky_rad = float(cv2.distanceTransform(sky_m.astype(np.uint8), cv2.DIST_L2, 5).max()) if sky_m.any() else 0.0
        mot_rad = float(cv2.distanceTransform(mot_m.astype(np.uint8), cv2.DIST_L2, 5).max()) if mot_m.any() else 0.0
        rad_bonus = 4.0 * ((sky_rad - mot_rad) / max(sky_rad + mot_rad, 1.0))
        # Physical topology cue: an inverted polarity turns narrow background gaps between dense fronds
        # into dozens of tiny disconnected sliver dots, whereas a true motif stays connected!
        n_m_cc, _, m_st, _ = cv2.connectedComponentsWithStats(mot_m.astype(np.uint8), connectivity=8)
        n_slivers = 0
        for mid_c in range(1, n_m_cc):
            ma = int(m_st[mid_c, cv2.CC_STAT_AREA])
            if 10 <= ma < 260:
                n_slivers += 1
        score = 0.8 * calm_err + 0.5 * perim_err + 1.5 * sky_err + 0.45 * float(n_slivers) - rad_bonus
        return (score, w_try, w_rms_try, cur_sky_try, G1_try, sky_frac_try)

    cand_pos = _fit_polarity(+1.0)
    cand_neg = _fit_polarity(-1.0)
    if cand_pos is None and cand_neg is None:
        return None
    chosen = None
    if forced_luma_sign is not None:
        for cand in (cand_pos, cand_neg):
            if cand is not None and float(np.sum(cand[1])) * forced_luma_sign > 0.0:
                chosen = cand
                break
    if chosen is None:
        if cand_pos is not None and (cand_neg is None or cand_pos[0] <= cand_neg[0]):
            chosen = cand_pos
        else:
            chosen = cand_neg
    _, w_dir, w_rms, cur_sky, G1, sky_frac = chosen

    sky_res = (sub1 - G1) * cur_sky[:, :, None]
    for c in range(3):
        G1[:, :, c] = np.clip(G1[:, :, c] + _norm_blur_2d(sky_res[:, :, c], cur_sky.astype(np.float32), 40.0), 0.0, 255.0)

    # STRICT VERIFICATION GATE #2: Unobstructed background MUST genuinely fit smoothly!
    if sky_frac < 0.10:
        return None
    sky_err_vec = sub1[cur_sky] - G1[cur_sky]
    sky_rmse = float(np.sqrt(np.mean(np.sum(sky_err_vec ** 2, axis=1))))
    if sky_rmse > 7.5:
        return None

    # --- Stage 4: Native 2x Subpixel Continuous Contrast & Alpha Field ---
    sub_2x = rgb_clean_2x[y0 * 2 : y1 * 2, x0 * 2 : x1 * 2]
    bh2, bw2 = sub_2x.shape[:2]
    G_2x = cv2.resize(G1, (bw2, bh2), interpolation=cv2.INTER_CUBIC)
    # Smooth native 2x bilinear upsampling eliminates 2x2 nearest-neighbor staircase teeth along diagonal borders!
    m_2x = cv2.resize(m1.astype(np.float32), (bw2, bh2), interpolation=cv2.INTER_LINEAR) >= 0.5

    D_2x = G_2x - sub_2x
    # Refine 3D projection vector `w_proj` directly from actual 1x motif contrast `G1 - sub1`
    # (captures exact hue/polarity including channel saturation at top/bottom!).
    drop1_init = np.tensordot(G1 - sub1, w_rms, axes=([2], [0]))
    motif_1x_init = m_core & (drop1_init >= 5.0)
    if int(motif_1x_init.sum()) < 80:
        return None

    # Row-wise adaptive unit direction `u_dir(y)` so channel saturation (e.g. R=255 in coral) never loses SNR!
    D1 = G1 - sub1
    n_y1 = max(5, h1 // 30)
    y1_pts: list[float] = []
    u1_pts: list[np.ndarray] = []
    for yi in range(n_y1):
        ry0 = int(round(yi * h1 / n_y1))
        ry1 = int(round((yi + 1) * h1 / n_y1))
        pm = motif_1x_init[ry0:ry1, :]
        if int(pm.sum()) >= 25:
            dv = np.median(D1[ry0:ry1, :][pm], axis=0).astype(np.float64)
            dn = float(np.linalg.norm(dv))
            if dn >= 6.0 and float(np.dot(dv, w_dir)) > 0.0:
                y1_pts.append((0.5 * (ry0 + ry1)) * 2.0)
                u1_pts.append(dv / dn)

    if len(y1_pts) >= 2:
        u1_arr = np.asarray(u1_pts, dtype=np.float64)
        u_row = np.zeros((bh2, 3), dtype=np.float64)
        ys_2 = np.arange(bh2, dtype=np.float64)
        for c in range(3):
            u_row[:, c] = np.poly1d(np.polyfit(y1_pts, u1_arr[:, c], 1))(ys_2)
        unorm = np.maximum(np.linalg.norm(u_row, axis=1, keepdims=True), 1e-6)
        u_row = (u_row / unorm) * 0.62  # exact 3D rotation-invariant per-channel contrast scale
    else:
        u_row = np.tile(w_rms[None, :], (bh2, 1)).astype(np.float64)

    u_row_f = u_row.astype(np.float32)
    sdrop_2x = np.sum(D_2x * u_row_f[:, None, :], axis=2) * m_2x

    cur_sky_2x = cv2.resize(cur_sky.astype(np.uint8), (bw2, bh2), interpolation=cv2.INTER_NEAREST) > 0
    if int(cur_sky_2x.sum()) >= 200:
        sky_floor_2x = _norm_blur_2d(sdrop_2x, cur_sky_2x.astype(np.float32), 48.0)
        sdrop_2x = (sdrop_2x - sky_floor_2x) * m_2x

    # Suppress 2-3 subpx weak outer-border JPEG reflection fringe (< 7.5 RGB) along perimeter
    # (crisp motif tips reaching the border have sdrop ~12-20 RGB and stay 100% razor-sharp!)
    m_in3 = cv2.erode(m_2x.astype(np.uint8), np.ones((7, 7), dtype=np.uint8)) > 0
    rim_weak = m_2x & (~m_in3) & (sdrop_2x < 7.5)
    sdrop_2x[rim_weak] = 0.0

    # Measure smooth vertical plateau height `amp_row(y)` and signed RGB shift vector `dc_row(y)`
    n_y = max(6, bh2 // 60)
    yc_pts: list[float] = []
    amp_pts: list[float] = []
    dc_pts: list[np.ndarray] = []
    for yi in range(n_y):
        ry0 = int(round(yi * bh2 / n_y))
        ry1 = int(round((yi + 1) * bh2 / n_y))
        rm = m_in3[ry0:ry1, :]
        if int(rm.sum()) < 200:
            continue
        vals = sdrop_2x[ry0:ry1, :][rm]
        p95 = float(np.percentile(vals, 95))
        if p95 >= 5.5:
            thr_p = max(5.0, 0.65 * p95)
            plm_vals = vals[vals >= thr_p]
            amp_y = float(np.median(plm_vals))
            yc_pts.append(0.5 * (ry0 + ry1))
            amp_pts.append(amp_y)
            pm = rm & (sdrop_2x[ry0:ry1, :] >= thr_p)
            dc_pts.append(np.median(D_2x[ry0:ry1, :][pm], axis=0))

    if not amp_pts:
        return None

    # STRICT VERIFICATION GATE #3: Bounded semi-transparent contrast (rejects flat dust & opaque high-contrast art!)
    amp_max = float(max(amp_pts))
    amp_med = float(np.median(amp_pts))
    if amp_max < 7.5 or amp_med > 48.0:
        return None

    if len(yc_pts) >= 2:
        deg_a = 1 if len(yc_pts) < 4 else 2
        p_amp = np.poly1d(np.polyfit(yc_pts, amp_pts, deg_a))
        amp_row = np.clip(p_amp(np.arange(bh2, dtype=np.float32)), 8.5, 55.0).astype(np.float32)
        deg_dc = 1 if len(yc_pts) < 5 else 2
        dc_arr = np.asarray(dc_pts, dtype=np.float32)
        dc_row = np.zeros((bh2, 3), dtype=np.float32)
        for c in range(3):
            dc_row[:, c] = np.clip(np.poly1d(np.polyfit(yc_pts, dc_arr[:, c], deg_dc))(np.arange(bh2)), -85.0, 85.0)
    else:
        amp_row = np.full(bh2, max(8.5, amp_pts[0]), dtype=np.float32)
        dc_row = np.tile(dc_pts[0][None, :], (bh2, 1)).astype(np.float32)

    alpha_norm_2x = np.clip(sdrop_2x / amp_row[:, None], -0.25, 1.35) * m_2x
    alpha_sm_2x = cv2.GaussianBlur(alpha_norm_2x, (3, 3), 0.70) * m_2x
    sdrop_sm_2x = cv2.GaussianBlur(sdrop_2x, (3, 3), 0.70) * m_2x

    min_area_2x = max(120, int(round(max(0.0, float(min_region_area_px)) * 4.0)))
    palm_2x_init, alpha_clean_2x, smooth_ghost_2x = _clean_alpha_with_fade_guard(
        alpha_sm_2x, sdrop_sm_2x, m_2x, level=0.46, min_drop_rgb=4.2, min_area_2x=min_area_2x,
    )

    # Reclaim any edge-free polynomial-drift corner (e.g. a bright radial sun glow) back into smooth
    # background `G_2x`, strictly masked away from real motifs so true silhouettes stay 100% crisp!
    if smooth_ghost_2x.any():
        palm_dil = cv2.dilate(palm_2x_init.astype(np.uint8), k5) > 0
        sky_reclaim = (cur_sky_2x | smooth_ghost_2x) & m_2x & (~palm_dil)
        if int(sky_reclaim.sum()) >= 200:
            delta_G = np.zeros_like(G_2x)
            res_rec = (sub_2x - G_2x) * sky_reclaim[:, :, None]
            sky_rec_f = sky_reclaim.astype(np.float32)
            for c in range(3):
                delta_G[:, :, c] = _norm_blur_2d(res_rec[:, :, c], sky_rec_f, 36.0)
            G_2x = np.clip(G_2x + delta_G, 0.0, 255.0).astype(np.float32)
            delta_sd = np.sum(delta_G * u_row_f[:, None, :], axis=2)
            sdrop_sm_2x = (sdrop_sm_2x + delta_sd) * m_2x
            ghost_clear = (cv2.dilate(smooth_ghost_2x.astype(np.uint8), np.ones((11, 11), dtype=np.uint8)) > 0) & (~palm_2x_init) & m_2x
            sdrop_sm_2x[ghost_clear] = np.minimum(sdrop_sm_2x[ghost_clear], 1.5)
            alpha_clean_2x[ghost_clear] = 0.0

    # STRICT VERIFICATION GATE #4: Motif coverage, interior uniformity, and crisp edge sharpness!
    n_m = max(1, int(m_2x.sum()))
    n_p = int(palm_2x_init.sum())
    motif_frac = n_p / float(n_m)
    if motif_frac < 0.04 or motif_frac > 0.88 or n_p < 400:
        return None

    # Check interior reconstruction fidelity: does `G_2x - dc_row(y)` accurately explain motif interior?
    # Rejects arbitrary multi-colored objects (eyes, painted details, multi-hue brushwork)!
    p_core = (cv2.erode(palm_2x_init.astype(np.uint8), k5) > 0) & m_in3
    if int(p_core.sum()) >= 150:
        py_c, px_c = np.where(p_core)
        pred_p = np.clip(G_2x[py_c, px_c] - dc_row[py_c], 0.0, 255.0)
        motif_err = np.linalg.norm(sub_2x[py_c, px_c] - pred_p, axis=1)
        motif_rmse = float(np.sqrt(np.mean(motif_err ** 2)))
        if motif_rmse > 14.5:
            return None
        # Bimodal flat-alpha check: a real graphic silhouette has flat interior alpha (low std),
        # whereas a soft Gaussian/radial shading hump varies continuously!
        if float(np.std(alpha_clean_2x[p_core])) > 0.34:
            return None

    # Check sharp-step edge gradient along the motif outline (rejects blurry soft shadows / blushes!)
    p_u8 = palm_2x_init.astype(np.uint8)
    edge_band = ((cv2.dilate(p_u8, k3) > 0) ^ (cv2.erode(p_u8, k3) > 0)) & m_in3
    if int(edge_band.sum()) < 40:
        return None
    gsd_x = cv2.Sobel(sdrop_sm_2x, cv2.CV_32F, 1, 0, ksize=3) * 0.25
    gsd_y = cv2.Sobel(sdrop_sm_2x, cv2.CV_32F, 0, 1, ksize=3) * 0.25
    edge_grad = np.hypot(gsd_x, gsd_y)[edge_band]
    if float(np.percentile(edge_grad, 70)) < 1.35:
        return None

    # STRICT VERIFICATION GATE #5 (Unbiased 2-Layer Physics & Gradient Linearity):
    # Separates genuine translucent graphic overlays on smooth directional gradients from bumpy 3D anime
    # skin shading, soft airbrushed shadows, and flat cel fills with 0% false triggers!
    if int(m_in3.sum()) < 400:
        return None
    # 5a. Normalized alpha step sharpness (soft anime skin/blush shading has median |∇alpha| ~ 0.12-0.22;
    #     crisp graphic silhouettes & translucent overlays have median |∇alpha| ~ 0.32-0.50!)
    ga_x = cv2.Sobel(alpha_clean_2x, cv2.CV_32F, 1, 0, ksize=3) * 0.25
    ga_y = cv2.Sobel(alpha_clean_2x, cv2.CV_32F, 0, 1, ksize=3) * 0.25
    if float(np.median(np.hypot(ga_x, ga_y)[edge_band])) < 0.28:
        return None

    # 5b. Unobstructed `G_2x` MUST truly be a rich smooth directional gradient (rejects flat cel fills & bumpy 3D skin!)
    g_ok_in = srgb_to_toe_oklab(np.clip(G_2x[m_in3], 0.0, 255.0).astype(np.uint8)).astype(np.float32) * 100.0
    g_std_in = float(np.sqrt(np.sum(np.var(g_ok_in, axis=0))))
    if g_std_in < 3.8:
        return None
    ys_in, xs_in = np.where(m_in3)
    st_r2 = max(1, len(ys_in) // 6000)
    u_r2 = (xs_in[::st_r2] - bw2 * 0.5) / max(1.0, bw2 * 0.5)
    v_r2 = (ys_in[::st_r2] - bh2 * 0.5) / max(1.0, bh2 * 0.5)
    X_lin = np.column_stack([np.ones_like(u_r2), u_r2, v_r2])
    Y_lin = G_2x[ys_in[::st_r2], xs_in[::st_r2]].astype(np.float64)
    c_lin, _, _, _ = np.linalg.lstsq(X_lin, Y_lin, rcond=None)
    lin_r2 = 1.0 - float(np.sum((Y_lin - X_lin @ c_lin) ** 2) / max(float(np.sum((Y_lin - Y_lin.mean(axis=0)) ** 2)), 1e-6))
    if lin_r2 < 0.80:
        return None

    # 5c. Unbiased full-cavity 2-layer reconstruction RMSE (measured over ALL `m_in3`, NOT cherry-picked!)
    a_clip = np.clip(alpha_clean_2x, 0.0, 1.0)
    I_hat = np.clip(G_2x - a_clip[:, :, None] * dc_row[:, None, :], 0.0, 255.0)
    full_rmse = float(np.sqrt(np.mean(np.sum((sub_2x[m_in3] - I_hat[m_in3]) ** 2, axis=1))))
    if full_rmse > 11.5:
        return None
    sk_in = m_in3 & (cv2.erode((~palm_2x_init).astype(np.uint8), k3) > 0)
    if int(sk_in.sum()) >= 60:
        sk_rmse_unbiased = float(np.sqrt(np.mean(np.sum((sub_2x[sk_in] - G_2x[sk_in]) ** 2, axis=1))))
        if sk_rmse_unbiased > 10.5:
            return None

    # 5d. The motif interior ITSELF must carry background gradient variation (rejects flat opaque cel shadows!)
    pm_in = m_in3 & palm_2x_init
    if int(pm_in.sum()) >= 100:
        m_ok_in = srgb_to_toe_oklab(np.clip(sub_2x[pm_in], 0.0, 255.0).astype(np.uint8)).astype(np.float32) * 100.0
        if float(np.sqrt(np.sum(np.var(m_ok_in, axis=0)))) < 2.5:
            return None

    # 5e & 5f. Continuous smooth interior gradient + crisp motif step SNR above interior texture/JPEG noise!
    #   - Flat opaque cel pieces (even multi-piece hair locks) have flat_frac ~ 0.77-0.92 (`|∇sub_2x| == 0`);
    #     genuine continuous smooth gradients have flat_frac <= 0.05!
    #   - Smooth JPEG/skin/wood dithering has weak edge SNR (`eb_g / in_p50 ~ 2.5-2.8`) & tiny median drop (`~6.7-7.3`);
    #     genuine crisp translucent graphic overlays have edge SNR >= 8.1 & median drop >= 13.1!
    in_smooth = m_in3 & (~(cv2.dilate(edge_band.astype(np.uint8), k5) > 0))
    if int(in_smooth.sum()) >= 200:
        g_img_2x = np.sqrt(
            sum(
                cv2.Sobel(sub_2x[:, :, ch], cv2.CV_32F, 1, 0, ksize=3) ** 2
                + cv2.Sobel(sub_2x[:, :, ch], cv2.CV_32F, 0, 1, ksize=3) ** 2
                for ch in range(3)
            )
        ) * 0.25
        in_vals = g_img_2x[in_smooth]
        flat_frac = float(np.mean(in_vals < 0.08))
        if flat_frac > 0.50:
            return None
        eb_g = float(np.percentile(g_img_2x[edge_band], 70))
        in_p50 = float(np.median(in_vals))
        edge_snr = eb_g / max(in_p50, 0.5)
        sd_med_core = float(np.median(sdrop_sm_2x[p_core])) if int(p_core.sum()) >= 60 else float(np.median(sdrop_sm_2x[pm_in]))
        if edge_snr < 4.2 or sd_med_core < 8.5:
            return None

    E_2x, has_fade = _fit_smooth_fade_envelope_2x(sdrop_sm_2x, palm_2x_init, m_2x)
    return AlphaOverlayCavity(
        cavity_id=cid,
        cm_1x=cm_1x,
        bbox_1x=(y0, y1, x0, x1),
        G_2x=G_2x,
        alpha_clean_2x=alpha_clean_2x,
        sdrop_sm_2x=sdrop_sm_2x,
        palm_2x_init=palm_2x_init,
        m_2x=m_2x,
        dc_row=dc_row,
        E_2x=E_2x,
        has_fade=has_fade,
    )


def _sample_primitives_dense_2x(
    start: tuple[float, float],
    prims: list[tuple],
    step_px: float = 1.0,
) -> np.ndarray:
    """Densely sample fitted L/A/Q/C primitives into a smooth 2x subpixel polyline."""
    pts: list[tuple[float, float]] = [(float(start[0]), float(start[1]))]
    cx, cy = float(start[0]), float(start[1])
    st = max(0.5, float(step_px))
    for pr in prims:
        cmd = pr[0]
        if cmd == "L":
            ex, ey = float(pr[1]), float(pr[2])
            dist = float(np.hypot(ex - cx, ey - cy))
            n = max(1, int(np.ceil(dist / st)))
            for i in range(1, n + 1):
                t = i / float(n)
                pts.append((cx + t * (ex - cx), cy + t * (ey - cy)))
            cx, cy = ex, ey
        elif cmd == "Q":
            qx, qy, ex, ey = float(pr[1]), float(pr[2]), float(pr[3]), float(pr[4])
            approx_l = float(np.hypot(qx - cx, qy - cy) + np.hypot(ex - qx, ey - qy))
            n = max(2, int(np.ceil(approx_l / st)))
            for i in range(1, n + 1):
                t = i / float(n)
                u = 1.0 - t
                pts.append((u * u * cx + 2.0 * u * t * qx + t * t * ex, u * u * cy + 2.0 * u * t * qy + t * t * ey))
            cx, cy = ex, ey
        elif cmd == "C":
            x1, y1, x2, y2, ex, ey = (
                float(pr[1]), float(pr[2]), float(pr[3]), float(pr[4]), float(pr[5]), float(pr[6])
            )
            approx_l = float(np.hypot(x1 - cx, y1 - cy) + np.hypot(x2 - x1, y2 - y1) + np.hypot(ex - x2, ey - y2))
            n = max(3, int(np.ceil(approx_l / st)))
            for i in range(1, n + 1):
                t = i / float(n)
                u = 1.0 - t
                pts.append((
                    u * u * u * cx + 3.0 * u * u * t * x1 + 3.0 * u * t * t * x2 + t * t * t * ex,
                    u * u * u * cy + 3.0 * u * u * t * y1 + 3.0 * u * t * t * y2 + t * t * t * ey,
                ))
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
                h_c = float(np.sqrt(max(0.0, r_eff * r_eff - half * half)))
                # Center offset perpendicular to chord: for SVG sweep=1 (CW in +y down) & large_arc=0, center is right of chord
                side = 1.0 if (sweep == 1) != (large_arc == 1) else -1.0
                mx, my = 0.5 * (cx + ex), 0.5 * (cy + ey)
                ux, uy = -dy / chord, dx / chord  # rotated +90 deg (CW in image +y down)
                ocx, ocy = mx + side * h_c * ux, my + side * h_c * uy
                a0 = float(np.arctan2(cy - ocy, cx - ocx))
                a1 = float(np.arctan2(ey - ocy, ex - ocx))
                da = a1 - a0
                if sweep == 1 and da < 0.0:
                    da += 2.0 * np.pi
                elif sweep == 0 and da > 0.0:
                    da -= 2.0 * np.pi
                arc_l = abs(da) * r_eff
                n = max(2, int(np.ceil(arc_l / st)))
                for i in range(1, n + 1):
                    ang = a0 + da * (i / float(n))
                    pts.append((ocx + r_eff * float(np.cos(ang)), ocy + r_eff * float(np.sin(ang))))
            else:
                pts.append((ex, ey))
            cx, cy = ex, ey
    return np.asarray(pts, dtype=np.float64)


def _taubin_smooth_closed_2x(pts: np.ndarray, n_iters: int = 10, lam: float = 0.45, mu: float = -0.47) -> np.ndarray:
    """Zero-shrinkage Taubin smoothing on a closed 2D polyline."""
    p = pts.astype(np.float64).copy()
    if len(p) < 6:
        return p
    for _ in range(n_iters):
        avg = 0.5 * (np.roll(p, 1, axis=0) + np.roll(p, -1, axis=0))
        p = p + lam * (avg - p)
        avg = 0.5 * (np.roll(p, 1, axis=0) + np.roll(p, -1, axis=0))
        p = p + mu * (avg - p)
    return p


def _taubin_smooth_open_2x(pts: np.ndarray, n_iters: int = 12, lam: float = 0.45, mu: float = -0.47) -> np.ndarray:
    """Zero-shrinkage Taubin smoothing on an open 2D polyline with pinned endpoints."""
    p = pts.astype(np.float64).copy()
    if len(p) < 4:
        return p
    for _ in range(n_iters):
        avg = 0.5 * (p[:-2] + p[2:])
        p[1:-1] = p[1:-1] + lam * (avg - p[1:-1])
        avg = 0.5 * (p[:-2] + p[2:])
        p[1:-1] = p[1:-1] + mu * (avg - p[1:-1])
    return p


def _fit_robust_line_irls(pts: np.ndarray, n_iters: int = 6, delta: float = 1.2) -> tuple[np.ndarray, np.ndarray]:
    """Huber-IRLS 2D line fit returning `(origin_p0, unit_dir_u)` (immune to localized notches/bites!)."""
    w = np.ones(len(pts), dtype=np.float64)
    p0 = pts.mean(axis=0)
    d = pts[-1] - pts[0]
    dn = float(np.hypot(d[0], d[1]))
    u = (d / dn) if dn > 1e-6 else np.array([1.0, 0.0], dtype=np.float64)
    for _ in range(n_iters):
        w_sum = max(float(w.sum()), 1e-9)
        p0 = (w[:, None] * pts).sum(axis=0) / w_sum
        dp = pts - p0[None, :]
        cov = (dp * w[:, None]).T @ dp
        vals, vecs = np.linalg.eigh(cov)
        u_cand = vecs[:, int(np.argmax(vals))]
        if float(np.dot(u_cand, u)) < 0.0:
            u_cand = -u_cand
        u = u_cand
        n_perp = np.array([-u[1], u[0]], dtype=np.float64)
        res = np.abs(dp @ n_perp)
        w = np.where(res <= delta, 1.0, delta / np.maximum(res, 1e-6))
    return p0, u


def _detect_closed_corners_2x(pts_raw: np.ndarray, pts_sm: np.ndarray) -> list[int]:
    """Detect true sharp geometric corners on a closed 2x contour (immune to 3-7 subpx jagged notches)."""
    N = len(pts_sm)
    if N < 36:
        return []
    k = min(18, max(9, N // 26))
    idx = np.arange(N)
    v_prev = pts_sm - pts_sm[(idx - k) % N]
    v_next = pts_sm[(idx + k) % N] - pts_sm
    n1 = np.maximum(np.hypot(v_prev[:, 0], v_prev[:, 1]), 1e-6)
    n2 = np.maximum(np.hypot(v_next[:, 0], v_next[:, 1]), 1e-6)
    cos_a = np.clip((v_prev[:, 0] * v_next[:, 0] + v_prev[:, 1] * v_next[:, 1]) / (n1 * n2), -1.0, 1.0)
    ang = np.arccos(cos_a)

    # Medium-scale sharpness check (k_fine=8): kills local 3-6 subpx border notches while preserving
    # genuine sharp geometric corners and keeping broad smooth rounded letter arcs corner-free!
    kf = min(8, max(4, k // 2))
    vp_f = pts_sm - pts_sm[(idx - kf) % N]
    vn_f = pts_sm[(idx + kf) % N] - pts_sm
    nf1 = np.maximum(np.hypot(vp_f[:, 0], vp_f[:, 1]), 1e-6)
    nf2 = np.maximum(np.hypot(vn_f[:, 0], vn_f[:, 1]), 1e-6)
    ang_f = np.arccos(np.clip((vp_f[:, 0] * vn_f[:, 0] + vp_f[:, 1] * vn_f[:, 1]) / (nf1 * nf2), -1.0, 1.0))

    # Non-maximum suppression in circular window +-win
    corners: list[int] = []
    win = max(k, 22)
    for i in range(N):
        if ang[i] < 0.56:  # < ~32 deg -> not a true corner
            continue
        if ang_f[i] < 0.34 and ang[i] < 0.92:  # broad smooth curve, not a crisp corner
            continue
        nb_idx = (i + np.arange(-win, win + 1)) % N
        if ang[i] >= float(ang[nb_idx].max()) - 1e-9:
            if not corners or min((i - corners[-1]) % N, (corners[-1] - i) % N) >= win:
                loc_idx = (i + np.arange(-kf, kf + 1)) % N
                best_i = int(loc_idx[int(np.argmax(ang_f[loc_idx]))])
                corners.append(best_i)
    if len(corners) >= 2 and min((corners[0] - corners[-1]) % N, (corners[-1] - corners[0]) % N) < win:
        if ang[corners[0]] >= ang[corners[-1]]:
            corners.pop()
        else:
            corners.pop(0)
    return sorted(set(corners))


def _extract_embedded_straight_runs_2x(pts_raw: np.ndarray) -> list[tuple[str, np.ndarray]]:
    """Split an open G1-smooth curve at straight-to-arc tangent junctions (e.g. rounded letter stems).

    On rounded rectangles/letters ('e', 'J', rounded badges), long dead-straight stems join circular arcs
    with zero corner kink (`G1` tangent continuity). Extracting maximal low-curvature straight runs
    (`>= 28 subpx`) promotes those stems to first-class CAD straight lines with zero 1-subpx staircase!
    """
    n = len(pts_raw)
    if n < 56:
        return [("curve", pts_raw)]
    p_sm = _taubin_smooth_open_2x(pts_raw, n_iters=24)
    h = min(16, max(10, n // 12))
    if n <= 2 * h + 12:
        return [("curve", pts_raw)]
    v1 = p_sm[h : n - h] - p_sm[: n - 2 * h]
    v2 = p_sm[2 * h :] - p_sm[h : n - h]
    l1 = np.maximum(np.hypot(v1[:, 0], v1[:, 1]), 1e-6)
    l2 = np.maximum(np.hypot(v2[:, 0], v2[:, 1]), 1e-6)
    ang = np.arccos(np.clip((v1[:, 0] * v2[:, 0] + v1[:, 1] * v2[:, 1]) / (l1 * l2), -1.0, 1.0))

    flat = np.zeros(n, dtype=bool)
    flat[h : n - h] = ang <= 0.13
    # Bridge small <= 16 subpx mask/stroke-transition ripples inside a straight stem
    i = 0
    while i < n:
        if flat[i]:
            i += 1
            continue
        j = i
        while j < n and not flat[j]:
            j += 1
        if i > 0 and j < n and (j - i) <= 16:
            flat[i:j] = True
        i = j

    # Find maximal candidate straight runs >= 28 subpx (captures full G1 stems right up to arc tangent points!)
    runs: list[tuple[int, int]] = []
    i = 0
    while i < n:
        if not flat[i]:
            i += 1
            continue
        j = i
        while j < n and flat[j]:
            j += 1
        # Expand up to 12 subpx on each end so the straight run reaches the true tangent point of adjacent arcs
        a = max(0, i - 12)
        b = min(n - 1, j + 11)
        if (b - a) >= 28:
            sub = p_sm[a : b + 1]
            ch_v = sub[-1] - sub[0]
            ch_l = float(np.hypot(ch_v[0], ch_v[1]))
            if ch_l >= 26.0:
                p0_s, u_s = _fit_robust_line_irls(sub, n_iters=6, delta=1.1)
                n_s = np.array([-u_s[1], u_s[0]], dtype=np.float64)
                res = (sub - p0_s[None, :]) @ n_s
                abs_r = np.abs(res)
                # Trim only genuinely curving tail points (> 2.1 subpx from the IRLS line), immune to 1-2 subpx ripples!
                ok_idx = np.flatnonzero(abs_r <= 2.10)
                if len(ok_idx) >= 26:
                    a2 = a + int(ok_idx[0])
                    b2 = a + int(ok_idx[-1])
                    if (b2 - a2) >= 28:
                        sub2 = pts_raw[a2 : b2 + 1]
                        ch2 = float(np.hypot(sub2[-1, 0] - sub2[0, 0], sub2[-1, 1] - sub2[0, 1]))
                        p0_2, u_2 = _fit_robust_line_irls(sub2, n_iters=6, delta=1.1)
                        n_2 = np.array([-u_2[1], u_2[0]], dtype=np.float64)
                        r2 = (sub2 - p0_2[None, :]) @ n_2
                        q1 = max(2, len(r2) // 4)
                        sag = abs(float(np.median(r2[len(r2) // 3 : (2 * len(r2)) // 3])) - 0.5 * (float(np.median(r2[:q1])) + float(np.median(r2[-q1:]))))
                        if ch2 >= 26.0 and float(np.percentile(np.abs(r2), 88)) <= 1.95 and sag <= 1.65:
                            if not runs or a2 >= runs[-1][1] + 4:
                                runs.append((a2, b2))
        i = j

    if not runs:
        return [("curve", pts_raw)]

    out: list[tuple[str, np.ndarray]] = []
    pos = 0
    for a, b in runs:
        if a > pos:
            if (a - pos) >= 6:
                out.append(("curve", pts_raw[pos : a + 1]))
            else:
                a = pos
        out.append(("line", pts_raw[a : b + 1]))
        pos = b
    if pos < n - 1:
        if (n - 1 - pos) >= 6:
            out.append(("curve", pts_raw[pos:]))
        elif out and out[-1][0] == "line":
            out[-1] = ("line", np.vstack([out[-1][1][:-1], pts_raw[pos:]]))
        else:
            out.append(("curve", pts_raw[pos:]))
    return out


def _regularize_cavity_contour_2x(
    m_raw: np.ndarray,
    bar_sub_2x: np.ndarray,
    d_model: np.ndarray,
    v5_sub_2x: np.ndarray,
) -> np.ndarray:
    """Regularize a raw 2x cavity mask into CAD-crisp straight lines + silky curves locked to exact V5 seam.

    1. Fills tiny enclosed `< 100 subpx` boundary pinhole cracks & shaves 2-4 subpx outward fingers.
    2. Detects sharp geometric corners AND splits G1-smooth straight stems embedded inside rounded curves.
    3. Locks straight edges to the exact subpixel parabolic `v5_2x` boundary ridge (zero bevel theft AND
       zero 3-subpx stranded sky moat in World 1!), with exact H/V CAD axis snap (`<= 1.2 deg`).
    4. Fits curves via `fit_shared_chain` (`L/A/Q/C`) with tangent-smooth cosine blending at line-curve joins.
    """
    bh2, bw2 = m_raw.shape
    work = m_raw.copy()
    inv = (~work).astype(np.uint8)
    nh, hc, hst, _ = cv2.connectedComponentsWithStats(inv, connectivity=4)
    for hid in range(1, nh):
        ha = int(hst[hid, cv2.CC_STAT_AREA])
        if ha >= 100:
            continue
        hx0, hy0 = int(hst[hid, cv2.CC_STAT_LEFT]), int(hst[hid, cv2.CC_STAT_TOP])
        hbw, hbh = int(hst[hid, cv2.CC_STAT_WIDTH]), int(hst[hid, cv2.CC_STAT_HEIGHT])
        if hx0 == 0 or hy0 == 0 or (hx0 + hbw) >= bw2 or (hy0 + hbh) >= bh2:
            continue
        hm = (hc[hy0 : hy0 + hbh, hx0 : hx0 + hbw] == hid)
        if not bar_sub_2x[hy0 : hy0 + hbh, hx0 : hx0 + hbw][hm].any():
            work[hy0 : hy0 + hbh, hx0 : hx0 + hbw] |= hm

    k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    work_open = cv2.morphologyEx(work.astype(np.uint8), cv2.MORPH_OPEN, k_open) > 0
    if int(work_open.sum()) >= int(0.82 * work.sum()):
        work = work_open

    cnts, hier = cv2.findContours(work.astype(np.uint8), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    if not cnts or hier is None:
        return work
    hier = hier[0]

    dist_to_bar_2x = cv2.distanceTransform((~bar_sub_2x).astype(np.uint8), cv2.DIST_L2, 5)

    def _sample_field_unsafe(pts_xy: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        xi = np.clip(np.rint(pts_xy[:, 0]).astype(np.int32), 0, bw2 - 1)
        yi = np.clip(np.rint(pts_xy[:, 1]).astype(np.int32), 0, bh2 - 1)
        return bar_sub_2x[yi, xi], d_model[yi, xi], v5_sub_2x[yi, xi]

    def _sample_dist_bar(pts_xy: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        xi = np.clip(np.rint(pts_xy[:, 0]).astype(np.int32), 0, bw2 - 1)
        yi = np.clip(np.rint(pts_xy[:, 1]).astype(np.int32), 0, bh2 - 1)
        return dist_to_bar_2x[yi, xi], d_model[yi, xi]

    def _sample_v5_bilinear(pts_xy: np.ndarray) -> np.ndarray:
        x = np.clip(pts_xy[:, 0], 0.0, float(bw2 - 1))
        y = np.clip(pts_xy[:, 1], 0.0, float(bh2 - 1))
        x0 = np.floor(x).astype(np.int32)
        y0 = np.floor(y).astype(np.int32)
        x1 = np.minimum(x0 + 1, bw2 - 1)
        y1 = np.minimum(y0 + 1, bh2 - 1)
        fx = x - x0
        fy = y - y0
        return (
            v5_sub_2x[y0, x0] * (1.0 - fx) * (1.0 - fy)
            + v5_sub_2x[y0, x1] * fx * (1.0 - fy)
            + v5_sub_2x[y1, x0] * (1.0 - fx) * fy
            + v5_sub_2x[y1, x1] * fx * fy
        )

    def _smooth_upper_envelope_1d(arr: np.ndarray, *, closed: bool) -> np.ndarray:
        """C-infinity smooth conservative envelope (NEVER pastes raw jagged spikes back in!)."""
        n = len(arr)
        if n < 7:
            return arr
        r_max = min(8, max(3, n // 5))
        r_g = min(16, max(5, n // 3))
        pad_mode = "wrap" if closed else "edge"
        padded = np.pad(arr, r_max, mode=pad_mode)
        win_max = np.max(
            np.lib.stride_tricks.sliding_window_view(padded, 2 * r_max + 1),
            axis=1,
        )
        kx = np.arange(-r_g, r_g + 1, dtype=np.float64)
        kw = np.exp(-0.5 * (kx / max(3.0, r_g / 2.2)) ** 2)
        kw /= kw.sum()
        sm = np.convolve(np.pad(win_max, r_g, mode=pad_mode), kw, mode="valid")
        return np.convolve(np.pad(sm, r_g, mode=pad_mode), kw, mode="valid")

    def _push_curve_clear_smooth(q_pts: np.ndarray, n_sign: float, *, closed: bool) -> np.ndarray:
        """Snap a curved contour cleanly onto the exact V5/barrier physical seam + pure L/A/Q/C fit."""
        if len(q_pts) < 4:
            return q_pts
        cur = q_pts.copy()
        for pass_i in range(2):
            tq = np.zeros_like(cur)
            if closed:
                tq = np.roll(cur, -1, axis=0) - np.roll(cur, 1, axis=0)
            else:
                tq[1:-1] = cur[2:] - cur[:-2]
                tq[0] = cur[1] - cur[0]
                tq[-1] = cur[-1] - cur[-2]
            tqn = np.maximum(np.hypot(tq[:, 0], tq[:, 1]), 1e-6)
            nq = n_sign * np.column_stack([-tq[:, 1] / tqn, tq[:, 0] / tqn])
            if pass_i == 0:
                # Tight physical seam check (0.0..6.5 subpx): clears `bar_sub_2x` (>= 1.1 subpx) and
                # foreign colors (`d_model > 9.5` on edge or `> 6.2` 1 subpx inside), avoiding 3-subpx moats!
                req_sh = np.zeros(len(cur), dtype=np.float64)
                for sh in (0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 5.5, 6.0):
                    cand = cur + sh * nq
                    db_v, dm_on = _sample_dist_bar(cand)
                    _, dm_in = _sample_dist_bar(cand + 1.0 * nq)
                    need_more = (db_v < 1.1) | (dm_on > 9.8) | (dm_in > 6.5)
                    req_sh = np.where((req_sh == sh) & need_more, sh + 0.5, req_sh)
                req_sh = np.clip(req_sh, 0.0, 6.5)
                if float(req_sh.max()) > 0.05:
                    sh_sm = _smooth_upper_envelope_1d(req_sh, closed=closed)
                    cur = cur + sh_sm[:, None] * nq
            else:
                db_v, _ = _sample_dist_bar(cur)
                deficit = np.maximum(0.0, 1.1 - db_v)
                if float(deficit.max()) <= 0.20:
                    break
                sh_ex = _smooth_upper_envelope_1d(deficit, closed=closed)
                cur = cur + sh_ex[:, None] * nq

            if len(cur) >= 8:
                p_sm = _taubin_smooth_closed_2x(cur, n_iters=14) if closed else _taubin_smooth_open_2x(cur, n_iters=14)
                ch_r = SharedChain(0, p_sm, 0, 1, closed, np.zeros(len(p_sm), dtype=bool))
                st_r, prs_r = fit_shared_chain(ch_r, tol=1.55)
                q_r = _sample_primitives_dense_2x(st_r, prs_r, step_px=1.0)
                if len(q_r) >= (8 if closed else 4):
                    cur = q_r
        return cur

    def _smooth_single_loop(pts_raw: np.ndarray, is_hole: bool) -> np.ndarray:
        N = len(pts_raw)
        if N < 20:
            return pts_raw
        pts_sm = _taubin_smooth_closed_2x(pts_raw, n_iters=18)
        tang_all = np.roll(pts_sm, -1, axis=0) - np.roll(pts_sm, 1, axis=0)
        tn = np.maximum(np.hypot(tang_all[:, 0], tang_all[:, 1]), 1e-6)
        n_cand = np.column_stack([-tang_all[:, 1] / tn, tang_all[:, 0] / tn])
        probe_p = pts_sm + 2.5 * n_cand
        probe_m = pts_sm - 2.5 * n_cand
        px1 = np.clip(np.rint(probe_p[:, 0]).astype(np.int32), 0, bw2 - 1)
        py1 = np.clip(np.rint(probe_p[:, 1]).astype(np.int32), 0, bh2 - 1)
        px2 = np.clip(np.rint(probe_m[:, 0]).astype(np.int32), 0, bw2 - 1)
        py2 = np.clip(np.rint(probe_m[:, 1]).astype(np.int32), 0, bh2 - 1)
        n_sign = 1.0 if float(work[py1, px1].mean()) >= float(work[py2, px2].mean()) else -1.0

        corners = _detect_closed_corners_2x(pts_raw, pts_sm)
        if not corners:
            ch_cl = SharedChain(0, pts_sm, 0, 1, True, np.zeros(N, dtype=bool))
            st_pt, prs = fit_shared_chain(ch_cl, tol=1.45)
            q_pts = _sample_primitives_dense_2x(st_pt, prs, step_px=1.0)
            if len(q_pts) < 8:
                return pts_sm
            return _push_curve_clear_smooth(q_pts, n_sign, closed=True)

        M = len(corners)

        def _classify_segment(seg_r: np.ndarray, *, force_line: bool = False) -> dict:
            L_seg = len(seg_r)
            chord_v = seg_r[-1] - seg_r[0]
            chord_l = float(np.hypot(chord_v[0], chord_v[1]))
            if L_seg >= 14 and chord_l >= 10.0:
                trim = min(5, L_seg // 6)
                fit_pts = seg_r[trim : L_seg - trim] if (L_seg - 2 * trim) >= 8 else seg_r
                p0, u = _fit_robust_line_irls(fit_pts, n_iters=6, delta=1.2)
                if float(np.dot(u, chord_v)) < 0.0:
                    u = -u
                n_in = n_sign * np.array([-u[1], u[0]], dtype=np.float64)
                s_fit = (fit_pts - p0[None, :]) @ n_in
                abs_sf = np.abs(s_fit)
                Lf = len(fit_pts)
                q1 = max(2, Lf // 4)
                m0, m1 = Lf // 3, (2 * Lf) // 3
                med_ends = 0.5 * (float(np.median(s_fit[:q1])) + float(np.median(s_fit[-q1:])))
                med_mid = float(np.median(s_fit[m0:m1])) if m1 > m0 else med_ends
                sagitta = abs(med_mid - med_ends)
                max_sag = min(4.5, max(1.8, 0.012 * chord_l))
                if force_line or (
                    float(np.percentile(abs_sf, 80)) <= 2.4
                    and float(np.percentile(abs_sf, 92)) <= 5.2
                    and sagitta <= max_sag
                    and (sagitta / max(chord_l, 1.0)) <= 0.025
                ):
                    return {
                        "kind": "line",
                        "p0": p0,
                        "u": u,
                        "n_in": n_in,
                        "seg_r": seg_r,
                        "raw_start": seg_r[0],
                        "raw_end": seg_r[-1],
                    }
            return {
                "kind": "curve",
                "seg_r": seg_r,
                "raw_start": seg_r[0],
                "raw_end": seg_r[-1],
            }

        # 1. Initial classification between detected sharp corners
        seg_specs: list[dict] = []
        for si in range(M):
            c0 = corners[si]
            c1 = corners[(si + 1) % M]
            if c1 > c0:
                seg_r = pts_raw[c0 : c1 + 1]
            else:
                seg_r = np.vstack([pts_raw[c0:], pts_raw[: c1 + 1]])
            seg_specs.append(_classify_segment(seg_r))

        def _merge_collinear(specs: list[dict], *, bridge_short_curves: bool = False) -> list[dict]:
            for _ in range(len(specs) + 2):
                merged_any = False
                K_s = len(specs)
                if K_s < 2:
                    break
                for si in range(K_s):
                    ni = (si + 1) % K_s
                    s1, s2 = specs[si], specs[ni]
                    if s1["kind"] == "line" and s2["kind"] == "line":
                        if float(np.dot(s1["u"], s2["u"])) >= 0.990:
                            perp_off = abs(float(np.dot(s2["p0"] - s1["p0"], s1["n_in"])))
                            if perp_off <= 8.0:
                                comb_r = np.vstack([s1["seg_r"][:-1], s2["seg_r"]])
                                cand = _classify_segment(comb_r)
                                if cand["kind"] == "line":
                                    if ni > si:
                                        specs = specs[:si] + [cand] + specs[ni + 1 :]
                                    else:
                                        specs = [cand] + specs[1:si]
                                    merged_any = True
                                    break
                    elif bridge_short_curves and K_s >= 3 and s1["kind"] == "line" and s2["kind"] == "curve":
                        if len(s2["seg_r"]) <= 28:
                            n2 = (si + 2) % K_s
                            s3 = specs[n2]
                            if s3["kind"] == "line" and float(np.dot(s1["u"], s3["u"])) >= 0.992:
                                perp_off = abs(float(np.dot(s3["p0"] - s1["p0"], s1["n_in"])))
                                if perp_off <= 3.5:
                                    comb_r = np.vstack([s1["seg_r"][:-1], s2["seg_r"][:-1], s3["seg_r"]])
                                    cand = _classify_segment(comb_r)
                                    if cand["kind"] == "line":
                                        # Remove si, ni, n2 and insert cand cleanly
                                        if si < ni < n2:
                                            specs = specs[:si] + [cand] + specs[n2 + 1 :]
                                        elif n2 < si:
                                            # Wrap-around: keep middle indices strictly between n2 and si
                                            specs = [cand] + specs[n2 + 1 : si]
                                        else:
                                            # ni wrapped (si == K_s - 1, ni == 0, n2 == 1)
                                            specs = [cand] + specs[n2 + 1 : si]
                                        merged_any = True
                                        break
                if not merged_any:
                    break
            return specs

        # 2. Iteratively merge collinear adjacent straight segments
        seg_specs = _merge_collinear(seg_specs, bridge_short_curves=False)

        # 2b. Promote G1-smooth embedded straight stems inside curved segments (e.g. 'e' right, 'J' left/bottom!)
        expanded_specs: list[dict] = []
        for sp in seg_specs:
            if sp["kind"] == "curve" and len(sp["seg_r"]) >= 56:
                parts = _extract_embedded_straight_runs_2x(sp["seg_r"])
                for pkind, ppts in parts:
                    if pkind == "line":
                        expanded_specs.append(_classify_segment(ppts, force_line=True))
                    else:
                        expanded_specs.append(
                            {
                                "kind": "curve",
                                "seg_r": ppts,
                                "raw_start": ppts[0],
                                "raw_end": ppts[-1],
                            }
                        )
            else:
                expanded_specs.append(sp)
        # 2c. Merge collinear extracted straight stems across tiny <=28 subpx mid-stem ripples (0 staircase!)
        seg_specs = _merge_collinear(expanded_specs, bridge_short_curves=True)

        # 3. Finalize each segment with exact V5-ridge physical wall lock + CAD H/V snap!
        M = len(seg_specs)
        for sp in seg_specs:
            seg_r = sp["seg_r"]
            if sp["kind"] == "line":
                p0, u, n_in = sp["p0"], sp["u"], sp["n_in"]
                t_proj = (seg_r - p0[None, :]) @ u
                t_a, t_b = float(t_proj[0]), float(t_proj[-1])
                seg_len = abs(t_b - t_a)
                # 3a. Cross-section physical wall lock onto the EXACT subpixel parabolic `v5_2x` peak ridge!
                #     Aligns the World-1 / World-2 seam directly with Stage 3's watershed ridge:
                #     0% foreign bevel stolen AND 0% 3-subpx stranded sky moat left in World 1!
                pad_t = min(8.0, 0.14 * seg_len)
                locked_to_v5 = False
                wall_pts_locked: np.ndarray | None = None
                if seg_len >= 24.0 and (seg_len - 2.0 * pad_t) >= 12.0:
                    n_rays = max(16, min(64, int(round(seg_len / 14.0))))
                    ts_ray = np.linspace(min(t_a, t_b) + pad_t, max(t_a, t_b) - pad_t, n_rays)
                    wall_hits_v5: list[np.ndarray] = []
                    wall_hits_col: list[np.ndarray] = []
                    # Probe from +6.0 subpx inward to -8.0 subpx outward in 0.5 subpx steps
                    s_grid = np.linspace(6.0, -8.0, 29)
                    for tv in ts_ray:
                        orig_r = p0 + tv * u
                        ray_xy = orig_r[None, :] + s_grid[:, None] * n_in[None, :]
                        b_r, dm_r, _ = _sample_field_unsafe(ray_xy)
                        v5_r = _sample_v5_bilinear(ray_xy)
                        hit_idx = np.flatnonzero(b_r | (dm_r >= 10.5))
                        s_col = float(s_grid[int(hit_idx[0])]) if (len(hit_idx) > 0 and hit_idx[0] > 0) else None
                        if s_col is not None:
                            wall_hits_col.append(orig_r + (s_col + 0.5) * n_in)
                        # Look for the first crisp V5 ridge peak (peak >= 0.58) encountered going outward
                        # within [-4.0, +4.0] of the color/barrier wall (or along the full outward scan)
                        if s_col is not None:
                            near_m = (s_grid >= s_col - 3.0) & (s_grid <= s_col + 4.5)
                        else:
                            near_m = (s_grid >= -7.0) & (s_grid <= 4.0)
                        near_idx = np.flatnonzero(near_m)
                        if len(near_idx) >= 3:
                            v_sub = v5_r[near_idx]
                            k_loc = int(np.argmax(v_sub))
                            if float(v_sub[k_loc]) >= 0.58:
                                g_idx = int(near_idx[k_loc])
                                s_pk = float(s_grid[g_idx])
                                if 0 < g_idx < len(s_grid) - 1:
                                    v_m = float(v5_r[g_idx - 1])
                                    v_0 = float(v5_r[g_idx])
                                    v_p = float(v5_r[g_idx + 1])
                                    denom = v_m - 2.0 * v_0 + v_p
                                    if denom < -1e-5:
                                        ds_step = float(s_grid[1] - s_grid[0])  # -0.5
                                        delta = np.clip(0.5 * (v_m - v_p) / denom, -0.5, 0.5)
                                        s_pk = s_pk + delta * ds_step
                                # Place seam right on the exact V5 peak ridge (+0.10 subpx toward cavity),
                                # never crossing into `b_r`: 0 bevel pixels stolen AND 0 stranded sky moat!
                                s_bar_idx = np.flatnonzero(b_r)
                                s_bar_lim = (float(s_grid[int(s_bar_idx[0])]) + 0.8) if len(s_bar_idx) > 0 else -99.0
                                s_use = max(s_pk + 0.10, s_bar_lim)
                                wall_hits_v5.append(orig_r + s_use * n_in)

                    wh_use = None
                    if len(wall_hits_v5) >= max(8, int(0.55 * n_rays)):
                        wh_use = np.asarray(wall_hits_v5, dtype=np.float64)
                        is_v5_fit = True
                    elif len(wall_hits_col) >= max(8, int(0.60 * n_rays)):
                        wh_use = np.asarray(wall_hits_col, dtype=np.float64)
                        is_v5_fit = False
                    if wh_use is not None:
                        p_w, u_w = _fit_robust_line_irls(wh_use, n_iters=6, delta=0.8)
                        if float(np.dot(u_w, u)) < 0.0:
                            u_w = -u_w
                        if float(np.dot(u_w, u)) >= 0.9975:
                            nw = n_sign * np.array([-u_w[1], u_w[0]], dtype=np.float64)
                            w_res = np.abs((wh_use - p_w[None, :]) @ nw)
                            if float(np.percentile(w_res, 80)) <= 1.25:
                                p0, u, n_in = p_w, u_w, nw
                                t_proj = (seg_r - p0[None, :]) @ u
                                t_a, t_b = float(t_proj[0]), float(t_proj[-1])
                                locked_to_v5 = is_v5_fit
                                wall_pts_locked = wh_use

                # 3b. CAD exact H/V axis snap (<= 1.2 deg -> exact horizontal or vertical, 0 staircase steps!)
                ref_pts_axis = wall_pts_locked if wall_pts_locked is not None else seg_r
                ref_ctr_axis = np.median(ref_pts_axis, axis=0)
                if abs(float(u[0])) <= 0.021:
                    u_cand = np.array([0.0, 1.0 if u[1] >= 0.0 else -1.0], dtype=np.float64)
                    n_cand = n_sign * np.array([-u_cand[1], u_cand[0]], dtype=np.float64)
                    res_ax = np.abs((ref_pts_axis - ref_ctr_axis[None, :]) @ n_cand)
                    if float(np.percentile(res_ax, 85)) <= 1.6:
                        u, n_in = u_cand, n_cand
                        p0 = np.array([float(ref_ctr_axis[0]), float(p0[1])], dtype=np.float64)
                        t_proj = (seg_r - p0[None, :]) @ u
                        t_a, t_b = float(t_proj[0]), float(t_proj[-1])
                elif abs(float(u[1])) <= 0.021:
                    u_cand = np.array([1.0 if u[0] >= 0.0 else -1.0, 0.0], dtype=np.float64)
                    n_cand = n_sign * np.array([-u_cand[1], u_cand[0]], dtype=np.float64)
                    res_ax = np.abs((ref_pts_axis - ref_ctr_axis[None, :]) @ n_cand)
                    if float(np.percentile(res_ax, 85)) <= 1.6:
                        u, n_in = u_cand, n_cand
                        p0 = np.array([float(p0[0]), float(ref_ctr_axis[1])], dtype=np.float64)
                        t_proj = (seg_r - p0[None, :]) @ u
                        t_a, t_b = float(t_proj[0]), float(t_proj[-1])

                n_samp = max(16, int(round(abs(t_b - t_a))))
                pad_p = min(2.5, 0.06 * abs(t_b - t_a))
                ts_probe = np.linspace(min(t_a, t_b) + pad_p, max(t_a, t_b) - pad_p, n_samp)
                base_line = p0[None, :] + ts_probe[:, None] * u[None, :]
                # Tight physical safety scan: guarantees ZERO overlap with `bar_sub_2x` and genuine cavity
                # physics 1.5 subpx inside the seam — WITHOUT bloating off the exact V5 ridge peak!
                sh_grid = (0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 5.5, 6.0)
                best_sh = 0.0
                for sh in sh_grid:
                    cand_xy = base_line + sh * n_in[None, :]
                    db_v, dm_on = _sample_dist_bar(cand_xy)
                    _, dm_in = _sample_dist_bar(cand_xy + (1.5 if locked_to_v5 else 1.0) * n_in[None, :])
                    bar_ok = float(db_v.min()) >= (0.85 if locked_to_v5 else 1.1)
                    if locked_to_v5:
                        col_ok = (
                            float(np.percentile(dm_in, 85)) <= 6.4
                            and float(np.percentile(dm_in, 95)) <= 10.8
                        )
                    else:
                        col_ok = (
                            float(np.percentile(dm_in, 88)) <= 6.2
                            and float(np.percentile(dm_in, 96)) <= 10.2
                            and float(np.percentile(dm_on, 85)) <= 10.5
                        )
                    if bar_ok and col_ok:
                        best_sh = sh + (0.0 if locked_to_v5 else 0.25)
                        break
                    best_sh = sh + 0.5
                p0_shifted = p0 + best_sh * n_in
                sp["p0"] = p0_shifted
                sp["u"] = u
                sp["n_in"] = n_in
                sp["pa"] = p0_shifted + t_a * u
                sp["pb"] = p0_shifted + t_b * u
            else:
                p_open = _taubin_smooth_open_2x(seg_r, n_iters=16)
                if len(p_open) >= 6:
                    ch_o = SharedChain(0, p_open, 0, 1, False, np.zeros(len(p_open), dtype=bool))
                    st_pt, prs = fit_shared_chain(ch_o, tol=1.55)
                    q_pts = _sample_primitives_dense_2x(st_pt, prs, step_px=1.0)
                else:
                    q_pts = p_open
                sp["pts"] = _push_curve_clear_smooth(q_pts, n_sign, closed=False)

        # Restore acute polygon vertices blunted by morphological opening: drop any short (<= 28 subpx)
        # rounded tip stub sitting between two converging straight lines whose intersection is valid & clear!
        if len(seg_specs) >= 3:
            cleaned_specs: list[dict] = []
            skip_idx: set[int] = set()
            M_cur = len(seg_specs)
            for si in range(M_cur):
                sp = seg_specs[si]
                if sp["kind"] == "curve" and len(sp["seg_r"]) <= 28:
                    s_prev = seg_specs[(si - 1) % M_cur]
                    s_next = seg_specs[(si + 1) % M_cur]
                    if s_prev["kind"] == "line" and s_next["kind"] == "line":
                        u1, u2 = s_prev["u"], s_next["u"]
                        det = float(u1[0] * u2[1] - u1[1] * u2[0])
                        if abs(det) >= 0.25:
                            dp = s_next["p0"] - s_prev["p0"]
                            t1 = float((dp[0] * u2[1] - dp[1] * u2[0]) / det)
                            p_int = s_prev["p0"] + t1 * u1
                            mid_stub = sp["seg_r"][len(sp["seg_r"]) // 2]
                            dist_tip = float(np.hypot(p_int[0] - mid_stub[0], p_int[1] - mid_stub[1]))
                            if dist_tip <= 32.0:
                                ix = int(np.clip(round(p_int[0]), 0, bw2 - 1))
                                iy = int(np.clip(round(p_int[1]), 0, bh2 - 1))
                                if not bar_sub_2x[iy, ix]:
                                    skip_idx.add(si)
            for si, sp in enumerate(seg_specs):
                if si not in skip_idx:
                    cleaned_specs.append(sp)
            if cleaned_specs:
                seg_specs = cleaned_specs
                M = len(seg_specs)

        # Exact mathematical line-line corner intersections & smooth cosine-tapered line-curve joins!
        for si in range(M):
            s_prev = seg_specs[(si - 1) % M]
            s_curr = seg_specs[si]
            if s_prev["kind"] == "line" and s_curr["kind"] == "line":
                u1, u2 = s_prev["u"], s_curr["u"]
                det = float(u1[0] * u2[1] - u1[1] * u2[0])
                if abs(det) >= 0.25:
                    dp = s_curr["p0"] - s_prev["p0"]
                    t1 = float((dp[0] * u2[1] - dp[1] * u2[0]) / det)
                    p_int = s_prev["p0"] + t1 * u1
                    if float(np.hypot(p_int[0] - s_curr["raw_start"][0], p_int[1] - s_curr["raw_start"][1])) <= 32.0:
                        s_prev["pb"] = p_int
                        s_curr["pa"] = p_int
            elif s_prev["kind"] == "line" and s_curr["kind"] == "curve" and len(s_curr["pts"]) >= 2:
                c_pt = s_curr["pts"][0]
                t_p = float(np.dot(c_pt - s_prev["p0"], s_prev["u"]))
                p_proj = s_prev["p0"] + t_p * s_prev["u"]
                disp = p_proj - c_pt
                if float(np.hypot(disp[0], disp[1])) <= 8.0:
                    s_prev["pb"] = p_proj
                    K_b = min(18, max(2, len(s_curr["pts"]) // 2))
                    w_b = 0.5 * (1.0 + np.cos(np.pi * np.arange(K_b, dtype=np.float64) / float(K_b)))
                    s_curr["pts"][:K_b] = s_curr["pts"][:K_b] + w_b[:, None] * disp[None, :]
            elif s_prev["kind"] == "curve" and s_curr["kind"] == "line" and len(s_prev["pts"]) >= 2:
                c_pt = s_prev["pts"][-1]
                t_p = float(np.dot(c_pt - s_curr["p0"], s_curr["u"]))
                p_proj = s_curr["p0"] + t_p * s_curr["u"]
                disp = p_proj - c_pt
                if float(np.hypot(disp[0], disp[1])) <= 8.0:
                    s_curr["pa"] = p_proj
                    K_b = min(18, max(2, len(s_prev["pts"]) // 2))
                    w_b = 0.5 * (1.0 + np.cos(np.pi * np.arange(K_b, dtype=np.float64) / float(K_b)))
                    s_prev["pts"][-K_b:] = s_prev["pts"][-K_b:] + w_b[::-1, None] * disp[None, :]

        poly_parts: list[np.ndarray] = []
        for sp in seg_specs:
            if sp["kind"] == "line":
                poly_parts.append(np.vstack([sp["pa"], sp["pb"]]))
            else:
                poly_parts.append(sp["pts"])
        return np.vstack(poly_parts) if poly_parts else pts_raw

    out_mask = np.zeros((bh2, bw2), dtype=np.uint8)
    SHIFT = 4
    SCALE = float(1 << SHIFT)
    for idx_c, cnt in enumerate(cnts):
        parent = int(hier[idx_c, 3])
        if parent != -1:
            continue
        area_c = float(cv2.contourArea(cnt))
        if area_c < 400.0:
            continue
        pts_raw = cnt.reshape(-1, 2).astype(np.float64)
        poly_sm = _smooth_single_loop(pts_raw, is_hole=False)
        poly_fp = np.rint(poly_sm * SCALE).astype(np.int32).reshape(-1, 1, 2)
        cv2.fillPoly(out_mask, [poly_fp], 1, lineType=cv2.LINE_8, shift=SHIFT)

    for idx_c, cnt in enumerate(cnts):
        parent = int(hier[idx_c, 3])
        if parent == -1:
            continue
        area_c = float(cv2.contourArea(cnt))
        if area_c < 100.0:
            continue
        pts_raw = cnt.reshape(-1, 2).astype(np.float64)
        poly_sm = _smooth_single_loop(pts_raw, is_hole=True)
        poly_fp = np.rint(poly_sm * SCALE).astype(np.int32).reshape(-1, 1, 2)
        cv2.fillPoly(out_mask, [poly_fp], 0, lineType=cv2.LINE_8, shift=SHIFT)

    m_geom = out_mask > 0
    if int(m_geom.sum()) < int(0.65 * work.sum()):
        return work
    return m_geom


def _complete_parallel_outer_strokes_2x(
    m_ref: np.ndarray,
    bar_sub_2x: np.ndarray,
    s_ok: np.ndarray,
    v5_sub_2x: np.ndarray,
    d_model: np.ndarray,
    anchor_1x: np.ndarray,
    bbox_1x: tuple[int, int, int, int],
) -> tuple[np.ndarray, np.ndarray]:
    """0-MB Parallel-Offset Outer Stroke Completion (Route 3 geometric amodal completion).

    When a high-contrast core object / main outline (e.g. crisp typography black outline) carries a
    constant-width colored outer stroke (e.g. hot-pink letter rim) that locally *melts* into a
    same-hue region of the background gradient (`v5 ≈ 0`, `d_model` low):
      1. Measures the outer stroke's true constant Euclidean offset `w_stroke` relative to the
         100% unbroken Pass-1 anchor core across all clearly visible segments of the same stroke.
      2. Verifies tight width consistency (`IQR <= 3.5 subpx`) and color consistency (`d_to_stroke <= 22`
         Oklab against the confirmed visible stroke body) on any dipped cavity region inside `dist <= w_stroke`.
      3. Carves the dipped region cleanly along the EXACT mathematical parallel level set
         `dist(anchor_core) == w_stroke` (exact straight lines + concentric circular arcs!) and protects
         the completed stroke core in `bar_eff_2x` so Stage-3 World 1 restores an unbroken equal-width stroke!
    """
    H1, W1 = anchor_1x.shape
    y0, y1, x0, x1 = bbox_1x
    bh2, bw2 = m_ref.shape
    pad1 = 24
    py0, py1 = max(0, y0 - pad1), min(H1, y1 + pad1)
    px0, px1 = max(0, x0 - pad1), min(W1, x1 + pad1)
    pbh2, pbw2 = (py1 - py0) * 2, (px1 - px0) * 2
    oy2, ox2 = (y0 - py0) * 2, (x0 - px0) * 2

    anc_crop_1x = anchor_1x[py0:py1, px0:px1]
    if not anc_crop_1x.any():
        return m_ref, bar_sub_2x

    # Smooth 2x anchor core eliminates 1x blocky staircase so Euclidean level sets are silky smooth
    anc_2x_pad = (
        cv2.GaussianBlur(
            cv2.resize(anc_crop_1x.astype(np.float32), (pbw2, pbh2), interpolation=cv2.INTER_LINEAR),
            (5, 5),
            1.0,
        )
        >= 0.50
    )
    n_ac, acc, ast, _ = cv2.connectedComponentsWithStats(anc_2x_pad.astype(np.uint8), connectivity=4)
    if n_ac <= 1:
        return m_ref, bar_sub_2x

    # Voronoi ownership map: each cavity pixel knows its closest Pass-1 anchor component!
    _, nn_lbl = cv2.distanceTransformWithLabels(
        (~anc_2x_pad).astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_CCOMP,
    )
    # Build pixel-to-anchor-cid lookup via distance transform on `anc_2x_pad`
    dist_all_pad = cv2.distanceTransform((~anc_2x_pad).astype(np.uint8), cv2.DIST_L2, 5)
    dist_all = dist_all_pad[oy2 : oy2 + bh2, ox2 : ox2 + bw2]

    k3 = np.ones((3, 3), dtype=np.uint8)
    cav_edge = m_ref & (cv2.dilate((~m_ref).astype(np.uint8), k3) > 0)
    if not cav_edge.any():
        return m_ref, bar_sub_2x

    m_out = m_ref.copy()
    bar_out = bar_sub_2x.copy()
    for cid in range(1, n_ac):
        if int(ast[cid, cv2.CC_STAT_AREA]) < 600:
            continue
        ax0, ay0 = int(ast[cid, cv2.CC_STAT_LEFT]), int(ast[cid, cv2.CC_STAT_TOP])
        abw, abh = int(ast[cid, cv2.CC_STAT_WIDTH]), int(ast[cid, cv2.CC_STAT_HEIGHT])
        # Quick bbox proximity check against cavity ROI inside padded frame
        if (ax0 + abw + 26) < ox2 or (ax0 - 26) > (ox2 + bw2) or (ay0 + abh + 26) < oy2 or (ay0 - 26) > (oy2 + bh2):
            continue

        ak_pad = (acc == cid)
        dist_k_pad = cv2.distanceTransform((~ak_pad).astype(np.uint8), cv2.DIST_L2, 5)
        dist_k = dist_k_pad[oy2 : oy2 + bh2, ox2 : ox2 + bw2]

        # Rim pixels of `m_ref` whose closest anchor component is `A_k` (within 24 subpx)
        owns_k = (dist_k <= dist_all + 0.5) & (dist_k > 0.0) & (dist_k <= 24.0)
        rim_k = cav_edge & owns_k
        n_rim = int(rim_k.sum())
        if n_rim < 45:
            continue

        r_vals = dist_k[rim_k]
        # Direct single-border frames (no extra colored outer stroke) sit at r ~ 1.5-4.5 subpx -> skip immediately!
        if float(np.percentile(r_vals, 75)) < 6.5:
            continue

        # Clearly-observed outer-stroke rim pixels (`r in [6.5, 22.0]`, excluding melted inner dips)
        vis_rim = rim_k & (dist_k >= 6.5) & (dist_k <= 22.0)
        n_vis = int(vis_rim.sum())
        if n_vis < 40 or (n_vis / float(n_rim)) < 0.35:
            continue

        vr = dist_k[vis_rim]
        q25, q75 = float(np.percentile(vr, 25)), float(np.percentile(vr, 75))
        # Genuine constant-width outer stroke has tight thickness IQR (`<= 3.8 subpx`)!
        if (q75 - q25) > 3.8:
            continue

        w_stroke = float(np.percentile(vr, 68))
        if w_stroke < 7.0 or w_stroke > 20.0:
            continue
        # Refine `w_stroke` directly onto the crisp outer V5 ridge peak along visible stroke flanks so
        # completed corners join straight V5-locked stems with 0.0-subpx step!
        v5_outer = owns_k & (dist_k >= 0.58 * w_stroke) & (dist_k <= w_stroke + 1.5) & (v5_sub_2x >= 0.62)
        if int(v5_outer.sum()) >= 30:
            w_v5 = float(np.median(dist_k[v5_outer]))
            if abs(w_v5 - w_stroke) <= 3.0 and 6.5 <= w_v5 <= 20.0:
                w_stroke = w_v5

        # Measure characteristic Oklab color of the confirmed visible outer stroke body
        band_vis = owns_k & (~m_ref) & (dist_k >= 0.45 * w_stroke) & (dist_k <= 0.85 * w_stroke)
        if int(band_vis.sum()) < 80:
            continue
        c_stroke_ok = np.median(s_ok[band_vis], axis=0)
        d_to_stroke = np.linalg.norm(s_ok - c_stroke_ok[None, None, :], axis=2)

        # Restrict completion strictly within continuation reach (<= 180 subpx) of confirmed visible stroke segments!
        dist_from_vis = cv2.distanceTransform((~vis_rim).astype(np.uint8), cv2.DIST_L2, 5)
        near_vis = dist_from_vis <= 180.0

        # Exact mathematical parallel level-set shells around unbroken anchor `A_k`
        shell_full = owns_k & (dist_k <= w_stroke) & near_vis
        shell_core = owns_k & (dist_k <= max(2.0, w_stroke - 1.2)) & near_vis

        dipped = m_out & shell_full
        if not dipped.any():
            continue

        # Verify each connected dipped component carries genuine stroke color (prevents false carve on
        # directional drop shadows or non-stroked sides!), then carve cleanly along the exact level set!
        n_dc, dcc, dst, _ = cv2.connectedComponentsWithStats(dipped.astype(np.uint8), connectivity=8)
        completed_any = False
        for dcid in range(1, n_dc):
            if int(dst[dcid, cv2.CC_STAT_AREA]) < 12:
                continue
            dm_c = (dcc == dcid)
            # Sample outer half of dipped patch (above dark inner AA) to verify stroke hue continuity
            dm_outer = dm_c & (dist_k >= 0.42 * w_stroke)
            samp_m = dm_outer if int(dm_outer.sum()) >= 8 else dm_c
            if float(np.median(d_to_stroke[samp_m])) <= 22.0:
                m_out[dm_c] = False
                # Protect the completed stroke core locally so vector contour stays cleanly at `dist_k == w_stroke`!
                near_dip = cv2.dilate(dm_c.astype(np.uint8), np.ones((25, 25), dtype=np.uint8)) > 0
                bar_out |= shell_core & near_dip
                completed_any = True
        if completed_any:
            # Also protect confirmed visible stroke core along `vis_rim` so transition from visible to
            # completed corner is 100% seamless equal-width parallel!
            near_vr = cv2.dilate(vis_rim.astype(np.uint8), np.ones((19, 19), dtype=np.uint8)) > 0
            bar_out |= shell_core & near_vr

    return m_out, bar_out


def _refine_cavity_mask_2x_pre_stage3(
    cav: AlphaOverlayCavity,
    ref_2x: np.ndarray,
    v5_bnd_1x: np.ndarray,
    barrier_flat_1x: np.ndarray,
    anchor_1x: np.ndarray | None = None,
) -> None:
    """Refine `cav.m_2x` BEFORE Stage 3 into CAD-crisp straight lines + smooth curves with conservative guard.

    1. Clear-border carve-back: peels from outside inward any pixel violating the cavity's 2-layer
       physics (`d_model > 6.0` Oklab) OR overlapping `barrier_flat_1x` (text, black outlines, colored
       strokes, thin border frames).
    2. V5-halted flush expansion strictly inside true cavity physics (recovers raw boundary near frame).
    3. Geometric line-first + smooth arc/Bezier contour regularization with strict conservative inward
       clamp ("less is safer than more": 0% border stealing, 0 jagged teeth, laser-straight edges!).
    4. Extrapolates `alpha_clean_2x`, `sdrop_sm_2x`, `palm_2x_init` onto any newly flushed rim pixels
       and keeps `cav.cm_1x` synced 1-to-1 with `cav.m_2x`.
    """
    y0, y1, x0, x1 = cav.bbox_1x
    y0_2, y1_2, x0_2, x1_2 = y0 * 2, y1 * 2, x0 * 2, x1 * 2
    bh2, bw2 = y1_2 - y0_2, x1_2 - x0_2
    ref_sub = ref_2x[y0_2:y1_2, x0_2:x1_2]
    v5_sub_2x = cv2.resize(
        v5_bnd_1x[y0:y1, x0:x1].astype(np.float32), (bw2, bh2), interpolation=cv2.INTER_LINEAR,
    )
    bar_sub_2x = (
        cv2.resize(
            barrier_flat_1x[y0:y1, x0:x1].astype(np.uint8), (bw2, bh2), interpolation=cv2.INTER_NEAREST,
        )
        > 0
    )

    k3 = np.ones((3, 3), dtype=np.uint8)
    g_ok = srgb_to_toe_oklab(np.clip(cav.G_2x, 0.0, 255.0).astype(np.uint8)).astype(np.float32) * 100.0
    m_pred_rgb = np.clip(cav.G_2x - cav.dc_row[:, None, :], 0.0, 255.0).astype(np.uint8)
    m_ok = srgb_to_toe_oklab(m_pred_rgb).astype(np.float32) * 100.0
    s_ok = srgb_to_toe_oklab(ref_sub).astype(np.float32) * 100.0
    d_sky = np.linalg.norm(s_ok - g_ok, axis=2)
    d_model = np.minimum(d_sky, np.linalg.norm(s_ok - m_ok, axis=2))

    # 1. Clear-border carve-back from outside inward
    m_core = cav.m_2x.copy()
    foreign_px = (d_model > 6.0) | bar_sub_2x
    for _ in range(12):
        peel = m_core & foreign_px & (cv2.dilate((~m_core).astype(np.uint8), k3) > 0)
        if not peel.any():
            break
        m_core[peel] = False

    # 2. V5-halted flush expansion strictly inside true cavity physics (closes 1-2 subpx moat & border-touching
    #    motif tips while NEVER crossing `bar_sub_2x` or foreign-color strokes `d_model > 5.8`!)
    m_ref = m_core.copy()
    allow_exp = (~bar_sub_2x) & (
        ((v5_sub_2x < 0.52) & (d_model <= 5.8))
        | ((v5_sub_2x < 0.72) & (d_sky <= 3.8))
        | (d_model <= 3.8)
    )
    for _ in range(8):
        step = (cv2.dilate(m_ref.astype(np.uint8), k3) > 0) & (~m_ref) & allow_exp
        if not step.any():
            break
        m_ref |= step

    # 3. Gentle perimeter micro-notch closure strictly inside valid cavity physics
    closed_m = cv2.morphologyEx(m_ref.astype(np.uint8), cv2.MORPH_CLOSE, k3) > 0
    m_ref |= closed_m & (~bar_sub_2x) & (d_model <= 6.2) & (v5_sub_2x < 0.65)

    # Keep only the main connected component(s) >= 400 subpx (drops any detached 2-subpx boundary speck)
    n_mc, mcc, mst, _ = cv2.connectedComponentsWithStats(m_ref.astype(np.uint8), connectivity=4)
    if n_mc > 2:
        keep_m = np.zeros_like(m_ref)
        for cid_m in range(1, n_mc):
            if int(mst[cid_m, cv2.CC_STAT_AREA]) >= 400:
                keep_m |= (mcc == cid_m)
        if keep_m.any():
            m_ref = keep_m

    # 3a. 0-MB Parallel-Offset Outer Stroke Completion (restores exact equal-width parallel curves across
    #     same-hue melted gradient corners such as pink letter strokes blending into pink sunset skies!)
    bar_eff_2x = bar_sub_2x
    if anchor_1x is not None and anchor_1x.any():
        m_ref, bar_eff_2x = _complete_parallel_outer_strokes_2x(
            m_ref, bar_sub_2x, s_ok, v5_sub_2x, d_model, anchor_1x, cav.bbox_1x,
        )

    # 3b. Geometric straight-line & smooth-curve contour regularization + conservative inward clamp!
    m_ref = _regularize_cavity_contour_2x(m_ref, bar_eff_2x, d_model, v5_sub_2x)

    # 4. Extrapolate alpha/sdrop/palm onto any newly flushed 1-4 subpx border rim
    rim_added = m_ref & (~m_core)
    if rim_added.any() and m_core.any():
        _, nn_lbl = cv2.distanceTransformWithLabels(
            (~m_core).astype(np.uint8), cv2.DIST_L2, 3, labelType=cv2.DIST_LABEL_PIXEL,
        )
        cy_c, cx_c = np.where(m_core)
        ry_a, rx_a = np.where(rim_added)
        lbls_a = nn_lbl[ry_a, rx_a] - 1
        ok_a = (lbls_a >= 0) & (lbls_a < len(cy_c))
        cav.alpha_clean_2x = cav.alpha_clean_2x.copy()
        cav.sdrop_sm_2x = cav.sdrop_sm_2x.copy()
        cav.palm_2x_init = cav.palm_2x_init.copy()
        cav.alpha_clean_2x[ry_a[ok_a], rx_a[ok_a]] = cav.alpha_clean_2x[cy_c[lbls_a[ok_a]], cx_c[lbls_a[ok_a]]]
        cav.sdrop_sm_2x[ry_a[ok_a], rx_a[ok_a]] = cav.sdrop_sm_2x[cy_c[lbls_a[ok_a]], cx_c[lbls_a[ok_a]]]
        cav.palm_2x_init[ry_a[ok_a], rx_a[ok_a]] = cav.palm_2x_init[cy_c[lbls_a[ok_a]], cx_c[lbls_a[ok_a]]]

    cav.m_2x = m_ref
    # Keep 1x cavity mask synced cleanly with refined 2x mask
    cm_new = np.zeros_like(cav.cm_1x)
    cm_new[y0:y1, x0:x1] = (
        cv2.resize(m_ref.astype(np.float32), (x1 - x0, y1 - y0), interpolation=cv2.INTER_AREA) >= 0.50
    )
    cav.cm_1x = cm_new


def detect_and_decompose_alpha_overlays_2x(
    rgb_1x: np.ndarray,
    v5_bnd_1x: np.ndarray,
    *,
    trans_1x: np.ndarray | None = None,
    min_region_area_px: float = 0.0,
    sr_2x: np.ndarray | None = None,
) -> list[AlphaOverlayCavity]:
    """Detect and physically decompose all verified translucent-motif-over-gradient cavities at 2x.

    Fast early exit (<30 ms) when no broad smooth-gradient cavity exists, and returns `[]` with
    ZERO modification to regular cel/anime/flat/pure-gradient illustrations.
    """
    candidates, barrier_flat_1x, anchor_1x = _find_candidate_gradient_cavities_1x(
        rgb_1x, v5_bnd_1x, trans_1x=trans_1x, return_barriers=True, return_anchors=True,
    )
    if not candidates:
        return []

    H1, W1 = rgb_1x.shape[:2]
    # Light edge-preserving bilateral on 1x strips +-1.5 JPEG dust while keeping needle tips razor sharp!
    rgb_clean_1x = cv2.bilateralFilter(rgb_1x, d=5, sigmaColor=7.0, sigmaSpace=1.8)
    rgb_clean_2x = cv2.resize(rgb_clean_1x, (W1 * 2, H1 * 2), interpolation=cv2.INTER_LANCZOS4).astype(np.float32)

    verified: list[AlphaOverlayCavity] = []
    for cid, cm_1x in candidates:
        cav = _decompose_and_verify_cavity_2x(
            cid, rgb_1x, rgb_clean_2x, cm_1x, min_region_area_px=min_region_area_px,
        )
        if cav is not None:
            cav.cavity_id = len(verified) + 1
            verified.append(cav)

    # Multi-cavity scene polarity coherence: when >=2 verified cavities are cut from the same
    # background gradient palette (e.g. split letters 'V' & 'I' over one sunset), enforce consistent
    # dark-vs-bright overlay polarity so a densely covered cavity (>60% motif) never inverts into slivers!
    if len(verified) >= 2:
        luma_votes = [float(np.mean(c.dc_row)) for c in verified]
        pos_cnt = sum(1 for v in luma_votes if v > 2.0)
        neg_cnt = sum(1 for v in luma_votes if v < -2.0)
        if pos_cnt != neg_cnt and (pos_cnt >= 2 or neg_cnt >= 2):
            dom_sign = 1.0 if pos_cnt > neg_cnt else -1.0
            for idx_c, cav in enumerate(verified):
                if float(np.mean(cav.dc_row)) * dom_sign < -2.0:
                    re_cav = _decompose_and_verify_cavity_2x(
                        cav.cavity_id,
                        rgb_1x,
                        rgb_clean_2x,
                        cav.cm_1x,
                        min_region_area_px=min_region_area_px,
                        forced_luma_sign=dom_sign,
                    )
                    if re_cav is not None:
                        re_cav.cavity_id = cav.cavity_id
                        verified[idx_c] = re_cav

    # Pre-Stage-3 native 2x rim refinement: ensures 0% clear-border / text-stroke leakage AND flush
    # cavity-to-border fit BEFORE World-1 Stage 3 ever executes!
    ref_2x = sr_2x if (sr_2x is not None and sr_2x.shape[:2] == (H1 * 2, W1 * 2)) else np.clip(rgb_clean_2x, 0.0, 255.0).astype(np.uint8)
    for cav in verified:
        _refine_cavity_mask_2x_pre_stage3(cav, ref_2x, v5_bnd_1x, barrier_flat_1x, anchor_1x=anchor_1x)
    return verified


def _snap_cavity_mask_to_border_rim_2x(
    m_2x: np.ndarray,
    G_2x: np.ndarray,
    dc_row: np.ndarray,
    reg_2x_full: np.ndarray,
    sr_sub: np.ndarray,
    v5_bnd_1x: np.ndarray,
    bbox_1x: tuple[int, int, int, int],
    *,
    max_expand_2x: int = 4,
) -> np.ndarray:
    """Protect existing clear borders/strokes and absorb ONLY true interior leftover rim slivers/beads.

    1. Clear-border carve-back: peels back any outer-rim pixels of `m_2x` whose restored color `sr_sub`
       deviates from the cavity's 2-layer physics (`d_model > 6.5` Oklab from both `G_2x` and `G_2x - dc_row`),
       guaranteeing colored letter strokes (e.g. hot-pink stroke under 'J') & frame borders stay 100% intact.
    2. V5-halted inward rim snap + trapped bead/sliver absorption strictly gated by `d_model <= 6.5` so
       1-2 subpx leftover cavity fringe strips & bead chains vanish without ever eating crisp borders.
    """
    y0, y1, x0, x1 = bbox_1x
    y0_2, y1_2, x0_2, x1_2 = y0 * 2, y1 * 2, x0 * 2, x1 * 2
    reg_sub = reg_2x_full[y0_2:y1_2, x0_2:x1_2]
    v5_sub_2x = cv2.resize(
        v5_bnd_1x[y0:y1, x0:x1].astype(np.float32),
        (x1_2 - x0_2, y1_2 - y0_2),
        interpolation=cv2.INTER_LINEAR,
    )

    k3 = np.ones((3, 3), dtype=np.uint8)
    g_ok = srgb_to_toe_oklab(np.clip(G_2x, 0.0, 255.0).astype(np.uint8)).astype(np.float32) * 100.0
    m_pred_rgb = np.clip(G_2x - dc_row[:, None, :], 0.0, 255.0).astype(np.uint8)
    m_ok = srgb_to_toe_oklab(m_pred_rgb).astype(np.float32) * 100.0
    s_ok = srgb_to_toe_oklab(sr_sub).astype(np.float32) * 100.0
    d_sky = np.linalg.norm(s_ok - g_ok, axis=2)
    d_model = np.minimum(d_sky, np.linalg.norm(s_ok - m_ok, axis=2))

    # 1. Clear-border carve-back: peel back any outer-rim pixels of `m_2x` that belong to a foreign
    #    crisp border/outline (`d_model > 6.5` Oklab), strictly from the outside inward!
    m_clean = m_2x.copy()
    foreign_px = d_model > 6.5
    for _ in range(10):
        peel = m_clean & foreign_px & (cv2.dilate((~m_clean).astype(np.uint8), k3) > 0)
        if not peel.any():
            break
        m_clean[peel] = False

    # 2. Small V5-guarded outward reach strictly inside true cavity-color pixels (`d_model <= 6.5`)!
    reach = m_clean.copy()
    for _ in range(max(1, int(max_expand_2x))):
        step = (cv2.dilate(reach.astype(np.uint8), k3) > 0) & (~reach)
        inner_ok = ((v5_sub_2x < 0.55) & (d_model <= 6.5)) | ((v5_sub_2x < 0.75) & (d_sky <= 4.0))
        reach |= step & inner_ok

    rim_cand = reach & (~m_clean)
    snapped = m_clean.copy()
    if rim_cand.any():
        cand_rids = np.unique(reg_sub[rim_cand])
        n_tot_r = int(reg_2x_full.max()) + 1
        tot_area = np.bincount(reg_2x_full.ravel(), minlength=n_tot_r)
        in_reach_area = np.bincount(reg_sub[reach].ravel(), minlength=n_tot_r)

        absorb_lut = np.zeros(n_tot_r, dtype=bool)
        any_abs = False
        for r in cand_rids.tolist():
            if tot_area[r] <= 0:
                continue
            frac_in = float(in_reach_area[r]) / float(tot_area[r])
            if frac_in >= 0.70:
                rm_r = rim_cand & (reg_sub == r)
                if rm_r.any() and float(np.median(d_model[rm_r])) <= 6.5:
                    absorb_lut[r] = True
                    any_abs = True

        if any_abs:
            eligible = rim_cand & absorb_lut[reg_sub] & (((v5_sub_2x < 0.52) & (d_model <= 6.5)) | ((v5_sub_2x < 0.75) & (d_sky <= 4.0)))
            for _ in range(max(1, int(max_expand_2x))):
                step = (cv2.dilate(snapped.astype(np.uint8), k3) > 0) & (~snapped) & eligible
                if not step.any():
                    break
                snapped |= step

    # 3. Absorb ONLY trapped true-interior rim beads & razor-thin leftover cavity slivers (`d_model <= 6.5`),
    #    NEVER touching crisp foreign-color letter outlines or thick border frames!
    rim_band = (cv2.dilate(snapped.astype(np.uint8), np.ones((11, 11), dtype=np.uint8)) > 0) & (~snapped)
    if rim_band.any():
        bh2, bw2 = snapped.shape
        rim_rids = np.unique(reg_sub[rim_band])
        for r in rim_rids.tolist():
            out_r = (reg_sub == r) & (~snapped)
            n_rc, rcc, rst, _ = cv2.connectedComponentsWithStats(out_r.astype(np.uint8), connectivity=4)
            for cid_r in range(1, n_rc):
                ca = int(rst[cid_r, cv2.CC_STAT_AREA])
                if ca > 600:
                    continue
                rx0 = int(rst[cid_r, cv2.CC_STAT_LEFT])
                ry0 = int(rst[cid_r, cv2.CC_STAT_TOP])
                rbw = int(rst[cid_r, cv2.CC_STAT_WIDTH])
                rbh = int(rst[cid_r, cv2.CC_STAT_HEIGHT])
                if rx0 == 0 or ry0 == 0 or (rx0 + rbw) >= bw2 or (ry0 + rbh) >= bh2:
                    continue
                cm = (rcc[ry0 : ry0 + rbh, rx0 : rx0 + rbw] == cid_r)
                if float(np.median(d_model[ry0 : ry0 + rbh, rx0 : rx0 + rbw][cm])) > 6.5:
                    continue
                py0, py1 = max(0, ry0 - 1), min(bh2, ry0 + rbh + 1)
                px0, px1 = max(0, rx0 - 1), min(bw2, rx0 + rbw + 1)
                cm_pad = np.zeros((py1 - py0, px1 - px0), dtype=np.uint8)
                cm_pad[ry0 - py0 : ry0 - py0 + rbh, rx0 - px0 : rx0 - px0 + rbw] = cm.astype(np.uint8)
                dil_pad = (cv2.dilate(cm_pad, k3) > 0) & (cm_pad == 0)
                touch_cav = dil_pad & snapped[py0:py1, px0:px1]
                if not touch_cav.any():
                    continue
                is_bead = ca <= 96
                is_sliver = False
                if not is_bead:
                    dt_c = cv2.distanceTransform(cm.astype(np.uint8), cv2.DIST_L2, 5)
                    frac_rim = float(rim_band[ry0 : ry0 + rbh, rx0 : rx0 + rbw][cm].mean())
                    is_sliver = float(dt_c.max()) <= 2.4 and frac_rim >= 0.90
                if not (is_bead or is_sliver):
                    continue
                c_ok = np.median(s_ok[ry0 : ry0 + rbh, rx0 : rx0 + rbw][cm], axis=0)
                cav_ok = np.median(s_ok[py0:py1, px0:px1][touch_cav], axis=0)
                d_cav = float(np.linalg.norm(c_ok - cav_ok))
                touch_ext = dil_pad & (~snapped[py0:py1, px0:px1])
                if touch_ext.any():
                    ext_ok = np.median(s_ok[py0:py1, px0:px1][touch_ext], axis=0)
                    d_ext = float(np.linalg.norm(c_ok - ext_ok))
                else:
                    d_ext = 999.0
                if d_cav <= d_ext + 1.5:
                    snapped[ry0 : ry0 + rbh, rx0 : rx0 + rbw] |= cm

    return snapped


def _cleanup_post_injection_rim_beads_2x(
    out_reg: np.ndarray,
    reg_pal_list: list[int],
    out_hexes: list[str],
    sr_2x: np.ndarray,
    cav_mask_full: np.ndarray,
    d_model_full: np.ndarray | None = None,
) -> None:
    """Eliminate ONLY tiny trapped rim beads (`<= 48 subpx`) or true-cavity leftover slivers (`d_model <= 6.5`).

    Strictly preserves all crisp Stage-3 colored letter outlines and borders (`d_model > 6.5` or `ca > 48`)!
    """
    if not cav_mask_full.any():
        return
    h2, w2 = out_reg.shape
    k3 = np.ones((3, 3), dtype=np.uint8)
    rim_band = (cv2.dilate(cav_mask_full.astype(np.uint8), np.ones((11, 11), dtype=np.uint8)) > 0) & (~cav_mask_full)
    if not rim_band.any():
        return

    ys_c, xs_c = np.where(rim_band)
    by0, by1 = max(0, int(ys_c.min()) - 8), min(h2, int(ys_c.max()) + 9)
    bx0, bx1 = max(0, int(xs_c.min()) - 8), min(w2, int(xs_c.max()) + 9)
    reg_box = out_reg[by0:by1, bx0:bx1]
    cav_box = cav_mask_full[by0:by1, bx0:bx1]
    rim_box = rim_band[by0:by1, bx0:bx1]
    sr_box = sr_2x[by0:by1, bx0:bx1]
    dm_box = d_model_full[by0:by1, bx0:bx1] if d_model_full is not None else None
    bh, bw = reg_box.shape

    pal_rgb = np.array(
        [[int(hx[1:3], 16), int(hx[3:5], 16), int(hx[5:7], 16)] for hx in out_hexes],
        dtype=np.uint8,
    )
    pal_ok = srgb_to_toe_oklab(pal_rgb.reshape(-1, 1, 3)).reshape(-1, 3).astype(np.float32) * 100.0
    reg_pal_arr = np.asarray(reg_pal_list, dtype=np.int32)

    for _ in range(2):
        changed = False
        rim_rids = np.unique(reg_box[rim_box])
        for r in rim_rids.tolist():
            out_r = (reg_box == r) & (~cav_box)
            n_rc, rcc, rst, _ = cv2.connectedComponentsWithStats(out_r.astype(np.uint8), connectivity=4)
            for cid_r in range(1, n_rc):
                ca = int(rst[cid_r, cv2.CC_STAT_AREA])
                if ca > 600:
                    continue
                rx0 = int(rst[cid_r, cv2.CC_STAT_LEFT])
                ry0 = int(rst[cid_r, cv2.CC_STAT_TOP])
                rbw = int(rst[cid_r, cv2.CC_STAT_WIDTH])
                rbh = int(rst[cid_r, cv2.CC_STAT_HEIGHT])
                if rx0 == 0 or ry0 == 0 or (rx0 + rbw) >= bw or (ry0 + rbh) >= bh:
                    continue
                cm = (rcc[ry0 : ry0 + rbh, rx0 : rx0 + rbw] == cid_r)
                py0, py1 = max(0, ry0 - 1), min(bh, ry0 + rbh + 1)
                px0, px1 = max(0, rx0 - 1), min(bw, rx0 + rbw + 1)
                cm_pad = np.zeros((py1 - py0, px1 - px0), dtype=np.uint8)
                cm_pad[ry0 - py0 : ry0 - py0 + rbh, rx0 - px0 : rx0 - px0 + rbw] = cm.astype(np.uint8)
                dil_pad = (cv2.dilate(cm_pad, k3) > 0) & (cm_pad == 0)
                if not (dil_pad & cav_box[py0:py1, px0:px1]).any():
                    continue
                med_dm = float(np.median(dm_box[ry0 : ry0 + rbh, rx0 : rx0 + rbw][cm])) if dm_box is not None else 0.0
                is_bead = ca <= 48 and med_dm <= 8.5
                dt_c = cv2.distanceTransform(np.pad(cm.astype(np.uint8), 1), cv2.DIST_L2, 5)[1:-1, 1:-1]
                dt_max = float(dt_c.max())
                frac_rim = float(rim_box[ry0 : ry0 + rbh, rx0 : rx0 + rbw][cm].mean())
                is_sliver = (not is_bead) and med_dm <= 6.5 and dt_max <= 2.4 and frac_rim >= 0.90

                nbr_rids_all = reg_box[py0:py1, px0:px1][dil_pad]
                nbr_rids = [nr for nr in np.unique(nbr_rids_all).tolist() if nr != r]
                if not nbr_rids:
                    continue
                sr_med = np.median(sr_box[ry0 : ry0 + rbh, rx0 : rx0 + rbw][cm], axis=0).astype(np.uint8)
                c_ok = srgb_to_toe_oklab(sr_med.reshape(1, 1, 3)).reshape(3).astype(np.float32) * 100.0

                # Also detect thin optical AA transition slivers / semi-circular edge blisters sandwiched
                # between an exterior border `B` and the cavity `C` (color lies along linear segment B--C
                # OR tiny semi-circular same-hue bleb on `B`!). NEVER matches distinct colored strokes!
                is_aa_blister = False
                preferred_nr: int | None = None
                if (not is_bead) and (not is_sliver) and ca <= 260 and dt_max <= 3.6 and frac_rim >= 0.72:
                    cav_nbrs = nbr_rids_all[cav_box[py0:py1, px0:px1][dil_pad]]
                    ext_nbrs = nbr_rids_all[~cav_box[py0:py1, px0:px1][dil_pad]]
                    cav_nbrs = cav_nbrs[cav_nbrs != r]
                    ext_nbrs = ext_nbrs[ext_nbrs != r]
                    if len(cav_nbrs) > 0 and len(ext_nbrs) > 0:
                        u_cn, c_cn = np.unique(cav_nbrs, return_counts=True)
                        u_en, c_en = np.unique(ext_nbrs, return_counts=True)
                        r_cav = int(u_cn[int(np.argmax(c_cn))])
                        r_ext = int(u_en[int(np.argmax(c_en))])
                        cav_touch_m = dil_pad & cav_box[py0:py1, px0:px1]
                        cav_loc_rgb = np.median(sr_box[py0:py1, px0:px1][cav_touch_m], axis=0).astype(np.uint8)
                        ok_cav = srgb_to_toe_oklab(cav_loc_rgb.reshape(1, 1, 3)).reshape(3).astype(np.float32) * 100.0
                        ok_ext = pal_ok[reg_pal_arr[r_ext]]
                        ab = ok_cav - ok_ext
                        ab_len = float(np.linalg.norm(ab))
                        if ab_len >= 10.0:
                            t_proj = float(np.dot(c_ok - ok_ext, ab)) / (ab_len * ab_len)
                            proj_pt = ok_ext + np.clip(t_proj, 0.0, 1.0) * ab
                            d_perp = float(np.linalg.norm(c_ok - proj_pt))
                            if 0.02 <= t_proj <= 0.98 and d_perp <= 7.5:
                                is_aa_blister = True
                                preferred_nr = r_cav if t_proj >= 0.58 else r_ext
                        if (not is_aa_blister) and ca <= 130 and dt_max <= 3.6:
                            d_ext = float(np.linalg.norm(c_ok - ok_ext))
                            d_cav = float(np.linalg.norm(c_ok - ok_cav))
                            if min(d_ext, d_cav) <= 16.5:
                                is_aa_blister = True
                                preferred_nr = r_cav if (d_cav + 1.0 < d_ext and med_dm <= 9.5) else r_ext

                if not (is_bead or is_sliver or is_aa_blister):
                    continue
                if preferred_nr is not None:
                    best_nr = preferred_nr
                else:
                    best_nr = min(nbr_rids, key=lambda nr: float(np.linalg.norm(pal_ok[reg_pal_arr[nr]] - c_ok)))
                reg_box[ry0 : ry0 + rbh, rx0 : rx0 + rbw][cm] = best_nr
                changed = True
        if not changed:
            break
    out_reg[by0:by1, bx0:bx1] = reg_box


def apply_alpha_overlays_solid_2x(
    reg_2x: np.ndarray,
    reg_pal: np.ndarray,
    pal_hexes: list[str],
    sr_2x: np.ndarray,
    v5_bnd_1x: np.ndarray,
    cavities: list[AlphaOverlayCavity],
    *,
    max_grad_steps: int = 8,
    min_region_area_px: float = 0.0,
    pre_masked: bool = False,
) -> tuple[np.ndarray, np.ndarray, list[str], np.ndarray, np.ndarray]:
    """Partition verified super-gradient cavities strictly on `G_2x` + 2x alpha and union into Solid planar map.

    When `pre_masked=True`, World 1 (`~cavity_union_2x`) was already partitioned independently with the
    cavities masked out, so World 2 writes EXCLUSIVELY inside `cav.m_2x` (zero World-1 overwrite!).
    Output remains a 100% single-layer, zero-overlap, exact-T-junction planar segmentation compatible
    with Lumina Layer Studio (`lumina` profile), auto-matting, colored outer borders, and C++/Python parity.
    """
    if not cavities:
        return reg_2x, reg_pal, pal_hexes, sr_2x, v5_bnd_1x

    h2, w2 = reg_2x.shape
    out_reg = reg_2x.copy()
    reg_pal_list = reg_pal.tolist()
    out_hexes = list(pal_hexes)
    hex_to_pidx = {hx.lower(): i for i, hx in enumerate(out_hexes)}
    out_sr = sr_2x.copy()
    out_v5 = v5_bnd_1x.copy()
    k3 = np.ones((3, 3), dtype=np.uint8)
    k5 = np.ones((5, 5), dtype=np.uint8)
    min_blob_2x = max(100, int(round(max(0.0, float(min_region_area_px)) * 4.0)))

    def _get_pidx(col_u8: np.ndarray) -> int:
        hx = f"#{int(col_u8[0]):02x}{int(col_u8[1]):02x}{int(col_u8[2]):02x}"
        p = hex_to_pidx.get(hx)
        if p is None:
            p = len(out_hexes)
            out_hexes.append(hx)
            hex_to_pidx[hx] = p
        return p

    for cav in cavities:
        y0, y1, x0, x1 = cav.bbox_1x
        y0_2, y1_2, x0_2, x1_2 = y0 * 2, y1 * 2, x0 * 2, x1 * 2
        bh2, bw2 = y1_2 - y0_2, x1_2 - x0_2
        G_2x = cav.G_2x
        alpha_clean_2x = cav.alpha_clean_2x
        sdrop_sm_2x = cav.sdrop_sm_2x
        palm_2x_init = cav.palm_2x_init
        dc_row = cav.dc_row
        # When `pre_masked=True`, `cav.m_2x` was already refined & locked BEFORE World-1 Stage 3!
        # Otherwise (legacy caller), run post-hoc clear-border carve-back + rim snap.
        m_2x_core = cav.m_2x
        if pre_masked:
            m_2x = m_2x_core
        else:
            m_2x = _snap_cavity_mask_to_border_rim_2x(
                m_2x_core, G_2x, dc_row, reg_2x, sr_2x[y0_2:y1_2, x0_2:x1_2], v5_bnd_1x, cav.bbox_1x,
            )
        E_2x = cav.E_2x
        has_fade = cav.has_fade

        # Extrapolate `alpha_clean_2x` & `sdrop_sm_2x` cleanly across any newly snapped 2-4 subpx rim strip
        # so palm fronds reaching the border stay unbroken right up to the border edge!
        rim_added = m_2x & (~m_2x_core)
        if rim_added.any():
            _, nn_lbl = cv2.distanceTransformWithLabels((~m_2x_core).astype(np.uint8), cv2.DIST_L2, 3, labelType=cv2.DIST_LABEL_PIXEL)
            cy_c, cx_c = np.where(m_2x_core)
            ry_a, rx_a = np.where(rim_added)
            lbls_a = nn_lbl[ry_a, rx_a] - 1
            ok_a = (lbls_a >= 0) & (lbls_a < len(cy_c))
            alpha_clean_2x = alpha_clean_2x.copy()
            sdrop_sm_2x = sdrop_sm_2x.copy()
            palm_2x_init = palm_2x_init.copy()
            alpha_clean_2x[ry_a[ok_a], rx_a[ok_a]] = alpha_clean_2x[cy_c[lbls_a[ok_a]], cx_c[lbls_a[ok_a]]]
            sdrop_sm_2x[ry_a[ok_a], rx_a[ok_a]] = sdrop_sm_2x[cy_c[lbls_a[ok_a]], cx_c[lbls_a[ok_a]]]
            palm_2x_init[ry_a[ok_a], rx_a[ok_a]] = palm_2x_init[cy_c[lbls_a[ok_a]], cx_c[lbls_a[ok_a]]]

        # 1. Silky sweeping 3D Oklab gradient bands strictly on unobstructed G_2x
        G_u8 = np.clip(G_2x, 0.0, 255.0).astype(np.uint8)
        G_ok = srgb_to_toe_oklab(G_u8).astype(np.float32) * 100.0
        pts = G_ok[m_2x]
        span = float(np.linalg.norm(np.percentile(pts, 98, axis=0) - np.percentile(pts, 2, axis=0)))
        K_max = max(2, int(max_grad_steps))
        K = K_max if span >= 40.0 else int(np.clip(round(span / 6.5), 2, K_max))

        cv2.setRNGSeed(42)
        samp = np.ascontiguousarray(pts[:: max(1, len(pts) // 25000)], dtype=np.float32)
        crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 50, 0.04)
        _, _, centers = cv2.kmeans(samp, K, None, crit, 4, cv2.KMEANS_PP_CENTERS)
        d2 = np.sum((pts[:, None, :] - centers[None, :, :]) ** 2, axis=2)
        band_raw = np.full((bh2, bw2), -1, dtype=np.int32)
        band_raw[m_2x] = np.argmin(d2, axis=1).astype(np.int32)

        oh = np.zeros((bh2, bw2, K), dtype=np.float32)
        for ki in range(K):
            oh[:, :, ki] = cv2.GaussianBlur(((band_raw == ki) & m_2x).astype(np.float32), (17, 17), 4.0)
        band_2x = np.argmax(oh, axis=2).astype(np.int32)

        # 2. Local 2D-envelope normalized skirt (prevents premature gnawing 10px before band curve!)
        env_denom = np.clip(E_2x, 5.8, 55.0)
        alpha_2d_raw = np.clip(sdrop_sm_2x / env_denom, -0.25, 1.35) * m_2x
        w_skirt = np.clip((10.5 - E_2x) / 3.5, 0.0, 1.0)
        alpha_unified = (1.0 - w_skirt) * alpha_clean_2x + w_skirt * np.maximum(alpha_clean_2x, alpha_2d_raw)

        cand_ext = (alpha_unified >= 0.46) & (sdrop_sm_2x >= 3.0) & m_2x
        n_cc, cc, _, _ = cv2.connectedComponentsWithStats(cand_ext.astype(np.uint8), connectivity=8)
        palm_2x = np.zeros_like(palm_2x_init)
        for cc_id in range(1, n_cc):
            cm_c = (cc == cc_id)
            if (cm_c & palm_2x_init).any():
                palm_2x |= cm_c

        if has_fade:
            skirt_m = m_2x & (E_2x < 9.5)
            k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
            closed_p = cv2.morphologyEx(palm_2x.astype(np.uint8), cv2.MORPH_CLOSE, k_close) > 0
            dents = closed_p & (~palm_2x) & skirt_m & (sdrop_sm_2x >= 2.2)
            palm_2x |= dents
            alpha_unified[dents] = np.maximum(alpha_unified[dents], 0.62)

        alpha_eff_2x = alpha_unified.copy()
        band_has_palm = [False] * K
        band_cleared = [False] * K

        for ki in range(K):
            bm = m_2x & (band_2x == ki)
            pl_k = bm & palm_2x_init
            n_pl = int(pl_k.sum())
            n_bm = int(bm.sum())
            if n_bm < 20 or n_pl < 40:
                palm_2x[bm] = False
                alpha_eff_2x[bm] = 0.0
                if has_fade and float(np.median(E_2x[bm])) < 8.5:
                    band_cleared[ki] = True
                continue

            d_vals = sdrop_sm_2x[pl_k]
            med_d = float(np.median(d_vals))
            p80_d = float(np.percentile(d_vals, 80))
            cov_k = n_pl / max(1, n_bm)

            # Clear sub-visible fade-zone bands so motif terminates flush along the smooth band curve
            if p80_d < 8.4 or (med_d < 6.6 and cov_k < 0.30):
                palm_2x[bm] = False
                alpha_eff_2x[bm] = 0.0
                band_cleared[ki] = True
                continue

            # Drop isolated faint/mottled blobs inside active bands (e.g. stray bottom-corner fade crumbs)
            pl_cur = bm & palm_2x
            n_pc, pcc, pst, _ = cv2.connectedComponentsWithStats(pl_cur.astype(np.uint8), connectivity=8)
            for pid_c in range(1, n_pc):
                pa = int(pst[pid_c, cv2.CC_STAT_AREA])
                pm_c = (pcc == pid_c)
                p80_c = float(np.percentile(sdrop_sm_2x[pm_c], 80))
                if (pa < min_blob_2x and p80_c < 8.8) or (pa < 1500 and p80_c < 7.2):
                    palm_2x[pm_c] = False
            if int((bm & palm_2x).sum()) >= 40:
                band_has_palm[ki] = True
            else:
                palm_2x[bm] = False
                band_cleared[ki] = True

        # 3. Band-aligned smooth fade termination: MOVE THE COLOR-BAND BOUNDARY TO MEET THE REAL MOTIF END!
        #    (ZERO fabricated/hallucinated trunk extension — instead, slide the silky sweeping pure-gradient
        #    color band smoothly up along `d_pole` right onto where the real crisp motif cleanly terminates!)
        smooth_cut_edge = np.zeros((bh2, bw2), dtype=bool)
        d_pole_norm: np.ndarray | None = None
        if has_fade:
            e_p05 = float(np.percentile(E_2x[m_2x], 5))
            pole_mask = m_2x & (E_2x <= e_p05 + 0.5)
            C_pole = np.median(G_ok[pole_mask], axis=0)
            d_pole_raw = np.linalg.norm(G_ok - C_pole[None, None, :], axis=2).astype(np.float32)
            d_pole = _norm_blur_2d(d_pole_raw, m_2x.astype(np.float32), 10.0) * m_2x

            cleared_union = np.zeros((bh2, bw2), dtype=bool)
            edge_cleared_ki = -1
            edge_cleared_d = -1.0
            for ki in range(K):
                if band_cleared[ki]:
                    bm_k = m_2x & (band_2x == ki)
                    cleared_union |= bm_k
                    if bm_k.any():
                        # Pick the OUTERMOST cleared band (highest median `d_pole`), NEVER the innermost sun-core band!
                        dk_med = float(np.median(d_pole[bm_k]))
                        if dk_med > edge_cleared_d:
                            edge_cleared_d = dk_med
                            edge_cleared_ki = ki

            # 3a. Fill enclosed fade-zone pinholes inside the real motif (up to 400 subpx where E_2x < 11.8)
            inv_f = (~palm_2x) & m_2x & (~cleared_union)
            n_fh, fhc, fhst, _ = cv2.connectedComponentsWithStats(inv_f.astype(np.uint8), connectivity=4)
            for hid_f in range(1, n_fh):
                if int(fhst[hid_f, cv2.CC_STAT_AREA]) >= 400:
                    continue
                hm_f = (fhc == hid_f)
                if ((cv2.dilate(hm_f.astype(np.uint8), k3) > 0) & ((~m_2x) | cleared_union)).any():
                    continue
                if float(np.median(E_2x[hm_f])) < 11.8:
                    palm_2x |= hm_f
                    alpha_eff_2x[hm_f] = np.maximum(alpha_eff_2x[hm_f], 0.85)

            # 3b. Measure where the REAL crisp motif cleanly ends along `d_pole` (above any dying mottled fringe!)
            crisp_motif = palm_2x & (sdrop_sm_2x >= 6.8)
            if int(crisp_motif.sum()) >= 120:
                d_motif_clean = float(np.percentile(d_pole[crisp_motif], 3))
            else:
                fade_zone_m = m_2x & (E_2x >= 8.2) & (E_2x <= 8.8)
                d_motif_clean = float(np.median(d_pole[fade_zone_m])) if int(fade_zone_m.sum()) >= 50 else float(np.percentile(d_pole[palm_2x], 18))

            # 3c. Glide ONLY the outermost cleared pure-gradient band (`edge_cleared_ki`) smoothly outward along
            #     `d_pole <= d_motif_clean` (capped strictly within a 34-subpx band of the existing arc so inner
            #     sun-glow bands stay 100% pure and colors never dilute!).
            #     -> ZERO hallucinated trunk geometry, ZERO mottled dying fringe, ZERO pinholes!
            band_shifted = False
            if cleared_union.any() and edge_cleared_ki >= 0:
                d_band_cur = float(np.percentile(d_pole[cleared_union], 96))
                d_shift = d_motif_clean - d_band_cur
                if 0.2 <= d_shift <= 5.0:
                    near_band_arc = cv2.dilate(cleared_union.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (69, 69))) > 0
                    expand_cl = m_2x & (~cleared_union) & near_band_arc & (d_pole <= d_motif_clean)
                    if expand_cl.any():
                        band_2x[expand_cl] = edge_cleared_ki
                        cleared_union |= expand_cl
                        band_shifted = True
                # Strictly clear everything inside the updated silky color-band curve (no stray dying bits!)
                palm_2x[cleared_union] = False
                alpha_eff_2x[cleared_union] = 0.0

            # 3d. Coarse tiers WITHOUT a cleared lower band (e.g. `low`): cut cleanly along smooth `d_pole` iso-arc!
            if not band_shifted:
                uncovered_fade = m_2x & (E_2x < 8.4) & (~cleared_union)
                if int((palm_2x & uncovered_fade).sum()) >= 160:
                    d_band_max = float(np.percentile(d_pole[cleared_union], 98)) if cleared_union.any() else -1.0
                    if (not cleared_union.any()) or (d_motif_clean - d_band_max >= 1.5):
                        cut_away = palm_2x & (d_pole < d_motif_clean)
                        if cut_away.any():
                            palm_2x[cut_away] = False
                            alpha_eff_2x[cut_away] = 0.0
                            d_pole_norm = np.clip(0.5 + (d_pole - d_motif_clean) / 3.2, 0.0, 1.0)
                            near_cut = m_2x & (np.abs(d_pole - d_motif_clean) <= 2.2)
                            smooth_cut_edge = near_cut & (cv2.dilate(cut_away.astype(np.uint8), k5) > 0)

            palm_2x[m_2x & (E_2x < 6.8)] = False
            alpha_eff_2x[m_2x & (E_2x < 6.8)] = 0.0

            # Final tiny-corner flush join (strictly <= 4 subpx right along `cleared_union`!)
            if cleared_union.any():
                near_cl = cv2.dilate(cleared_union.astype(np.uint8), np.ones((7, 7), dtype=np.uint8)) > 0
                palm_or_cl = palm_2x | cleared_union
                k_sm = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
                closed_join = cv2.morphologyEx(palm_or_cl.astype(np.uint8), cv2.MORPH_CLOSE, k_sm) > 0
                flush_fill = closed_join & (~palm_or_cl) & near_cl & m_2x & (sdrop_sm_2x >= 3.5)
                if flush_fill.any():
                    palm_2x |= flush_fill
                    alpha_eff_2x[flush_fill] = np.maximum(alpha_eff_2x[flush_fill], 0.72)

        for ki in range(K):
            bm = m_2x & (band_2x == ki)
            if int((bm & palm_2x).sum()) < 40:
                palm_2x[bm] = False
                band_has_palm[ki] = False
            else:
                band_has_palm[ki] = True

        # 4. Assign band sky & motif colors and paint exact subpixel iso-guides
        reg_sub = out_reg[y0_2:y1_2, x0_2:x1_2]
        sg_sub = out_sr[y0_2:y1_2, x0_2:x1_2].astype(np.float32)
        orig_sub = sr_2x[y0_2:y1_2, x0_2:x1_2]

        sky_cols = np.zeros((K, 3), dtype=np.float32)
        palm_cols = np.zeros((K, 3), dtype=np.float32)

        for ki in range(K):
            bm = m_2x & (band_2x == ki)
            if int(bm.sum()) < 20:
                continue
            sk_m = bm & (~palm_2x)
            sc = np.median(G_2x[sk_m] if int(sk_m.sum()) >= 20 else G_2x[bm], axis=0)
            sc_u8 = np.clip(np.rint(sc), 0, 255).astype(np.uint8)
            sky_cols[ki] = sc_u8.astype(np.float32)

            pl_m = bm & palm_2x
            if band_has_palm[ki] and int(pl_m.sum()) >= 20:
                ys_p = np.where(pl_m)[0]
                med_y = int(np.clip(round(float(np.median(ys_p))), 0, bh2 - 1))
                dc_band = dc_row[med_y]  # signed `G - I_motif` (works for dark, bright, and chroma!)
                pl_er = cv2.erode(pl_m.astype(np.uint8), k5) > 0
                if int(pl_er.sum()) >= 60:
                    pc_obs = np.median(orig_sub[pl_er], axis=0).astype(np.float32)
                    pc = 0.55 * pc_obs + 0.45 * np.clip(sc - dc_band, 0.0, 255.0)
                else:
                    pc = np.clip(sc - dc_band, 0.0, 255.0)
                if float(np.linalg.norm(sc - pc)) < 7.0:
                    dn = dc_band / max(float(np.linalg.norm(dc_band)), 1e-3)
                    pc = np.clip(sc - dn * 7.0, 0.0, 255.0)
                palm_cols[ki] = np.clip(np.rint(pc), 0, 255).astype(np.float32)
            else:
                palm_cols[ki] = sc_u8.astype(np.float32)

            if int(sk_m.sum()) >= 12:
                rid_s = len(reg_pal_list)
                reg_pal_list.append(_get_pidx(sc_u8))
                reg_sub[sk_m] = rid_s
            if band_has_palm[ki] and int(pl_m.sum()) >= 12:
                rid_p = len(reg_pal_list)
                reg_pal_list.append(_get_pidx(palm_cols[ki].astype(np.uint8)))
                reg_sub[pl_m] = rid_p

        m_in2 = cv2.erode(m_2x.astype(np.uint8), k5) > 0
        # Paint continuous 2-layer subpixel iso-guide across ALL of `m_in2` (including color-band T-junctions!):
        #   - Sky (`t=0`): pure `G_2x` -> silky sky-to-sky band arcs
        #   - Motif (`t=1`): `G_2x - dc_row` -> palm-to-palm band arcs stay 100% collinear with sky bands (0px step!)
        #   - Transition (`t=0.5` at `alpha==0.46`): razor-smooth motif outline right across band boundaries!
        band_has_palm_arr = np.asarray(band_has_palm, dtype=bool)
        active_motif_band = band_has_palm_arr[np.clip(band_2x, 0, K - 1)]
        t_field = np.clip(0.5 + (alpha_eff_2x - 0.46) * 2.4, 0.0, 1.0)
        t_field = np.where(active_motif_band, t_field, 0.0)
        sg_2layer = np.clip(G_2x - t_field[:, :, None] * dc_row[:, None, :], 0.0, 255.0)
        sg_sub[m_in2] = sg_2layer[m_in2]

        eb_palm_sameband = np.zeros((bh2, bw2), dtype=bool)
        h_same = (band_2x[:, :-1] == band_2x[:, 1:]) & (palm_2x[:, :-1] != palm_2x[:, 1:]) & m_2x[:, :-1] & m_2x[:, 1:]
        v_same = (band_2x[:-1, :] == band_2x[1:, :]) & (palm_2x[:-1, :] != palm_2x[1:, :]) & m_2x[:-1, :] & m_2x[1:, :]
        eb_palm_sameband[:, :-1] |= h_same
        eb_palm_sameband[:, 1:] |= h_same
        eb_palm_sameband[:-1, :] |= v_same
        eb_palm_sameband[1:, :] |= v_same

        eb_band = np.zeros((bh2, bw2), dtype=bool)
        hb = (band_2x[:, :-1] != band_2x[:, 1:]) & m_2x[:, :-1] & m_2x[:, 1:]
        vb = (band_2x[:-1, :] != band_2x[1:, :]) & m_2x[:-1, :] & m_2x[1:, :]
        eb_band[:, :-1] |= hb
        eb_band[:, 1:] |= hb
        eb_band[:-1, :] |= vb
        eb_band[1:, :] |= vb
        near_band = cv2.dilate(eb_band.astype(np.uint8), k5) > 0

        rib = (cv2.dilate(eb_palm_sameband.astype(np.uint8), k5) > 0) & m_in2 & (~near_band)
        if rib.any():
            b_rib = band_2x[rib]
            a_rib = alpha_eff_2x[rib]
            t_rib = np.clip(0.5 + (a_rib - 0.46) * 2.4, 0.0, 1.0)[:, None]
            sg_sub[rib] = (1.0 - t_rib) * sky_cols[b_rib] + t_rib * palm_cols[b_rib]
        if smooth_cut_edge.any() and d_pole_norm is not None:
            sc_rib = (cv2.dilate(smooth_cut_edge.astype(np.uint8), k5) > 0) & m_in2 & (~near_band)
            b_sc = band_2x[sc_rib]
            t_sc = d_pole_norm[sc_rib][:, None]
            sg_sub[sc_rib] = (1.0 - t_sc) * sky_cols[b_sc] + t_sc * palm_cols[b_sc]

        # Crisp V5 ONLY on real motif outlines; 0.0 on band curves & smooth_cut_edge -> silky Bezier arcs!
        real_motif_edge = eb_palm_sameband & (~near_band) & (~(cv2.dilate(smooth_cut_edge.astype(np.uint8), k5) > 0))
        eb_1x = cv2.resize(real_motif_edge.astype(np.float32), (x1 - x0, y1 - y0), interpolation=cv2.INTER_AREA)
        m1_in = cv2.erode(cav.cm_1x[y0:y1, x0:x1].astype(np.uint8), k3) > 0
        out_v5[y0:y1, x0:x1] = np.where(m1_in, np.clip(eb_1x * 1.4, 0.0, 0.78), out_v5[y0:y1, x0:x1])

        out_sr[y0_2:y1_2, x0_2:x1_2] = np.clip(sg_sub, 0.0, 255.0).astype(np.uint8)
        out_reg[y0_2:y1_2, x0_2:x1_2] = reg_sub
        cav_full = np.zeros((h2, w2), dtype=bool)
        cav_full[y0_2:y1_2, x0_2:x1_2] = m_2x
        # Clean ONLY razor-thin (`<= 2.4 subpx`) cavity-color AA rim slivers left in the conservative
        # 1-subpx safety margin (`d_model <= 6.5`), NEVER touching crisp borders or letter strokes!
        dm_full = np.full((h2, w2), 99.0, dtype=np.float32)
        m_pred_ok = srgb_to_toe_oklab(np.clip(G_2x - dc_row[:, None, :], 0.0, 255.0).astype(np.uint8)).astype(np.float32) * 100.0
        sr_ok_sub = srgb_to_toe_oklab(orig_sub).astype(np.float32) * 100.0
        dm_full[y0_2:y1_2, x0_2:x1_2] = np.minimum(
            np.linalg.norm(sr_ok_sub - G_ok, axis=2),
            np.linalg.norm(sr_ok_sub - m_pred_ok, axis=2),
        )
        _cleanup_post_injection_rim_beads_2x(out_reg, reg_pal_list, out_hexes, out_sr, cav_full, d_model_full=dm_full)

    # Compact region IDs cleanly 0..R-1 AND drop unreferenced palette slots (e.g. temporary void sentinel!)
    reg_pal_arr = np.asarray(reg_pal_list, dtype=np.int32)
    uniq_r, inv_r = np.unique(out_reg, return_inverse=True)
    out_reg = inv_r.reshape(h2, w2).astype(np.int32)
    out_reg_pal = reg_pal_arr[uniq_r]
    used_p = np.unique(out_reg_pal)
    p_remap = np.full(len(out_hexes), -1, dtype=np.int32)
    comp_hexes: list[str] = []
    for ni, op in enumerate(used_p.tolist()):
        p_remap[op] = ni
        comp_hexes.append(out_hexes[op])
    out_reg_pal = p_remap[out_reg_pal].astype(np.int32)
    return out_reg, out_reg_pal, comp_hexes, out_sr, out_v5


def prepare_alpha_overlays_truesvg_2x(
    reg_2x: np.ndarray,
    reg_pal: np.ndarray,
    pal_hexes: list[str],
    sr_2x: np.ndarray,
    v5_bnd_1x: np.ndarray,
    cavities: list[AlphaOverlayCavity],
    *,
    pre_masked: bool = False,
) -> tuple[np.ndarray, np.ndarray, list[str], np.ndarray, np.ndarray, dict[int, AlphaOverlayCavity]]:
    """Unify each verified overlay cavity into ONE exact planar region for True SVG layered rendering.

    Because the cavity becomes a single first-class planar region BEFORE Stage 4, its outer outline
    shares exact subpixel half-edges with surrounding borders/text (0.00px seam, 100% compatible with
    auto-matting, outer die-cut borders, and gap-filler!).
    """
    if not cavities:
        return reg_2x, reg_pal, pal_hexes, sr_2x, v5_bnd_1x, {}

    h2, w2 = reg_2x.shape
    out_reg = reg_2x.copy()
    reg_pal_list = reg_pal.tolist()
    out_hexes = list(pal_hexes)
    out_sr = sr_2x.copy()
    out_v5 = v5_bnd_1x.copy()
    k3 = np.ones((3, 3), dtype=np.uint8)
    k5 = np.ones((5, 5), dtype=np.uint8)

    raw_rid_to_cav: dict[int, AlphaOverlayCavity] = {}
    for cav in cavities:
        y0, y1, x0, x1 = cav.bbox_1x
        y0_2, y1_2, x0_2, x1_2 = y0 * 2, y1 * 2, x0 * 2, x1 * 2
        G_2x = cav.G_2x
        if pre_masked:
            m_2x = cav.m_2x
        else:
            # Snap `m_2x` strictly within 2-layer physics (`d_model <= 6.5`): protects 100% of crisp colored
            # letter strokes & border frames while removing leftover interior rim slivers/beads!
            m_2x = _snap_cavity_mask_to_border_rim_2x(
                cav.m_2x, G_2x, cav.dc_row, reg_2x, sr_2x[y0_2:y1_2, x0_2:x1_2], v5_bnd_1x, cav.bbox_1x,
            )
            cav.m_2x = m_2x

        med_col = np.clip(np.rint(np.median(G_2x[m_2x], axis=0)), 0, 255).astype(np.uint8)
        hx = f"#{int(med_col[0]):02x}{int(med_col[1]):02x}{int(med_col[2]):02x}"
        pidx = len(out_hexes)
        out_hexes.append(hx)
        raw_rid = len(reg_pal_list)
        reg_pal_list.append(pidx)
        raw_rid_to_cav[raw_rid] = cav

        reg_sub = out_reg[y0_2:y1_2, x0_2:x1_2]
        reg_sub[m_2x] = raw_rid
        out_reg[y0_2:y1_2, x0_2:x1_2] = reg_sub

        # Paint pure `G_2x` cleanly across ALL of `m_2x` (already CAD-locked to exact V5 peak ridge!) so
        # Stage-4 subpixel iso-pull never gets yanked sideways into jagged notches by raw rim JPEG/frond noise!
        sr_sub = out_sr[y0_2:y1_2, x0_2:x1_2]
        sr_sub[m_2x] = np.clip(G_2x[m_2x], 0.0, 255.0).astype(np.uint8)
        out_sr[y0_2:y1_2, x0_2:x1_2] = sr_sub

        # Clear interior motif V5 ridges strictly inside the cavity (perimeter keeps crisp V5 border!)
        m1_in = cv2.erode(cav.cm_1x[y0:y1, x0:x1].astype(np.uint8), k3) > 0
        out_v5[y0:y1, x0:x1] = np.where(m1_in, 0.0, out_v5[y0:y1, x0:x1])

        cav_full = np.zeros((h2, w2), dtype=bool)
        cav_full[y0_2:y1_2, x0_2:x1_2] = m_2x
        dm_full = np.full((h2, w2), 99.0, dtype=np.float32)
        g_ok_ts = srgb_to_toe_oklab(np.clip(G_2x, 0.0, 255.0).astype(np.uint8)).astype(np.float32) * 100.0
        mp_ok_ts = srgb_to_toe_oklab(np.clip(G_2x - cav.dc_row[:, None, :], 0.0, 255.0).astype(np.uint8)).astype(np.float32) * 100.0
        sr_ok_ts = srgb_to_toe_oklab(sr_2x[y0_2:y1_2, x0_2:x1_2]).astype(np.float32) * 100.0
        dm_full[y0_2:y1_2, x0_2:x1_2] = np.minimum(
            np.linalg.norm(sr_ok_ts - g_ok_ts, axis=2),
            np.linalg.norm(sr_ok_ts - mp_ok_ts, axis=2),
        )
        _cleanup_post_injection_rim_beads_2x(out_reg, reg_pal_list, out_hexes, out_sr, cav_full, d_model_full=dm_full)

    reg_pal_arr = np.asarray(reg_pal_list, dtype=np.int32)
    uniq_r, inv_r = np.unique(out_reg, return_inverse=True)
    out_reg = inv_r.reshape(h2, w2).astype(np.int32)
    out_reg_pal = reg_pal_arr[uniq_r]
    used_p = np.unique(out_reg_pal)
    p_remap = np.full(len(out_hexes), -1, dtype=np.int32)
    comp_hexes: list[str] = []
    for ni, op in enumerate(used_p.tolist()):
        p_remap[op] = ni
        comp_hexes.append(out_hexes[op])
    out_reg_pal = p_remap[out_reg_pal].astype(np.int32)

    rid_to_cav: dict[int, AlphaOverlayCavity] = {}
    for new_rid, old_rid in enumerate(uniq_r.tolist()):
        if old_rid in raw_rid_to_cav:
            rid_to_cav[new_rid] = raw_rid_to_cav[old_rid]
    return out_reg, out_reg_pal, comp_hexes, out_sr, out_v5, rid_to_cav


def _fit_clean_sky_gradient(
    G_2x: np.ndarray,
    m_2x: np.ndarray,
    bbox_1x: tuple[int, int, int, int],
    n_stops: int = 9,
) -> tuple[tuple[float, float, float, float], list[tuple[float, str]], tuple[float, float, float, str] | None]:
    """Fit smooth multi-stop `<linearGradient>` (+ optional corner glow `<radialGradient>`) on `G_2x`."""
    y0, _, x0, _ = bbox_1x
    ys, xs = np.where(m_2x)
    X = np.column_stack([xs.astype(np.float64), ys.astype(np.float64), np.ones(len(xs))])
    Y = G_2x[ys, xs].astype(np.float64)
    st = max(1, len(xs) // 10000)
    coef, _, _, _ = np.linalg.lstsq(X[::st], Y[::st], rcond=None)
    _, _, vt = np.linalg.svd(coef[:2].T, full_matrices=False)
    axis = vt[0]
    if axis[1] < 0:
        axis = -axis

    proj = xs * axis[0] + ys * axis[1]
    t0, t1 = float(np.percentile(proj, 0.5)), float(np.percentile(proj, 99.5))
    t_norm = np.clip((proj - t0) / max(t1 - t0, 1.0), 0.0, 1.0)

    n_st = max(3, min(13, int(n_stops)))
    stops: list[tuple[float, str]] = []
    cols_list: list[np.ndarray] = []
    for i in range(n_st):
        ti = i / float(n_st - 1)
        band = np.abs(t_norm - ti) <= (0.65 / max(1, n_st - 1))
        if int(band.sum()) < 20:
            band = np.argsort(np.abs(t_norm - ti))[:40]
        col = np.clip(np.median(Y[band], axis=0), 0, 255).astype(np.uint8)
        stops.append((ti, f"#{int(col[0]):02x}{int(col[1]):02x}{int(col[2]):02x}"))
        cols_list.append(col.astype(np.float64))

    cx2, cy2 = float(xs.mean()), float(ys.mean())
    c_proj = cx2 * axis[0] + cy2 * axis[1]
    px0 = (cx2 + (t0 - c_proj) * axis[0]) * 0.5 + x0
    py0 = (cy2 + (t0 - c_proj) * axis[1]) * 0.5 + y0
    px1 = (cx2 + (t1 - c_proj) * axis[0]) * 0.5 + x0
    py1 = (cy2 + (t1 - c_proj) * axis[1]) * 0.5 + y0

    ts_arr = np.array([s[0] for s in stops], dtype=np.float64)
    cols_arr = np.asarray(cols_list, dtype=np.float64)
    lin_pred = np.column_stack([np.interp(t_norm, ts_arr, cols_arr[:, c]) for c in range(3)])
    res_vec = Y - lin_pred
    res_mag = np.linalg.norm(res_vec, axis=1)
    rmse = float(np.sqrt(np.mean(res_mag ** 2)))

    rad_glow = None
    if rmse > 5.5:
        # Lock onto the single strongest coherent corner glow peak (avoids averaging two opposite corners!)
        pk_idx = int(np.argmax(res_mag))
        pk_vec = res_vec[pk_idx]
        pk_norm = max(float(np.linalg.norm(pk_vec)), 1e-6)
        aligned = (res_vec @ pk_vec) / pk_norm
        top_k = aligned >= float(np.percentile(aligned, 96))
        gx_c = float(np.median(xs[top_k])) * 0.5 + x0
        gy_c = float(np.median(ys[top_k])) * 0.5 + y0
        peak_col = np.clip(np.median(Y[top_k], axis=0), 0, 255).astype(np.uint8)
        dists = np.hypot(xs * 0.5 + x0 - gx_c, ys * 0.5 + y0 - gy_c)
        # Wide soft natural corner glow radius (tracks smooth 18% contour so glow blends naturally, never a tiny dot!)
        r_glow = float(np.percentile(dists[aligned >= 0.18 * float(np.percentile(aligned, 99))], 95))
        r_glow = max(90.0, min(280.0, r_glow))
        rad_glow = (gx_c, gy_c, r_glow, f"#{int(peak_col[0]):02x}{int(peak_col[1]):02x}{int(peak_col[2]):02x}")

    return (px0, py0, px1, py1), stops, rad_glow


def _extract_motif_svg_d_2x(
    cav: AlphaOverlayCavity,
    *,
    tol: float = 0.26,
    min_area_1x: float = 10.0,
    zero_fade_mask: np.ndarray | None = None,
) -> str:
    """Extract razor-sharp native 2x subpixel iso-contours of `alpha_clean_2x == 0.46`."""
    y0, _, x0, _ = cav.bbox_1x
    a_for_cnt = cav.alpha_clean_2x.copy()
    if zero_fade_mask is not None and zero_fade_mask.shape == a_for_cnt.shape:
        a_for_cnt[zero_fade_mask] = 0.0
    m_2x = cav.m_2x

    # Extrapolate 3 subpx across cavity rim so the exact planar `<clipPath>` cuts cleanly with 0 gap
    _, nn = cv2.distanceTransformWithLabels((~m_2x).astype(np.uint8), cv2.DIST_L2, 3, labelType=cv2.DIST_LABEL_PIXEL)
    m_dil = (cv2.dilate(m_2x.astype(np.uint8), np.ones((7, 7), dtype=np.uint8)) > 0) & (~m_2x)
    if m_dil.any():
        cy, cx = np.where(m_2x)
        dy, dx = np.where(m_dil)
        lbls = nn[dy, dx] - 1
        ok_l = (lbls >= 0) & (lbls < len(cy))
        a_for_cnt[dy[ok_l], dx[ok_l]] = cav.alpha_clean_2x[cy[lbls[ok_l]], cx[lbls[ok_l]]]

    pad = np.pad(a_for_cnt, 2, mode="constant", constant_values=0.0)
    d_parts: list[str] = []
    n_kept = 0
    for c in find_contours(pad, level=0.46):
        if len(c) < 12:
            continue
        pts = np.column_stack([(c[:, 1] - 2.0) * 0.5 + x0, (c[:, 0] - 2.0) * 0.5 + y0]).astype(np.float64)
        area = 0.5 * abs(float(np.sum(pts[:-1, 0] * pts[1:, 1] - pts[1:, 0] * pts[:-1, 1])))
        if area < min_area_1x:
            continue
        ring = pts[:-1].copy() if float(np.hypot(*(pts[0] - pts[-1]))) < 1.0 else pts.copy()
        if len(ring) < 8:
            continue
        # Corner-pinned Taubin smoothing locks acute leaf/graphic tips while removing Marching-Squares micro-jitter
        pv = ring - np.roll(ring, 1, axis=0)
        nv = np.roll(ring, -1, axis=0) - ring
        ca = np.clip(
            np.sum(pv * nv, axis=1) / np.maximum(np.linalg.norm(pv, axis=1) * np.linalg.norm(nv, axis=1), 1e-6),
            -1.0,
            1.0,
        )
        pinned = ca < 0.57
        for _ in range(3):
            lap = 0.5 * (np.roll(ring, 1, axis=0) + np.roll(ring, -1, axis=0)) - ring
            ring[~pinned] += 0.33 * lap[~pinned]
            lap = 0.5 * (np.roll(ring, 1, axis=0) + np.roll(ring, -1, axis=0)) - ring
            ring[~pinned] -= 0.34 * lap[~pinned]

        closed_pts = np.vstack([ring, ring[0:1]])
        pv2 = ring - np.roll(ring, 1, axis=0)
        nv2 = np.roll(ring, -1, axis=0) - ring
        ca2 = np.clip(
            np.sum(pv2 * nv2, axis=1) / np.maximum(np.linalg.norm(pv2, axis=1) * np.linalg.norm(nv2, axis=1), 1e-6),
            -1.0,
            1.0,
        )
        cf = np.zeros(len(closed_pts), dtype=bool)
        cf[:-1] = ca2 < 0.45
        cf[-1] = cf[0]
        ch = SharedChain(
            chain_id=n_kept + 1,
            pts_1x=closed_pts,
            reg_right=1,
            reg_left=0,
            is_closed=True,
            corner_flags=cf,
        )
        s_pt, prims = fit_shared_chain(ch, tol=tol)
        ds = primitives_to_svg_d(prims)
        if ds:
            d_parts.append(f"M{_fmt(s_pt[0])} {_fmt(s_pt[1])}{ds}Z")
            n_kept += 1
    return " ".join(d_parts)


def build_alpha_overlay_truesvg_defs_and_els(
    rid: int,
    d_cavity: str,
    cav: AlphaOverlayCavity,
    defs_lines: list[str],
    *,
    max_stops: int = 9,
    tol: float = 0.26,
    min_region_area_px: float = 0.0,
) -> tuple[str, list[str], int, int]:
    """Emit pure unobstructed sky `<linearGradient>` + optional glow + 0%-fade clipped 2x motif layer.

    Returns `(sky_fill_attr, overlay_elements, n_linear_added, n_radial_added)`.
    Works identically for dark overlays, bright highlights/watermarks, and pure-chroma overlays!
    """
    y0, _, x0, _ = cav.bbox_1x
    G_2x = cav.G_2x
    m_2x = cav.m_2x
    bh2, _ = G_2x.shape[:2]

    (gx0, gy0, gx1, gy1), stops, rad_glow = _fit_clean_sky_gradient(G_2x, m_2x, cav.bbox_1x, n_stops=max_stops)
    sky_id = f"ov-sky-{rid}"
    defs_lines.append(
        f'    <linearGradient id="{sky_id}" gradientUnits="userSpaceOnUse" '
        f'x1="{_fmt(gx0)}" y1="{_fmt(gy0)}" x2="{_fmt(gx1)}" y2="{_fmt(gy1)}">'
    )
    for off, hx in stops:
        defs_lines.append(f'      <stop offset="{off * 100.0:.1f}%" stop-color="{hx}"/>')
    defs_lines.append("    </linearGradient>")
    n_lin = 1
    n_rad = 0
    overlay_els: list[str] = []

    if rad_glow is not None:
        rx, ry, rr, rhex = rad_glow
        glow_id = f"ov-glow-{rid}"
        defs_lines.append(
            f'    <radialGradient id="{glow_id}" gradientUnits="userSpaceOnUse" '
            f'cx="{_fmt(rx)}" cy="{_fmt(ry)}" r="{_fmt(rr)}">'
        )
        defs_lines.append(f'      <stop offset="0%" stop-color="{rhex}" stop-opacity="0.88"/>')
        defs_lines.append(f'      <stop offset="48%" stop-color="{rhex}" stop-opacity="0.38"/>')
        defs_lines.append(f'      <stop offset="100%" stop-color="{rhex}" stop-opacity="0"/>')
        defs_lines.append("    </radialGradient>")
        overlay_els.append(f'    <path fill="url(#{glow_id})" fill-rule="evenodd" stroke="none" d="{d_cavity}"/>')
        n_rad += 1

    # Auto-discover collinearity-immune 2D opacity-fade gradient axis `(fx, fy)` via `cov(xy, -sdrop)`
    # (never tilts sideways on skinny diagonal cavities like a 'V' leg!) and detect genuine fade-out tails!
    pys, pxs = np.where(cav.palm_2x_init)
    bh2, bw2 = G_2x.shape[:2]
    zero_fade_mask: np.ndarray | None = None
    f_info: tuple[np.ndarray, float, float, float, float, float, float, np.ndarray, float, bool] | None = None
    if len(pys) >= 80:
        sd_p = cav.sdrop_sm_2x[pys, pxs].astype(np.float64)
        xm, ym, sm = float(pxs.mean()), float(pys.mean()), float(sd_p.mean())
        fx = float(np.mean((pxs - xm) * (sm - sd_p)))
        fy = float(np.mean((pys - ym) * (sm - sd_p)))
        fn = float(np.hypot(fx, fy))
        f_axis = np.array([fx / fn, fy / fn], dtype=np.float64) if fn > 1e-4 else np.array([0.0, 1.0], dtype=np.float64)

        mys, mxs = np.where(m_2x)
        proj_all = mxs * f_axis[0] + mys * f_axis[1]
        t_min, t_max = float(np.percentile(proj_all, 1)), float(np.percentile(proj_all, 99))
        cx2, cy2 = float(mxs.mean()), float(mys.mean())
        cp = cx2 * f_axis[0] + cy2 * f_axis[1]
        fx0 = (cx2 + (t_min - cp) * f_axis[0]) * 0.5 + x0
        fy0 = (cy2 + (t_min - cp) * f_axis[1]) * 0.5 + y0
        fx1 = (cx2 + (t_max - cp) * f_axis[0]) * 0.5 + x0
        fy1 = (cy2 + (t_max - cp) * f_axis[1]) * 0.5 + y0

        proj_p = pxs * f_axis[0] + pys * f_axis[1]
        t_p = np.clip((proj_p - t_min) / max(t_max - t_min, 1.0), 0.0, 1.0)
        crisp_p = sd_p >= 6.8
        t_crisp95 = float(np.percentile(t_p[crisp_p], 95)) if int(crisp_p.sum()) >= 30 else 1.0
        t_all98 = float(np.percentile(t_p, 98))
        d_tail = float(np.median(sd_p[t_p >= float(np.percentile(t_p, 88))]))
        is_fading_svg = (d_tail < 7.8) and (t_all98 < 0.96)
        t_zero = min(0.94, max(0.68, t_crisp95 + 0.015)) if is_fading_svg else 1.02
        if is_fading_svg:
            yy_g, xx_g = np.mgrid[0:bh2, 0:bw2].astype(np.float64)
            t_grid = (xx_g * f_axis[0] + yy_g * f_axis[1] - t_min) / max(t_max - t_min, 1.0)
            # Clip invisible sub-threshold mottled dying squiggles strictly past `t_zero + 0.01`
            zero_fade_mask = t_grid > (t_zero + 0.01)
        f_info = (f_axis, fx0, fy0, fx1, fy1, t_min, t_max, t_p, t_zero, is_fading_svg)

    motif_d = _extract_motif_svg_d_2x(
        cav,
        tol=min(0.30, max(0.20, float(tol))),
        min_area_1x=max(10.0, float(min_region_area_px)),
        zero_fade_mask=zero_fade_mask,
    )
    if motif_d and f_info is not None:
        clip_id = f"ov-clip-{rid}"
        defs_lines.append(f'    <clipPath id="{clip_id}"><path d="{d_cavity}" fill-rule="evenodd"/></clipPath>')

        f_axis, fx0, fy0, fx1, fy1, t_min, t_max, t_p, t_zero, is_fading_svg = f_info
        t_fade_end = float(np.percentile(t_p, 97))

        if is_fading_svg:
            # Place smooth Hermite fade stops ending strictly at `t_zero` (`stop-opacity="0.000"`),
            # guaranteeing 100% pure borderless smooth gradient across the unobstructed tip/glow zone!
            stop_fracs = sorted(
                set(
                    round(float(np.clip(v, 0.02, 0.98)), 3)
                    for v in (0.04, 0.24, 0.44, 0.60, max(0.62, t_zero - 0.14), max(0.65, t_zero - 0.06), t_zero, 0.98)
                )
            )
        else:
            stop_fracs = [0.05, 0.28, 0.52, 0.72, 0.85, 0.96]

        motif_stops: list[tuple[float, str, float]] = []
        last_fcol = np.array([128, 128, 128], dtype=np.uint8)
        for frac in stop_fracs:
            if is_fading_svg and frac >= t_zero - 1e-4:
                op = 0.0
                fcol = last_fcol
            else:
                near = np.abs(t_p - frac) <= 0.12
                if int(near.sum()) >= 30:
                    ry_m = int(np.clip(round(float(np.median(pys[near]))), 0, bh2 - 1))
                    g_m = np.median(G_2x[pys[near], pxs[near]], axis=0)
                    d_med = float(np.median(cav.sdrop_sm_2x[pys[near], pxs[near]]))
                    d_vec = cav.dc_row[ry_m]  # signed `G - I_motif`: >0 darker, <0 brighter!
                    # Polarity-agnostic exact alpha inversion:
                    denom = np.where(d_vec >= 0.0, np.maximum(g_m, 25.0), np.maximum(255.0 - g_m, 25.0))
                    op_raw = float(np.max(np.abs(d_vec) / denom)) * 1.10
                    fade_w = float(np.clip((d_med - 4.2) / 4.5, 0.0, 1.0))
                    fade_w = fade_w * fade_w * (3.0 - 2.0 * fade_w)
                    if is_fading_svg:
                        tail_span = max(0.16, t_zero - 0.58)
                        tw = float(np.clip((t_zero - frac) / tail_span, 0.0, 1.0))
                        fade_w = min(fade_w, tw * tw * (3.0 - 2.0 * tw))
                    elif frac >= 0.70 and d_med < 8.5:
                        tail_w = float(np.clip((t_fade_end - frac) / max(0.18, t_fade_end - 0.62), 0.0, 1.0))
                        fade_w = min(fade_w, tail_w * tail_w * (3.0 - 2.0 * tail_w))
                    op_base = float(np.clip(op_raw, 0.08, 0.45))
                    op = op_base * fade_w
                    fcol = np.clip(g_m - d_vec / max(op_base, 0.10), 0.0, 255.0).astype(np.uint8)
                    last_fcol = fcol
                else:
                    op = 0.0
                    fcol = last_fcol
            fhx = f"#{int(fcol[0]):02x}{int(fcol[1]):02x}{int(fcol[2]):02x}"
            motif_stops.append((frac, fhx, op))

        motif_id = f"ov-motif-{rid}"
        defs_lines.append(
            f'    <linearGradient id="{motif_id}" gradientUnits="userSpaceOnUse" '
            f'x1="{_fmt(fx0)}" y1="{_fmt(fy0)}" x2="{_fmt(fx1)}" y2="{_fmt(fy1)}">'
        )
        for frac, fhx, op in motif_stops:
            defs_lines.append(f'      <stop offset="{frac * 100.0:.1f}%" stop-color="{fhx}" stop-opacity="{op:.3f}"/>')
        defs_lines.append("    </linearGradient>")
        n_lin += 1
        overlay_els.append(
            f'    <path clip-path="url(#{clip_id})" fill="url(#{motif_id})" '
            f'fill-rule="evenodd" stroke="none" d="{motif_d}"/>'
        )

    return f"url(#{sky_id})", overlay_els, n_lin, n_rad

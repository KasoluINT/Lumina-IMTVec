"""Stage-1 V4 CNN Topological Line Skeleton Extraction ("First-Class Citizens" for lines, hairlines & outlines).

Uses ONLY the existing Stage-1 V4 CNN outputs (`ink_center`, `ink_cov`, `ink_edge`, `ink_half_w`,
`tx`, `ty`, `corner`, `junction`) to extract:
  1. `skel_2x`: 1D medial-axis skeleton mask of all lines, hairlines, and outlines via
     double-angle-normal directional NMS + contrast-verified hysteresis geodesic reconstruction.
  2. `stroke_body_2x`: exact full cross-sectional stroke-body mask supported by `skel_2x` and
     high `ink_cov` (captures both ultra-thin 0.5-px tapering hairlines and bold outlines while
     staying strictly 0 on flat fills, soft blush gradients, and dark outer ghost halos).
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class LineSkeletonField:
    skel_2x: np.ndarray        # (H2, W2) bool: 1D topological centerline skeleton
    stroke_body_2x: np.ndarray # (H2, W2) bool: full stroke-body mask (never covers fills/halos)
    ic_2x: np.ndarray          # (H2, W2) float32: upsampled V4 ink_center [0, 1]
    icov_2x: np.ndarray        # (H2, W2) float32: upsampled V4 ink_cov [0, 1]


def _smooth_normal_from_v4(tx_2x: np.ndarray, ty_2x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """180-degree-invariant double-angle smoothed unit normal `(nx, ny)` from V4 tangent `(tx, ty)`."""
    tlen = np.hypot(tx_2x, ty_2x)
    vt = tlen > 1e-4
    ux = np.where(vt, tx_2x / np.maximum(tlen, 1e-6), 0.0).astype(np.float32)
    uy = np.where(vt, ty_2x / np.maximum(tlen, 1e-6), 0.0).astype(np.float32)
    c2 = cv2.GaussianBlur((ux * ux - uy * uy) * tlen, (0, 0), 1.4)
    s2 = cv2.GaussianBlur((2.0 * ux * uy) * tlen, (0, 0), 1.4)
    ang = 0.5 * np.arctan2(s2, c2)
    nx = (-np.sin(ang)).astype(np.float32)
    ny = (np.cos(ang)).astype(np.float32)
    return nx, ny


def _remap_lin(img: np.ndarray, mx: np.ndarray, my: np.ndarray) -> np.ndarray:
    return cv2.remap(img, mx, my, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def extract_cnn_line_skeleton_2x(
    v4,
    sr_base_2x: np.ndarray,
    *,
    seed_ic_thr: float = 0.42,
    weak_ic_thr: float = 0.20,
    min_contrast_rgb: float = 7.0,
    body_icov_thr: float = 0.48,
) -> LineSkeletonField:
    """Extract 1D topological skeleton + full stroke-body mask at 2x resolution strictly from Stage-1 V4 CNN."""
    h2, w2 = sr_base_2x.shape[:2]

    def _up(arr: np.ndarray | None) -> np.ndarray:
        if arr is None:
            return np.zeros((h2, w2), dtype=np.float32)
        return np.ascontiguousarray(
            cv2.resize(arr.astype(np.float32), (w2, h2), interpolation=cv2.INTER_LINEAR),
            dtype=np.float32,
        )

    ic_2x = _up(getattr(v4, "ink_center", None))
    icov_2x = _up(getattr(v4, "ink_cov", None))
    iedge_2x = _up(getattr(v4, "ink_edge", None))
    tx_2x = _up(getattr(v4, "tx", None))
    ty_2x = _up(getattr(v4, "ty", None))
    junc_2x = _up(getattr(v4, "junction", None))
    corner_2x = _up(getattr(v4, "corner", None))

    if float(ic_2x.max()) < 0.10 and float(icov_2x.max()) < 0.20:
        empty = np.zeros((h2, w2), dtype=bool)
        return LineSkeletonField(skel_2x=empty, stroke_body_2x=empty, ic_2x=ic_2x, icov_2x=icov_2x)

    # 1. Directional Non-Maximum Suppression along smooth V4 edge normal (nx, ny)
    nx, ny = _smooth_normal_from_v4(tx_2x, ty_2x)
    yy, xx = np.mgrid[0:h2, 0:w2].astype(np.float32)

    ic_s = cv2.GaussianBlur(ic_2x, (0, 0), 0.70, borderType=cv2.BORDER_REPLICATE)
    ic_p1 = _remap_lin(ic_s, xx + nx, yy + ny)
    ic_n1 = _remap_lin(ic_s, xx - nx, yy - ny)
    ic_p2 = _remap_lin(ic_s, xx + 2.0 * nx, yy + 2.0 * ny)
    ic_n2 = _remap_lin(ic_s, xx - 2.0 * nx, yy - 2.0 * ny)

    is_peak = (
        (ic_s >= ic_p1 - 1e-4)
        & (ic_s >= ic_n1 - 1e-4)
        & (ic_s >= 0.5 * (ic_p2 + ic_n2) + 0.012)
    )
    # Keep T/Y/X junctions & sharp corners strictly as 1D ridge peaks (never fat 5x5 disks across narrow gaps!)
    ic_max_h = (ic_s >= np.pad(ic_s[:, :-1], ((0, 0), (1, 0)), mode="edge") - 1e-4) & (
        ic_s >= np.pad(ic_s[:, 1:], ((0, 0), (0, 1)), mode="edge") - 1e-4
    )
    ic_max_v = (ic_s >= np.pad(ic_s[:-1, :], ((1, 0), (0, 0)), mode="edge") - 1e-4) & (
        ic_s >= np.pad(ic_s[1:, :], ((0, 1), (0, 0)), mode="edge") - 1e-4
    )
    is_junc = ((junc_2x >= 0.50) | (corner_2x >= 0.48)) & (ic_2x >= 0.48) & (ic_max_h | ic_max_v)
    ridge_cand = is_peak | is_junc

    # 2. Local image contrast verification against ±3.0 px normal flanks (rejects empty-canvas noise)
    src_f = sr_base_2x.astype(np.float32)
    cp3 = _remap_lin(src_f, xx + 3.0 * nx, yy + 3.0 * ny)
    cn3 = _remap_lin(src_f, xx - 3.0 * nx, yy - 3.0 * ny)
    diff_p = np.max(np.abs(src_f - cp3), axis=2)
    diff_n = np.max(np.abs(src_f - cn3), axis=2)
    # True line/outline contrasts against at least one normal flank by >= min_contrast_rgb
    contrast_ok = np.maximum(diff_p, diff_n) >= float(min_contrast_rgb)

    # 3. Hysteresis geodesic reconstruction: strong seeds flow continuously down tapering pale tips
    seed_mask = ridge_cand & contrast_ok & (
        (ic_2x >= float(seed_ic_thr))
        | ((ic_2x >= 0.28) & (icov_2x >= 0.38))
    )
    weak_mask = ridge_cand & contrast_ok & (
        (ic_2x >= float(weak_ic_thr))
        & ((icov_2x >= 0.14) | (iedge_2x >= 0.25))
    )
    cand_u8 = (seed_mask | weak_mask).astype(np.uint8)
    # Gently bridge 1-px diagonal micro-gaps strictly inside weak ridge support
    k3 = np.ones((3, 3), dtype=np.uint8)
    bridge = (cv2.morphologyEx(cand_u8, cv2.MORPH_CLOSE, k3) > 0) & contrast_ok & (ic_2x >= float(weak_ic_thr))
    cand_u8 = (cand_u8 > 0) | bridge

    n_cc, cc_map, stats, _ = cv2.connectedComponentsWithStats(cand_u8.astype(np.uint8), connectivity=8)
    if n_cc <= 1:
        skel_2x = np.zeros((h2, w2), dtype=bool)
    else:
        cc_flat = cc_map.ravel()
        seed_hits = np.bincount(cc_flat, weights=seed_mask.ravel().astype(np.int32), minlength=n_cc)
        max_ic = np.zeros(n_cc, dtype=np.float32)
        np.maximum.at(max_ic, cc_flat, ic_2x.ravel())
        cc_areas = stats[:, cv2.CC_STAT_AREA]
        # Keep any component anchored by a strong seed OR a genuine standalone faint line (len >= 10, peak >= 0.24)
        keep_cc = (seed_hits > 0) | ((cc_areas >= 10) & (max_ic >= 0.24))
        keep_cc[0] = False
        skel_2x = keep_cc[cc_map]

    # 3b. Exact 4-connected diagonal bridge closure on `skel_2x`
    # Downstream atomic faces, RAG merging, and Stage-4 planar graph are strictly 4-connected;
    # bridging every 8-connected 2x2 diagonal step with its stronger/closer-color 4-neighbor elbow
    # eliminates diagonal line shattering and beaded pinch junctions without widening strokes.
    if h2 >= 2 and w2 >= 2 and np.any(skel_2x):
        s_tl = skel_2x[:-1, :-1]
        s_tr = skel_2x[:-1, 1:]
        s_bl = skel_2x[1:, :-1]
        s_br = skel_2x[1:, 1:]

        src_u = src_f * (1.0 / 255.0)
        strength = ic_2x + 0.35 * icov_2x
        bridge_add = np.zeros_like(skel_2x)

        # Main diagonal pinch: TL & BR on, TR & BL off -> pick stronger/closer elbow (TR vs BL)
        diag_main = s_tl & s_br & (~s_tr) & (~s_bl)
        if np.any(diag_main):
            ys, xs = np.nonzero(diag_main)
            mid_c = 0.5 * (src_u[ys, xs] + src_u[ys + 1, xs + 1])
            d_tr = np.sqrt(np.mean((src_u[ys, xs + 1] - mid_c) ** 2, axis=1))
            d_bl = np.sqrt(np.mean((src_u[ys + 1, xs] - mid_c) ** 2, axis=1))
            sc_tr = strength[ys, xs + 1] - 0.50 * d_tr
            sc_bl = strength[ys + 1, xs] - 0.50 * d_bl
            pick_tr = sc_tr >= sc_bl
            bridge_add[ys[pick_tr], xs[pick_tr] + 1] = True
            bridge_add[ys[~pick_tr] + 1, xs[~pick_tr]] = True

        # Anti-diagonal pinch: TR & BL on, TL & BR off -> pick stronger/closer elbow (TL vs BR)
        diag_anti = s_tr & s_bl & (~s_tl) & (~s_br)
        if np.any(diag_anti):
            ys, xs = np.nonzero(diag_anti)
            mid_c = 0.5 * (src_u[ys, xs + 1] + src_u[ys + 1, xs])
            d_tl = np.sqrt(np.mean((src_u[ys, xs] - mid_c) ** 2, axis=1))
            d_br = np.sqrt(np.mean((src_u[ys + 1, xs + 1] - mid_c) ** 2, axis=1))
            sc_tl = strength[ys, xs] - 0.50 * d_tl
            sc_br = strength[ys + 1, xs + 1] - 0.50 * d_br
            pick_tl = sc_tl >= sc_br
            bridge_add[ys[pick_tl], xs[pick_tl]] = True
            bridge_add[ys[~pick_tl] + 1, xs[~pick_tl] + 1] = True

        if np.any(bridge_add):
            skel_2x = skel_2x | bridge_add

    # 4. Exact stroke-body reconstruction (full cross-section of thin hairlines + bold ink outlines)
    # Bold strokes (hw > 6 px) have low `ink_center` inside their wide core but high `ink_cov >= 0.62`.
    body_cand = skel_2x | ((icov_2x >= float(body_icov_thr)) & ((ic_2x >= 0.10) | (iedge_2x >= 0.25))) | (icov_2x >= 0.65)
    n_bc, bc_map, bstats, _ = cv2.connectedComponentsWithStats(body_cand.astype(np.uint8), connectivity=8)
    if n_bc <= 1:
        stroke_body_2x = skel_2x.copy()
    else:
        bc_flat = bc_map.ravel()
        skel_hits = np.bincount(bc_flat, weights=skel_2x.ravel().astype(np.int32), minlength=n_bc)
        max_cov = np.zeros(n_bc, dtype=np.float32)
        np.maximum.at(max_cov, bc_flat, icov_2x.ravel())
        bc_areas = bstats[:, cv2.CC_STAT_AREA]
        keep_bc = (skel_hits > 0) | ((bc_areas >= 16) & (max_cov >= 0.68))
        keep_bc[0] = False
        stroke_body_2x = keep_bc[bc_map] | skel_2x

    return LineSkeletonField(
        skel_2x=skel_2x,
        stroke_body_2x=stroke_body_2x,
        ic_2x=ic_2x,
        icov_2x=icov_2x,
    )

"""v4 25-channel structured neural boundary + ink-layer field schema, target rasterizer, decoder, and equivariance transforms.

Channel layout `(25, H, W)` in `[0, 1]` (sigmoid outputs):
  - ch 0:     `boundary`   — sub-pixel boundary probability (sigma = 1.05 px; ALL boundaries: ink walls + lineless color steps)
  - ch 1:     `fg_cov`     — denoised foreground coverage [0, 1]
  - ch 2:     `corner`     — C0 sharp corner vertex heat (sigma = 1.65 px)
  - ch 3:     `slit`       — narrow inter-ring gap / seam heat
  - ch 4..5:  `dx, dy`     — sub-pixel vector [-6, +6] px toward nearest boundary (0.5 + 0.5 * d / 6)
  - ch 6..7:  `cos2t,sin2t`— single-orientation tangent (0.5 + 0.5 * (cos 2θ, sin 2θ))
  - ch 8:     `thickness`  — local shape thickness [0, 32] px
  - ch 9..16: `ridge_0..7` — 8 orientation-binned ridge maps (22.5° per bin, cos² soft assignment, per-bin max!)
  - ch 17..18:`kx, ky`     — direction-invariant curvature vector: 0.5 + 0.5 * tanh(|κ| * R0) * n_hat (R0 = 8 px)
  - ch 19:    `g1`         — G1 tangent-continuous curvature-jump transition heat (sigma = 1.50 px)
  - ch 20:    `junction`   — multi-region (>=3) topological junction heat (T/Y/X, sigma = 1.50 px)
  - ch 21:    `ink_cov`    — pixel coverage [0, 1] of drawn ink strokes/outlines/glyphs (0 on color fills, cel-shadows & bg)
  - ch 22:    `ink_edge`   — sub-pixel boundary probability ONLY on ink-stroke walls/spines (0 on lineless cel-shadow/facet steps!)
  - ch 23:    `ink_center` — sub-pixel Gaussian ridge (sigma = 0.95 px) along 1D medial axis of ink strokes (hw <= 6.5 px)
  - ch 24:    `ink_half_w` — local stroke medial-ball half-width [0, 12] px encoded as hw / 12.0 (constant across stroke cross-section)
"""
from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
from scipy.ndimage import distance_transform_edt
from scipy.spatial import cKDTree

from .boundary_net import BOUNDARY_OFFSET_SPAN_PX, THICKNESS_MAX_PX

V4_OUT_CH = 26
V4_NUM_ORIENT_BINS = 8
V4_CURVATURE_R0_PX = 8.0
INK_HALF_W_MAX_PX = 12.0

CH_BOUNDARY = 0
CH_FG_COV = 1
CH_CORNER = 2
CH_SLIT = 3
CH_DX = 4
CH_DY = 5
CH_COS2T = 6
CH_SIN2T = 7
CH_THICKNESS = 8
CH_RIDGE_START = 9   # 9..16 (8 bins)
CH_RIDGE_END = 17
CH_KX = 17
CH_KY = 18
CH_G1 = 19
CH_JUNCTION = 20
CH_INK_COV = 21
CH_INK_EDGE = 22
CH_INK_CENTER = 23
CH_INK_HALF_W = 24
CH_HIGHLIGHT = 25

# Bin center angles: k * pi / 8 for k = 0..7
ORIENT_BIN_STEP = math.pi / float(V4_NUM_ORIENT_BINS)
# Under horizontal or vertical reflection, theta -> (-theta) mod pi => bin k -> (-k) % 8
_FLIP_BIN_PERM = np.array([(-k) % V4_NUM_ORIENT_BINS for k in range(V4_NUM_ORIENT_BINS)], dtype=np.int64)


@dataclass
class DecodedV4Field:
    boundary: np.ndarray     # (H, W) [0, 1]
    fg_cov: np.ndarray       # (H, W) [0, 1]
    corner: np.ndarray       # (H, W) [0, 1]
    slit: np.ndarray         # (H, W) [0, 1]
    dx: np.ndarray           # (H, W) [-6, +6] px
    dy: np.ndarray           # (H, W) [-6, +6] px
    tx: np.ndarray           # (H, W) unit tangent x
    ty: np.ndarray           # (H, W) unit tangent y
    thickness: np.ndarray    # (H, W) [0, 32] px
    ridge_bins: np.ndarray   # (8, H, W) [0, 1]
    kx: np.ndarray           # (H, W) physical curvature vector x (1/px)
    ky: np.ndarray           # (H, W) physical curvature vector y (1/px)
    kappa_mag: np.ndarray    # (H, W) physical curvature magnitude |κ| (1/px)
    g1: np.ndarray           # (H, W) [0, 1]
    junction: np.ndarray     # (H, W) [0, 1]
    ink_cov: np.ndarray      # (H, W) [0, 1]
    ink_edge: np.ndarray     # (H, W) [0, 1]
    ink_center: np.ndarray   # (H, W) [0, 1]
    ink_half_w: np.ndarray   # (H, W) [0, 12] px
    highlight: np.ndarray | None = None  # (H, W) [0, 1] specular highlight / bright shine coverage


def encode_curvature_vec(kx: np.ndarray, ky: np.ndarray, r0: float = V4_CURVATURE_R0_PX) -> tuple[np.ndarray, np.ndarray]:
    """Encode physical curvature vector `(kx, ky)` (units: 1/px) into `[0, 1]` via `tanh(|κ| * R0) * n_hat`."""
    kmag = np.hypot(kx, ky).astype(np.float64)
    scale = np.tanh(kmag * r0)
    safe = np.maximum(kmag, 1e-12)
    ux = np.where(kmag > 1e-10, (kx / safe) * scale, 0.0)
    uy = np.where(kmag > 1e-10, (ky / safe) * scale, 0.0)
    return (0.5 + 0.5 * ux).astype(np.float32), (0.5 + 0.5 * uy).astype(np.float32)


def decode_curvature_vec(ch_kx: np.ndarray, ch_ky: np.ndarray, r0: float = V4_CURVATURE_R0_PX) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Decode `[0, 1]` encoded curvature channels back to physical `(kx, ky, |κ|)` in `1/px`."""
    ux = (ch_kx.astype(np.float64) * 2.0 - 1.0)
    uy = (ch_ky.astype(np.float64) * 2.0 - 1.0)
    umag = np.hypot(ux, uy)
    umag_c = np.minimum(umag, 0.995)
    kmag = np.arctanh(umag_c) / float(r0)
    safe = np.maximum(umag, 1e-12)
    kx = np.where(umag > 1e-7, (ux / safe) * kmag, 0.0).astype(np.float32)
    ky = np.where(umag > 1e-7, (uy / safe) * kmag, 0.0).astype(np.float32)
    return kx, ky, kmag.astype(np.float32)


def orientation_bin_weights(tx: np.ndarray, ty: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute bracketing bin indices `(k0, k1)` and `cos²` soft weights `(w0, w1)` for tangents `(tx, ty)`."""
    theta = np.arctan2(ty, tx) % math.pi  # [0, pi)
    pos = theta / ORIENT_BIN_STEP
    k0 = np.floor(pos).astype(np.int64) % V4_NUM_ORIENT_BINS
    k1 = (k0 + 1) % V4_NUM_ORIENT_BINS
    frac = pos - np.floor(pos)  # [0, 1)
    c = np.cos(0.5 * math.pi * frac)
    w0 = (c * c).astype(np.float32)
    w1 = (1.0 - w0).astype(np.float32)
    return k0, k1, w0, w1


def decode_v4_tensor(pred: np.ndarray) -> DecodedV4Field:
    """Decode `(25, H, W)` (or legacy `(21, H, W)`) sigmoid output in `[0, 1]` into physical geometric fields."""
    boundary = np.clip(pred[CH_BOUNDARY], 0.0, 1.0).astype(np.float32)
    fg_cov = np.clip(pred[CH_FG_COV], 0.0, 1.0).astype(np.float32)
    corner = np.clip(pred[CH_CORNER], 0.0, 1.0).astype(np.float32)
    slit = np.clip(pred[CH_SLIT], 0.0, 1.0).astype(np.float32)
    dx = ((pred[CH_DX] * 2.0 - 1.0) * BOUNDARY_OFFSET_SPAN_PX).astype(np.float32)
    dy = ((pred[CH_DY] * 2.0 - 1.0) * BOUNDARY_OFFSET_SPAN_PX).astype(np.float32)

    c2 = pred[CH_COS2T] * 2.0 - 1.0
    s2 = pred[CH_SIN2T] * 2.0 - 1.0
    nrm = np.maximum(np.hypot(c2, s2), 1e-6)
    theta = (0.5 * np.arctan2(s2 / nrm, c2 / nrm)).astype(np.float32)
    tx = np.cos(theta).astype(np.float32)
    ty = np.sin(theta).astype(np.float32)
    thickness = (np.clip(pred[CH_THICKNESS], 0.0, 1.0) * THICKNESS_MAX_PX).astype(np.float32)

    ridge_bins = np.clip(pred[CH_RIDGE_START:CH_RIDGE_END], 0.0, 1.0).astype(np.float32)
    kx, ky, kmag = decode_curvature_vec(pred[CH_KX], pred[CH_KY])
    g1 = np.clip(pred[CH_G1], 0.0, 1.0).astype(np.float32)
    junction = np.clip(pred[CH_JUNCTION], 0.0, 1.0).astype(np.float32)

    if pred.shape[0] >= 25:
        ink_cov = np.clip(pred[CH_INK_COV], 0.0, 1.0).astype(np.float32)
        ink_edge = np.clip(pred[CH_INK_EDGE], 0.0, 1.0).astype(np.float32)
        ink_center = np.clip(pred[CH_INK_CENTER], 0.0, 1.0).astype(np.float32)
        ink_half_w = (np.clip(pred[CH_INK_HALF_W], 0.0, 1.0) * INK_HALF_W_MAX_PX).astype(np.float32)
    else:
        z = np.zeros_like(boundary)
        ink_cov = z
        ink_edge = boundary.copy()
        ink_center = z
        ink_half_w = np.clip(0.5 * thickness, 0.0, INK_HALF_W_MAX_PX).astype(np.float32)

    highlight = (
        np.clip(pred[CH_HIGHLIGHT], 0.0, 1.0).astype(np.float32)
        if pred.shape[0] >= 26
        else np.zeros_like(boundary)
    )

    return DecodedV4Field(
        boundary=boundary,
        fg_cov=fg_cov,
        corner=corner,
        slit=slit,
        dx=dx,
        dy=dy,
        tx=tx,
        ty=ty,
        thickness=thickness,
        ridge_bins=ridge_bins,
        kx=kx,
        ky=ky,
        kappa_mag=kmag,
        g1=g1,
        junction=junction,
        ink_cov=ink_cov,
        ink_edge=ink_edge,
        ink_center=ink_center,
        ink_half_w=ink_half_w,
        highlight=highlight,
    )


def transform_v4_target_rot90(tgt: np.ndarray, k: int) -> np.ndarray:
    """Apply `np.rot90(..., k=k)` to a `(21, H, W)` target tensor with exact geometric channel transforms.

    Under `np.rot90(img, k=1)` (90° CCW in image coords `x right, y down`):
      - pixel `(x, y)` -> `(y, W - 1 - x)`
      - 2D vector `(vx, vy)` -> `(vy, -vx)` (applies to `(dx, dy)` AND `(kx, ky)`)
      - double angle `(cos 2θ, sin 2θ)` -> `(-cos 2θ, -sin 2θ)`
      - orientation bin `b` -> `(b + 4) % 8` (since `θ -> (θ - π/2) mod π = (θ + π/2) mod π`)
    """
    k = int(k) % 4
    if k == 0:
        return tgt.copy()
    out = np.rot90(tgt, k=k, axes=(1, 2)).copy()
    dx = out[CH_DX] * 2.0 - 1.0
    dy = out[CH_DY] * 2.0 - 1.0
    c2 = out[CH_COS2T] * 2.0 - 1.0
    s2 = out[CH_SIN2T] * 2.0 - 1.0
    kx = out[CH_KX] * 2.0 - 1.0
    ky = out[CH_KY] * 2.0 - 1.0
    for _ in range(k):
        dx, dy = dy, -dx
        c2, s2 = -c2, -s2
        kx, ky = ky, -kx
    out[CH_DX] = 0.5 + 0.5 * dx
    out[CH_DY] = 0.5 + 0.5 * dy
    out[CH_COS2T] = 0.5 + 0.5 * c2
    out[CH_SIN2T] = 0.5 + 0.5 * s2
    out[CH_KX] = 0.5 + 0.5 * kx
    out[CH_KY] = 0.5 + 0.5 * ky
    if k % 2 == 1:
        out[CH_RIDGE_START:CH_RIDGE_END] = np.roll(out[CH_RIDGE_START:CH_RIDGE_END], shift=4, axis=0)
    return out


def transform_v4_target_flip(tgt: np.ndarray, *, flip_x: bool = False, flip_y: bool = False) -> np.ndarray:
    """Apply horizontal (`flip_x`) and/or vertical (`flip_y`) reflection to a `(21, H, W)` target tensor."""
    out = tgt.copy()
    if flip_x:
        out = out[:, :, ::-1].copy()
        out[CH_DX] = 1.0 - out[CH_DX]
        out[CH_SIN2T] = 1.0 - out[CH_SIN2T]
        out[CH_KX] = 1.0 - out[CH_KX]
        out[CH_RIDGE_START:CH_RIDGE_END] = out[CH_RIDGE_START:CH_RIDGE_END][_FLIP_BIN_PERM]
    if flip_y:
        out = out[:, ::-1, :].copy()
        out[CH_DY] = 1.0 - out[CH_DY]
        out[CH_SIN2T] = 1.0 - out[CH_SIN2T]
        out[CH_KY] = 1.0 - out[CH_KY]
        out[CH_RIDGE_START:CH_RIDGE_END] = out[CH_RIDGE_START:CH_RIDGE_END][_FLIP_BIN_PERM]
    return out


def build_v4_target_from_samples(
    height: int,
    width: int,
    fg_cov: np.ndarray,
    ring_samples: list[dict],
    c0_corners: list[tuple[float, float]],
    g1_points: list[tuple[float, float]],
    junction_points: list[tuple[float, float]],
    *,
    has_analytic_geo: bool = True,
    ink_cov: np.ndarray | None = None,
    medial_pts: np.ndarray | None = None,
    medial_hw: np.ndarray | None = None,
    has_ink_sup: bool = False,
    highlight_cov: np.ndarray | None = None,
) -> np.ndarray:
    """Rasterize exact 26-channel `(26, H, W)` float32 target from sampled boundary curves, nodes, ink & highlights.

    Each item in `ring_samples` is a dict with:
      - `pts`: `(N, 2)` float64 boundary coordinates `(x, y)`
      - `tans`: `(N, 2)` float64 unit tangent vectors `(tx, ty)`
      - `kvec`: `(N, 2)` float64 physical curvature vectors `(kx, ky)` in `1/px` (zeros if `not has_analytic_geo`)
      - `is_ink` (optional): `(N,)` bool mask (`True` on ink-stroke boundaries, `False` on lineless cel-shadow/facet steps)
    """
    target = np.zeros((V4_OUT_CH, height, width), dtype=np.float32)
    target[CH_DX:CH_SIN2T + 1] = 0.5
    target[CH_KX:CH_KY + 1] = 0.5
    target[CH_FG_COV] = np.clip(fg_cov, 0.0, 1.0).astype(np.float32)
    if ink_cov is not None:
        target[CH_INK_COV] = np.clip(ink_cov, 0.0, 1.0).astype(np.float32)
    if highlight_cov is not None:
        target[CH_HIGHLIGHT] = np.clip(highlight_cov, 0.0, 1.0).astype(np.float32)

    fg_bin = target[CH_FG_COV] >= 0.48
    if np.any(fg_bin):
        dt_fg = distance_transform_edt(fg_bin).astype(np.float32)
        target[CH_THICKNESS] = np.clip(2.0 * dt_fg / THICKNESS_MAX_PX, 0.0, 1.0)

    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    pix_xy = np.column_stack([xx.ravel() + 0.5, yy.ravel() + 0.5])

    # Ink medial-axis centerline ridge (ch23) & cross-sectional medial-ball half-width (ch24)
    if has_ink_sup and medial_pts is not None and medial_hw is not None and len(medial_pts) > 0:
        m_pts = np.asarray(medial_pts, dtype=np.float64)
        m_hw = np.asarray(medial_hw, dtype=np.float32)
        # 1) Splat thin/medium stroke centerlines (`hw <= 6.5 px`) via exact per-pixel max (zero Voronoi shadow at T-junctions!)
        thin_w = np.clip((7.0 - m_hw) / 2.5, 0.0, 1.0).astype(np.float32)
        keep_m = thin_w >= 0.02
        if np.any(keep_m):
            mp_k = m_pts[keep_m]
            tw_k = thin_w[keep_m]
            cx_m = np.floor(mp_k[:, 0]).astype(np.int32)
            cy_m = np.floor(mp_k[:, 1]).astype(np.int32)
            ctr_buf = target[CH_INK_CENTER]
            for oy in range(-4, 5):
                py = cy_m + oy
                my_ok = (py >= 0) & (py < height)
                if not np.any(my_ok):
                    continue
                py_s = py[my_ok]
                cx_s = cx_m[my_ok]
                mx_s = mp_k[my_ok, 0]
                my_s = mp_k[my_ok, 1]
                tw_s = tw_k[my_ok]
                dy2 = ((py_s.astype(np.float64) + 0.5) - my_s) ** 2
                for ox in range(-4, 5):
                    px = cx_s + ox
                    mx_ok = (px >= 0) & (px < width)
                    if not np.any(mx_ok):
                        continue
                    d2 = ((px[mx_ok].astype(np.float64) + 0.5) - mx_s[mx_ok]) ** 2 + dy2[mx_ok]
                    val = (tw_s[mx_ok] * np.exp(-0.5 * d2 / (0.95 * 0.95))).astype(np.float32)
                    np.maximum.at(ctr_buf, (py_s[mx_ok], px[mx_ok]), val)

        # 2) Maximal inscribed medial-ball half-width inside stroke + 1.35 px AA collar
        k_q = min(4, len(m_pts))
        mtree = cKDTree(m_pts)
        md, m_idx = mtree.query(pix_xy, k=k_q, distance_upper_bound=INK_HALF_W_MAX_PX + 1.5)
        if k_q == 1:
            md = md[:, None]
            m_idx = m_idx[:, None]
        valid_q = np.isfinite(md)
        any_v = np.any(valid_q, axis=1)
        if np.any(any_v):
            fi = np.flatnonzero(any_v)
            md_f = md[fi]
            idx_f = np.where(valid_q[fi], m_idx[fi], 0)
            hw_cand = np.where(valid_q[fi], m_hw[idx_f], 0.0)
            in_ball = valid_q[fi] & (md_f <= (hw_cand + 1.35))
            best_hw = np.max(np.where(in_ball, hw_cand, 0.0), axis=1)
            pos = best_hw > 0.0
            if np.any(pos):
                fp = fi[pos]
                target[CH_INK_HALF_W, fp // width, fp % width] = np.clip(best_hw[pos] / INK_HALF_W_MAX_PX, 0.0, 1.0)

    valid_rings = [r for r in ring_samples if len(r["pts"]) >= 2]
    if not valid_rings:
        return target

    all_pts = np.vstack([r["pts"] for r in valid_rings]).astype(np.float64)
    all_tans = np.vstack([r["tans"] for r in valid_rings]).astype(np.float64)
    all_kvec = (
        np.vstack([r["kvec"] for r in valid_rings]).astype(np.float64)
        if has_analytic_geo
        else np.zeros_like(all_pts)
    )
    # 1. Nearest-point channels: boundary, dx, dy, cos2t, sin2t, kx, ky
    tree = cKDTree(all_pts)
    dists, nn = tree.query(pix_xy, k=1, distance_upper_bound=BOUNDARY_OFFSET_SPAN_PX + 1.0)
    ok = np.isfinite(dists)
    if np.any(ok):
        f_idx = np.flatnonzero(ok)
        vy, vx = f_idx // width, f_idx % width
        dv = dists[f_idx].astype(np.float32)
        nv = nn[f_idx]

        target[CH_BOUNDARY, vy, vx] = np.exp(-0.5 * (dv / 1.05) ** 2).astype(np.float32)

        sp = all_pts[nv]
        dx = np.clip((sp[:, 0] - (vx.astype(np.float64) + 0.5)) / BOUNDARY_OFFSET_SPAN_PX, -1.0, 1.0)
        dy = np.clip((sp[:, 1] - (vy.astype(np.float64) + 0.5)) / BOUNDARY_OFFSET_SPAN_PX, -1.0, 1.0)
        target[CH_DX, vy, vx] = (0.5 + 0.5 * dx).astype(np.float32)
        target[CH_DY, vy, vx] = (0.5 + 0.5 * dy).astype(np.float32)

        tn = all_tans[nv]
        c2 = tn[:, 0] ** 2 - tn[:, 1] ** 2
        s2 = 2.0 * tn[:, 0] * tn[:, 1]
        target[CH_COS2T, vy, vx] = (0.5 + 0.5 * c2).astype(np.float32)
        target[CH_SIN2T, vy, vx] = (0.5 + 0.5 * s2).astype(np.float32)

        if has_analytic_geo:
            kv = all_kvec[nv]
            ekx, eky = encode_curvature_vec(kv[:, 0], kv[:, 1])
            target[CH_KX, vy, vx] = ekx
            target[CH_KY, vy, vx] = eky

        # Ink-only boundary heat (ch22): since `all_pts[all_is_ink]` is a subset of `all_pts`, `di >= dists`,
        # so querying ONLY `pix_xy[f_idx]` gives 100% identical values at ~10x speed!
        if has_ink_sup:
            all_is_ink = np.concatenate([
                np.asarray(r["is_ink"], dtype=bool) if "is_ink" in r else np.ones(len(r["pts"]), dtype=bool)
                for r in valid_rings
            ])
            if np.any(all_is_ink):
                ink_tree = cKDTree(all_pts[all_is_ink])
                di, _ = ink_tree.query(pix_xy[f_idx], k=1, distance_upper_bound=BOUNDARY_OFFSET_SPAN_PX + 1.0)
                iok = np.isfinite(di)
                if np.any(iok):
                    ii = f_idx[iok]
                    target[CH_INK_EDGE, ii // width, ii % width] = np.exp(-0.5 * (di[iok].astype(np.float32) / 1.05) ** 2)

    # 2. Multi-orientation ridge bins (ch 9..16): per-bin KDTree ensures crossing lines BOTH fire cleanly!
    k0, k1, w0, w1 = orientation_bin_weights(all_tans[:, 0], all_tans[:, 1])
    ridge_rad = 3.8
    for b_idx in range(V4_NUM_ORIENT_BINS):
        m0 = k0 == b_idx
        m1 = k1 == b_idx
        mb = m0 | m1
        if not np.any(mb):
            continue
        pts_b = all_pts[mb]
        wts_b = np.where(m0[mb], w0[mb], w1[mb]).astype(np.float32)
        # Only keep samples with meaningful contribution to bin `b_idx`
        keep_w = wts_b >= 0.04
        if not np.any(keep_w):
            continue
        pts_b = pts_b[keep_w]
        wts_b = wts_b[keep_w]
        # Splat each sample into its local 7x7 pixel neighborhood via vectorized max-reduce (exact per-bin max!)
        cx = np.floor(pts_b[:, 0]).astype(np.int32)
        cy = np.floor(pts_b[:, 1]).astype(np.int32)
        r_int = int(math.ceil(ridge_rad))
        ch_buf = target[CH_RIDGE_START + b_idx]
        for oy in range(-r_int, r_int + 1):
            py = cy + oy
            my = (py >= 0) & (py < height)
            if not np.any(my):
                continue
            py_m = py[my]
            cx_m = cx[my]
            px_s = pts_b[my, 0]
            py_s = pts_b[my, 1]
            ws_m = wts_b[my]
            dy_m = (py_m.astype(np.float64) + 0.5) - py_s
            dy2 = dy_m * dy_m
            for ox in range(-r_int, r_int + 1):
                px = cx_m + ox
                mx = (px >= 0) & (px < width)
                if not np.any(mx):
                    continue
                dx_m = (px[mx].astype(np.float64) + 0.5) - px_s[mx]
                d2 = dx_m * dx_m + dy2[mx]
                val = (ws_m[mx] * np.exp(-0.5 * d2 / (1.05 * 1.05))).astype(np.float32)
                np.maximum.at(ch_buf, (py_m[mx], px[mx]), val)

    # 3. Node heatmaps: C0 corner (ch2), G1 transition (ch19), Junction (ch20)
    def _splat_nodes(ch_id: int, pts_list: list[tuple[float, float]], sigma: float, rad: float) -> None:
        if not pts_list:
            return
        arr = np.asarray(pts_list, dtype=np.float32)
        ntree = cKDTree(arr)
        nd, _ = ntree.query(pix_xy, k=1, distance_upper_bound=rad)
        nok = np.isfinite(nd)
        if np.any(nok):
            ni = np.flatnonzero(nok)
            target[ch_id, ni // width, ni % width] = np.exp(-0.5 * (nd[nok].astype(np.float32) / sigma) ** 2)

    _splat_nodes(CH_CORNER, c0_corners, sigma=1.65, rad=5.5)
    if has_analytic_geo:
        _splat_nodes(CH_G1, g1_points, sigma=1.50, rad=5.0)
    _splat_nodes(CH_JUNCTION, junction_points, sigma=1.50, rad=5.0)

    # 4. ch3: narrow inter-ring slit heatmap (d1 <= d2 and d1 + d2 <= 6.2 => d1 <= 3.1, so restrict strictly to dists <= 3.15!)
    if len(valid_rings) >= 2 and np.any(ok):
        cand_idx = np.flatnonzero(dists <= 3.15)
        if len(cand_idx) > 0:
            sub_xy = pix_xy[cand_idx]
            ring_trees = [cKDTree(r["pts"]) for r in valid_rings]
            d1 = np.full(len(cand_idx), 99.0, dtype=np.float32)
            d2 = np.full(len(cand_idx), 99.0, dtype=np.float32)
            for rt in ring_trees:
                dr, _ = rt.query(sub_xy, k=1, distance_upper_bound=4.2)
                dr_f = np.where(np.isfinite(dr), dr, 99.0).astype(np.float32)
                swap = dr_f < d1
                d2 = np.where(swap, d1, np.minimum(d2, dr_f))
                d1 = np.where(swap, dr_f, d1)
            slit_mask = (d2 < 4.2) & ((d1 + d2) <= 6.2)
            if np.any(slit_mask):
                si = cand_idx[slit_mask]
                asym = np.abs(d1[slit_mask] - d2[slit_mask])
                span_s = np.maximum(d1[slit_mask] + d2[slit_mask], 0.5)
                s_val = np.exp(-0.5 * (asym / 1.10) ** 2) * np.clip(1.25 - span_s / 6.5, 0.15, 1.0)
                target[CH_SLIT, si // width, si % width] = s_val.astype(np.float32)

    return target


__all__ = [
    "V4_OUT_CH",
    "V4_NUM_ORIENT_BINS",
    "V4_CURVATURE_R0_PX",
    "INK_HALF_W_MAX_PX",
    "CH_BOUNDARY",
    "CH_FG_COV",
    "CH_CORNER",
    "CH_SLIT",
    "CH_DX",
    "CH_DY",
    "CH_COS2T",
    "CH_SIN2T",
    "CH_THICKNESS",
    "CH_RIDGE_START",
    "CH_RIDGE_END",
    "CH_KX",
    "CH_KY",
    "CH_G1",
    "CH_JUNCTION",
    "CH_INK_COV",
    "CH_INK_EDGE",
    "CH_INK_CENTER",
    "CH_INK_HALF_W",
    "CH_HIGHLIGHT",
    "DecodedV4Field",
    "encode_curvature_vec",
    "decode_curvature_vec",
    "orientation_bin_weights",
    "decode_v4_tensor",
    "transform_v4_target_rot90",
    "transform_v4_target_flip",
    "build_v4_target_from_samples",
]

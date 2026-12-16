"""Commercial / Advertising-Grade True SVG Gradient Engine (`<linearGradient>` & `<radialGradient>`).

Designed for advertising graphics, logos, posters, stickers (including auto-matted + white-bordered
die-cut art), and smooth illustrations requiring genuine editable SVG 1.1 gradients compatible with
Adobe Illustrator, CorelDRAW, Figma, Inkscape, Chromium, and `resvg`:
  1. Interior-weighted sampling (erodes region rims so dark outlines & background AA never bleed into
     `0%`/`100%` gradient stops).
  2. Exact O(N) tridiagonal hat-basis least-squares stop solver + exact recursive Ramer-Douglas-Peucker
     (RDP) stop pruning (optimal L2 fit with minimal clean stops).
  3. Multi-candidate linear axis estimation combining 2D RGB slope, interior RGB structure tensor
     (handles symmetric `dark -> bright -> dark` metallic/chrome bars & multi-stop rainbows!), spatial
     PCA, and cardinal axes + golden-section fine angular refinement (`< 0.25 deg`).
  4. Full SVG 1.1 radial primitives: concentric circular `(cx, cy, r)`, off-center focal
     `(cx, cy, r, fx, fy)` (for 3D glossy spheres, orbs & spotlights), and rotated elliptical
     `gradientTransform="translate(...) rotate(...) scale(...)"` with fast coordinate refinement.
  5. V5-barrier whole-compartment + pairwise soft-seam merging with immutable `locked_rids` protection
     (transparent exterior/holes, colored outer die-cut borders, and verified V5 crisp strokes) plus
     a per-subregion residual guard so tiny high-contrast details (e.g. eye catchlights) are never swallowed.
"""
from __future__ import annotations

from dataclasses import dataclass
import heapq
import math
import cv2
import numpy as np

from .primitive_fit import _fmt


@dataclass
class SvgOverlaySpec:
    """Feathered rotated elliptical `<radialGradient>` overlay fading smoothly to `stop-opacity="0"`."""
    # `geom = (cx, cy, deg, rx, ry)` in 1x SVG coordinates
    geom: tuple[float, float, float, float, float]
    # `stops = [(offset_01, hex_color, opacity_01), ...]` with last stop strictly `opacity == 0.0`
    stops: list[tuple[float, str, float]]


@dataclass
class SvgFillSpec:
    kind: str  # "solid" | "linear" | "radial" | "radial_focal" | "radial_ellip"
    solid_hex: str
    # "linear":       (x1, y1, x2, y2)
    # "radial":       (cx, cy, r)
    # "radial_focal": (cx, cy, r, fx, fy)
    # "radial_ellip": (cx, cy, deg, rx, ry)
    geom: tuple[float, ...] = ()
    stops: list[tuple[float, str]] | None = None
    overlays: list[SvgOverlaySpec] | None = None


def _rgb_to_hex(r: float, g: float, b: float) -> str:
    ri = max(0, min(255, int(round(r))))
    gi = max(0, min(255, int(round(g))))
    bi = max(0, min(255, int(round(b))))
    return f"#{ri:02x}{gi:02x}{bi:02x}"


def _interior_mask_2x(reg_2x: np.ndarray, bnd_2x: np.ndarray | None = None) -> np.ndarray:
    """Return boolean mask of 2x subpixels strictly inside hard/outer boundaries (away from 2-subpx AA rims).

    When `bnd_2x` is supplied, erodes by 2 subpx ONLY from hard V5 boundaries (`bnd >= 0.30`) so internal
    soft gradient seams retain 100% full interior weight while dark-outline AA fringes are down-weighted.
    """
    h2, w2 = reg_2x.shape
    if h2 < 5 or w2 < 5:
        return np.ones((h2, w2), dtype=bool)
    if bnd_2x is not None and bnd_2x.shape == (h2, w2):
        # Mark any pixel sitting on a V5 hard edge or region change across a non-soft seam
        dh = (reg_2x[:-1, :] != reg_2x[1:, :]) & (np.maximum(bnd_2x[:-1, :], bnd_2x[1:, :]) >= 0.28)
        dv = (reg_2x[:, :-1] != reg_2x[:, 1:]) & (np.maximum(bnd_2x[:, :-1], bnd_2x[:, 1:]) >= 0.28)
        hard = np.zeros((h2, w2), dtype=np.uint8)
        hard[:-1, :] |= dh.astype(np.uint8)
        hard[1:, :] |= dh.astype(np.uint8)
        hard[:, :-1] |= dv.astype(np.uint8)
        hard[:, 1:] |= dv.astype(np.uint8)
        hard |= (bnd_2x >= 0.42).astype(np.uint8)
        hard_dil = cv2.dilate(hard, np.ones((5, 5), dtype=np.uint8)) > 0
        return ~hard_dil
    m = np.zeros((h2, w2), dtype=bool)
    c = reg_2x[1:-1, 1:-1]
    m[1:-1, 1:-1] = (
        (c == reg_2x[:-2, 1:-1])
        & (c == reg_2x[2:, 1:-1])
        & (c == reg_2x[1:-1, :-2])
        & (c == reg_2x[1:-1, 2:])
    )
    return m


def _compute_interior_structure_tensor_2x(
    sr_2x: np.ndarray,
    interior_m: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute per-pixel RGB color structure tensor `(jxx, jyy, jxy)` masked strictly to region interiors."""
    rgb_f = sr_2x.astype(np.float32)
    gx = cv2.Sobel(rgb_f, cv2.CV_32F, 1, 0, ksize=3) * 0.125
    gy = cv2.Sobel(rgb_f, cv2.CV_32F, 0, 1, ksize=3) * 0.125
    jxx = np.sum(gx * gx, axis=2)
    jyy = np.sum(gy * gy, axis=2)
    jxy = np.sum(gx * gy, axis=2)
    m_f = interior_m.astype(np.float32)
    return jxx * m_f, jyy * m_f, jxy * m_f


def _extract_rag_with_bnd(
    reg_2x: np.ndarray,
    bnd_2x: np.ndarray,
    n_reg: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized RAG edges `(ea, eb, shared_len, mean_seam_bnd, perim)`."""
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
        z = np.empty(0, dtype=np.int32)
        return z, z, z, np.empty(0, dtype=np.float32), np.zeros(n_reg, dtype=np.int32)

    lo = np.minimum(ra, rb)
    hi = np.maximum(ra, rb)
    keys = (lo << 32) | hi
    uk, inv, cnt = np.unique(keys, return_inverse=True, return_counts=True)
    bnd_sum = np.bincount(inv, weights=sb, minlength=len(uk))
    ea = (uk >> 32).astype(np.int32)
    eb = (uk & 0xFFFFFFFF).astype(np.int32)
    ew = cnt.astype(np.int32)
    mean_b = (bnd_sum / np.maximum(ew, 1)).astype(np.float32)

    perim = np.bincount(ea, weights=ew, minlength=n_reg).astype(np.int32)
    perim += np.bincount(eb, weights=ew, minlength=n_reg).astype(np.int32)
    return ea, eb, ew, mean_b, perim


def _compute_linear_stats(reg_2x: np.ndarray, sr_smooth_2x: np.ndarray, n_reg: int) -> np.ndarray:
    """Compute exact 16-float additive sufficient statistics per region for O(1) 2D linear RGB fitting."""
    h2, w2 = reg_2x.shape
    scale = float(max(w2, h2))
    yy, xx = np.mgrid[0:h2, 0:w2]
    xf = (xx.ravel().astype(np.float64) + 0.5) / scale
    yf = (yy.ravel().astype(np.float64) + 0.5) / scale
    r_flat = reg_2x.ravel()
    rgb = sr_smooth_2x.reshape(-1, 3).astype(np.float64)

    stats = np.zeros((n_reg, 16), dtype=np.float64)
    stats[:, 0] = np.bincount(r_flat, minlength=n_reg)
    stats[:, 1] = np.bincount(r_flat, weights=xf, minlength=n_reg)
    stats[:, 2] = np.bincount(r_flat, weights=yf, minlength=n_reg)
    stats[:, 3] = np.bincount(r_flat, weights=xf * xf, minlength=n_reg)
    stats[:, 4] = np.bincount(r_flat, weights=xf * yf, minlength=n_reg)
    stats[:, 5] = np.bincount(r_flat, weights=yf * yf, minlength=n_reg)
    for c in range(3):
        cc = rgb[:, c]
        stats[:, 6 + c] = np.bincount(r_flat, weights=cc, minlength=n_reg)
        stats[:, 9 + c] = np.bincount(r_flat, weights=xf * cc, minlength=n_reg)
        stats[:, 12 + c] = np.bincount(r_flat, weights=yf * cc, minlength=n_reg)
    c2 = np.sum(rgb * rgb, axis=1)
    stats[:, 15] = np.bincount(r_flat, weights=c2, minlength=n_reg)
    return stats


def _eval_linear_stats(st: np.ndarray) -> tuple[float, float]:
    """Return `(rmse_const, rmse_lin)` in [0..255] RGB units in O(1) from a 16-float stat vector."""
    n = float(st[0])
    if n <= 1.0:
        return 0.0, 0.0
    sc = st[6:9]
    sc2 = float(st[15])
    sse_const = max(0.0, sc2 - float(np.dot(sc, sc)) / n)
    rmse_const = math.sqrt(sse_const / (3.0 * n))

    sx, sy, sxx, sxy, syy = float(st[1]), float(st[2]), float(st[3]), float(st[4]), float(st[5])
    A = np.array(
        [
            [n, sx, sy],
            [sx, sxx + 1e-8 * n, sxy],
            [sy, sxy, syy + 1e-8 * n],
        ],
        dtype=np.float64,
    )
    B = np.vstack([sc, st[9:12], st[12:15]])
    try:
        W = np.linalg.solve(A, B)
        fit_energy = float(np.sum(W * B))
        sse_lin = max(0.0, sc2 - fit_energy)
    except np.linalg.LinAlgError:
        sse_lin = sse_const
    rmse_lin = math.sqrt(sse_lin / (3.0 * n))
    return rmse_const, rmse_lin


def _solve_hat_stops_1d(
    u: np.ndarray,
    rgb: np.ndarray,
    stop_u: np.ndarray,
    weights: np.ndarray | None = None,
) -> np.ndarray:
    """Exact O(N) weighted least-squares piecewise-linear SVG stop solver (tridiagonal normal system)."""
    k = len(stop_u)
    n = len(u)
    if n == 0:
        return np.zeros((k, 3), dtype=np.float64)
    w = np.ones(n, dtype=np.float64) if weights is None else weights
    sw = float(np.sum(w))
    if sw <= 1e-12:
        out = np.empty((k, 3), dtype=np.float64)
        out[:] = np.mean(rgb, axis=0)
        return np.clip(out, 0.0, 255.0)

    idx = np.clip(np.searchsorted(stop_u, u, side="right") - 1, 0, k - 2)
    du = np.maximum(stop_u[idx + 1] - stop_u[idx], 1e-9)
    t = np.clip((u - stop_u[idx]) / du, 0.0, 1.0)
    b0 = 1.0 - t
    b1 = t

    w00 = w * b0 * b0
    w11 = w * b1 * b1
    w01 = w * b0 * b1

    diag = np.bincount(idx, weights=w00, minlength=k)
    diag += np.bincount(idx + 1, weights=w11, minlength=k)
    off = np.bincount(idx, weights=w01, minlength=k - 1)

    A = np.diag(diag)
    if k > 1:
        row_i = np.arange(k - 1)
        A[row_i, row_i + 1] += off
        A[row_i + 1, row_i] += off

    # Mild second-difference smoothness prior + tiny ridge keeps sparse edge knots clean without oscillations
    lam2 = 2.5e-4 * sw
    if k >= 3:
        for j in range(1, k - 1):
            A[j - 1, j - 1] += lam2
            A[j - 1, j] -= 2.0 * lam2
            A[j - 1, j + 1] += lam2
            A[j, j - 1] -= 2.0 * lam2
            A[j, j] += 4.0 * lam2
            A[j, j + 1] -= 2.0 * lam2
            A[j + 1, j - 1] += lam2
            A[j + 1, j] -= 2.0 * lam2
            A[j + 1, j + 1] += lam2
    lam1 = 2.0e-5 * sw
    for j in range(k - 1):
        A[j, j] += lam1
        A[j, j + 1] -= lam1
        A[j + 1, j] -= lam1
        A[j + 1, j + 1] += lam1
    A[np.arange(k), np.arange(k)] += 1e-7 * sw

    rhs = np.zeros((k, 3), dtype=np.float64)
    wb0 = w * b0
    wb1 = w * b1
    for c in range(3):
        cc = rgb[:, c]
        rhs[:, c] = np.bincount(idx, weights=wb0 * cc, minlength=k) + np.bincount(idx + 1, weights=wb1 * cc, minlength=k)

    try:
        sol = np.linalg.solve(A, rhs)
    except np.linalg.LinAlgError:
        sol = np.tile(np.average(rgb, axis=0, weights=w), (k, 1))
    return np.clip(sol, 0.0, 255.0)


def _eval_stops_1d(u: np.ndarray, stop_u: np.ndarray, stop_rgb: np.ndarray) -> np.ndarray:
    pred = np.empty((len(u), 3), dtype=np.float64)
    for c in range(3):
        pred[:, c] = np.interp(u, stop_u, stop_rgb[:, c])
    return pred


def _weighted_rmse(rgb: np.ndarray, pred: np.ndarray, weights: np.ndarray | None = None) -> float:
    diff2 = np.mean((rgb - pred) ** 2, axis=1)
    if weights is None:
        return float(math.sqrt(max(0.0, float(np.mean(diff2)))))
    sw = float(np.sum(weights))
    if sw <= 1e-12:
        return float(math.sqrt(max(0.0, float(np.mean(diff2)))))
    return float(math.sqrt(max(0.0, float(np.sum(weights * diff2)) / sw)))


def _prune_stops_rdp(
    stop_u: np.ndarray,
    stop_rgb: np.ndarray,
    tol_rgb: float = 1.6,
) -> list[tuple[float, str]]:
    """Exact recursive Ramer-Douglas-Peucker simplification of 1D piecewise-linear RGB gradient stops."""
    n = len(stop_u)
    if n <= 2:
        return [(float(stop_u[i]), _rgb_to_hex(*stop_rgb[i])) for i in range(n)]

    keep = np.zeros(n, dtype=bool)
    keep[0] = True
    keep[-1] = True

    def _rdp(a: int, b: int) -> None:
        if b <= a + 1:
            return
        ua, ub = float(stop_u[a]), float(stop_u[b])
        span = max(ub - ua, 1e-9)
        ca, cb = stop_rgb[a], stop_rgb[b]
        best_i = -1
        best_err = -1.0
        for i in range(a + 1, b):
            t = (float(stop_u[i]) - ua) / span
            interp = ca * (1.0 - t) + cb * t
            err = float(np.max(np.abs(stop_rgb[i] - interp)))
            if err > best_err:
                best_err = err
                best_i = i
        if best_i > a and best_err > tol_rgb:
            keep[best_i] = True
            _rdp(a, best_i)
            _rdp(best_i, b)

    _rdp(0, n - 1)
    idxs = np.flatnonzero(keep)
    return [(float(stop_u[i]), _rgb_to_hex(*stop_rgb[i])) for i in idxs.tolist()]


def _eval_linear_at_angle(
    dx: np.ndarray,
    dy: np.ndarray,
    rgb: np.ndarray,
    weights: np.ndarray | None,
    ang: float,
    stop_u: np.ndarray,
) -> tuple[float, float, float, np.ndarray, np.ndarray]:
    """Evaluate exact hat-basis linear gradient RMSE at angle `ang`."""
    ux = math.cos(ang)
    uy = math.sin(ang)
    t = dx * ux + dy * uy
    t0 = float(np.percentile(t, 0.8))
    t1 = float(np.percentile(t, 99.2))
    span = t1 - t0
    if span < 1.5:
        return 1e9, t0, t1, np.empty(0), np.empty((0, 3))
    u = np.clip((t - t0) / span, 0.0, 1.0)
    s_rgb = _solve_hat_stops_1d(u, rgb, stop_u, weights=weights)
    pred = _eval_stops_1d(u, stop_u, s_rgb)
    rmse = _weighted_rmse(rgb, pred, weights=weights)
    return rmse, t0, t1, s_rgb, pred


def _fit_linear_from_samples(
    xs: np.ndarray,
    ys: np.ndarray,
    rgb: np.ndarray,
    *,
    weights: np.ndarray | None = None,
    st_angle: float | None = None,
    max_stops: int = 8,
    refine: bool = True,
) -> tuple[float, tuple[float, float, float, float], list[tuple[float, str]], np.ndarray]:
    """Fit an optimal multi-stop `<linearGradient>` supporting monotonic, rainbow, AND symmetric metallic bars."""
    n = len(xs)
    if n < 12:
        m = np.mean(rgb, axis=0)
        pred0 = np.tile(m, (n, 1))
        return 1e9, (0.0, 0.0, 1.0, 0.0), [(0.0, _rgb_to_hex(*m))], pred0

    w = np.ones(n, dtype=np.float64) if weights is None else weights
    sw = float(np.sum(w))
    if sw <= 1e-12:
        w = np.ones(n, dtype=np.float64)
        sw = float(n)

    mx = float(np.sum(w * xs) / sw)
    my = float(np.sum(w * ys) / sw)
    dx = xs - mx
    dy = ys - my
    sx = float(np.sum(w * dx * dx))
    sy = float(np.sum(w * dy * dy))
    sxy = float(np.sum(w * dx * dy))

    # Candidate angles (mod pi):
    cands: list[float] = [0.0, math.pi * 0.25, math.pi * 0.5, math.pi * 0.75]
    if st_angle is not None and math.isfinite(st_angle):
        cands.append(st_angle % math.pi)

    # Spatial PCA major & minor axes (aligns cleanly with rotated banners & ribbons)
    pca_ang = 0.5 * math.atan2(2.0 * sxy, sx - sy)
    cands.append(pca_ang % math.pi)
    cands.append((pca_ang + 0.5 * math.pi) % math.pi)

    # Weighted 2D linear RGB plane slope axis
    det = sx * sy - sxy * sxy
    if det > 1e-6:
        mc = np.sum(rgb * w[:, None], axis=0) / sw
        dc = rgb - mc[None, :]
        rx = (w * dx) @ dc
        ry = (w * dy) @ dc
        gx = (sy * rx - sxy * ry) / det
        gy = (-sxy * rx + sx * ry) / det
        m11 = float(np.dot(gx, gx))
        m22 = float(np.dot(gy, gy))
        m12 = float(np.dot(gx, gy))
        if (m11 + m22) > 1e-10:
            cands.append((0.5 * math.atan2(2.0 * m12, m11 - m22)) % math.pi)

    # Deduplicate candidate angles within ~3.5 degrees
    uniq_angs: list[float] = []
    for a in cands:
        a_m = a % math.pi
        if all(min(abs(a_m - u), math.pi - abs(a_m - u)) > 0.06 for u in uniq_angs):
            uniq_angs.append(a_m)

    # Allow +2 internal knots before exact RDP pruning so sharp symmetric metallic peaks (chrome bars)
    # align closely without needing extra overlays while RDP still outputs minimal stops!
    n_st = max(2, min(16, int(max_stops) + 2))
    stop_u = np.linspace(0.0, 1.0, n_st, dtype=np.float64)

    best_rmse = 1e9
    best_ang = 0.0
    best_t0, best_t1 = 0.0, 1.0
    best_srgb = np.empty((0, 3))
    best_pred = np.tile(np.mean(rgb, axis=0), (n, 1))

    for ang in uniq_angs:
        r_a, t0, t1, s_rgb, pred = _eval_linear_at_angle(dx, dy, rgb, w, ang, stop_u)
        if r_a < best_rmse:
            best_rmse, best_ang, best_t0, best_t1, best_srgb, best_pred = r_a, ang, t0, t1, s_rgb, pred

    # Golden-section angular refinement around best candidate (`±14°` -> `< 0.25°`)
    if refine and best_rmse < 1e8:
        lo = best_ang - 0.24
        hi = best_ang + 0.24
        phi = 0.6180339887498949
        c1 = hi - phi * (hi - lo)
        c2 = lo + phi * (hi - lo)
        r1, t0_1, t1_1, sr1, p1 = _eval_linear_at_angle(dx, dy, rgb, w, c1, stop_u)
        r2, t0_2, t1_2, sr2, p2 = _eval_linear_at_angle(dx, dy, rgb, w, c2, stop_u)
        for _ in range(6):
            if r1 < r2:
                hi = c2
                c2, r2, t0_2, t1_2, sr2, p2 = c1, r1, t0_1, t1_1, sr1, p1
                c1 = hi - phi * (hi - lo)
                r1, t0_1, t1_1, sr1, p1 = _eval_linear_at_angle(dx, dy, rgb, w, c1, stop_u)
            else:
                lo = c1
                c1, r1, t0_1, t1_1, sr1, p1 = c2, r2, t0_2, t1_2, sr2, p2
                c2 = lo + phi * (hi - lo)
                r2, t0_2, t1_2, sr2, p2 = _eval_linear_at_angle(dx, dy, rgb, w, c2, stop_u)
        for cand_r, cand_a, ct0, ct1, csr, cp in ((r1, c1, t0_1, t1_1, sr1, p1), (r2, c2, t0_2, t1_2, sr2, p2)):
            if cand_r < best_rmse:
                best_rmse, best_ang, best_t0, best_t1, best_srgb, best_pred = cand_r, cand_a, ct0, ct1, csr, cp

    if len(best_srgb) == 0:
        m = np.mean(rgb, axis=0)
        return 1e9, (mx, my, mx + 1.0, my), [(0.0, _rgb_to_hex(*m))], best_pred

    tol_prune = 0.9 if n_st >= 10 else (1.4 if n_st >= 7 else 2.2)
    stops = _prune_stops_rdp(stop_u, best_srgb, tol_rgb=tol_prune)

    ux = math.cos(best_ang)
    uy = math.sin(best_ang)
    x1 = mx + best_t0 * ux
    y1 = my + best_t0 * uy
    x2 = mx + best_t1 * ux
    y2 = my + best_t1 * uy
    return best_rmse, (x1, y1, x2, y2), stops, best_pred


def _eval_focal_u(
    xs: np.ndarray,
    ys: np.ndarray,
    cx: float,
    cy: float,
    r: float,
    fx: float,
    fy: float,
) -> tuple[np.ndarray, float, float]:
    """Exact SVG 1.1 focal-point `<radialGradient>` parameter `u(x, y) in [0, 1]`.

    Clamps focal `(fx, fy)` strictly inside `0.90 * r` around `(cx, cy)` per SVG 1.1 rendering stability.
    """
    r_eff = max(float(r), 1.5)
    dcx = fx - cx
    dcy = fy - cy
    dfc = math.hypot(dcx, dcy)
    max_fc = 0.90 * r_eff
    if dfc > max_fc and dfc > 1e-9:
        sc = max_fc / dfc
        dcx *= sc
        dcy *= sc
        fx = cx + dcx
        fy = cy + dcy
        dfc = max_fc

    if dfc < 1e-4 * r_eff:
        return np.clip(np.hypot(xs - cx, ys - cy) / r_eff, 0.0, 1.0), fx, fy

    dx = xs - fx
    dy = ys - fy
    qa = dx * dx + dy * dy
    qb = 2.0 * (dx * dcx + dy * dcy)
    qc = dcx * dcx + dcy * dcy - r_eff * r_eff  # strictly negative
    disc = np.maximum(0.0, qb * qb - 4.0 * qa * qc)
    t = (-qb + np.sqrt(disc)) / np.maximum(2.0 * qa, 1e-12)
    u = np.where(qa <= 1e-10, 0.0, np.clip(1.0 / np.maximum(t, 1e-9), 0.0, 1.0))
    return u, fx, fy


def _eval_ellip_u(
    xs: np.ndarray,
    ys: np.ndarray,
    cx: float,
    cy: float,
    ang: float,
    rx: float,
    ry: float,
) -> np.ndarray:
    ca, sa = math.cos(ang), math.sin(ang)
    dx = xs - cx
    dy = ys - cy
    lx = dx * ca + dy * sa
    ly = -dx * sa + dy * ca
    return np.clip(np.hypot(lx / max(rx, 1.5), ly / max(ry, 1.5)), 0.0, 1.0)


def _fit_radial_ellip_from_samples(
    xs: np.ndarray,
    ys: np.ndarray,
    rgb: np.ndarray,
    *,
    weights: np.ndarray | None = None,
    max_stops: int = 8,
    refine: bool = True,
) -> tuple[float, str, tuple[float, ...], list[tuple[float, str]], np.ndarray]:
    """Fit circular, off-center focal `(cx, cy, r, fx, fy)`, AND PCA-oriented rotated elliptical
    `<radialGradient>`, returning `(best_rmse, kind, geom, stops, pred)`."""
    n = len(xs)
    if n < 16:
        m = np.mean(rgb, axis=0)
        return 1e9, "radial", (0.0, 0.0, 1.0), [(0.0, _rgb_to_hex(*m))], np.tile(m, (n, 1))

    w = np.ones(n, dtype=np.float64) if weights is None else weights
    sw = float(np.sum(w))
    if sw <= 1e-12:
        w = np.ones(n, dtype=np.float64)
        sw = float(n)

    lum = 0.299 * rgb[:, 0] + 0.587 * rgb[:, 1] + 0.114 * rgb[:, 2]
    med_c = np.median(rgb, axis=0)
    dev_c = np.linalg.norm(rgb - med_c[None, :], axis=1)

    # Geometric bounding circle & centroid (exact for spheres, buttons, badges, disks!)
    cx_box = 0.5 * (float(np.min(xs)) + float(np.max(xs)))
    cy_box = 0.5 * (float(np.min(ys)) + float(np.max(ys)))
    r_box = float(np.percentile(np.hypot(xs - cx_box, ys - cy_box), 98.5))

    cx_mean = float(np.sum(w * xs) / sw)
    cy_mean = float(np.sum(w * ys) / sw)
    r_mean = float(np.percentile(np.hypot(xs - cx_mean, ys - cy_mean), 98.5))

    # Tight peak extremum centroids (`p98.5` / `p1.5` pinpoints exact 3D specular highlight within ~1 px!)
    peaks: list[tuple[float, float, np.ndarray]] = []
    q_hi = 98.5 if n >= 260 else 94.0
    q_lo = 1.5 if n >= 260 else 6.0
    for mask in (
        lum >= np.percentile(lum, q_hi),
        lum <= np.percentile(lum, q_lo),
        dev_c >= np.percentile(dev_c, q_hi),
    ):
        if int(np.sum(mask)) >= 4:
            px = float(np.mean(xs[mask]))
            py = float(np.mean(ys[mask]))
            if all(math.hypot(px - ox, py - oy) > 2.0 for ox, oy, _ in peaks):
                peaks.append((px, py, mask))

    # Allow +2 internal knots before exact RDP pruning so sharp symmetric metallic peaks (chrome bars)
    # align closely without needing extra overlays while RDP still outputs minimal stops!
    n_st = max(2, min(16, int(max_stops) + 2))
    stop_u = np.linspace(0.0, 1.0, n_st, dtype=np.float64)
    tol_prune = 0.9 if n_st >= 10 else (1.4 if n_st >= 7 else 2.2)

    best_rmse = 1e9
    best_kind = "radial"
    best_geom: tuple[float, ...] = (cx_box, cy_box, max(r_box, 2.0))
    best_srgb = np.empty((0, 3))
    best_pred = np.tile(np.mean(rgb, axis=0), (n, 1))

    # --- Family A: Concentric Circular + Off-Center Focal Radial `(cx, cy, r, fx, fy)` ---
    best_foc_rmse = 1e9
    best_foc_params: tuple[float, float, float, float, float] | None = None
    best_foc_srgb = np.empty((0, 3))
    best_foc_pred = best_pred

    foc_inits: list[tuple[float, float, float, float, float]] = []
    if r_box >= 2.5:
        foc_inits.append((cx_box, cy_box, r_box, cx_box, cy_box))
        for px, py, _ in peaks:
            foc_inits.append((cx_box, cy_box, r_box, px, py))
    if r_mean >= 2.5 and math.hypot(cx_mean - cx_box, cy_mean - cy_box) > 1.5:
        foc_inits.append((cx_mean, cy_mean, r_mean, cx_mean, cy_mean))
        for px, py, _ in peaks:
            foc_inits.append((cx_mean, cy_mean, r_mean, px, py))
    for px, py, _ in peaks:
        rp = float(np.percentile(np.hypot(xs - px, ys - py), 98.0))
        if rp >= 2.5:
            foc_inits.append((px, py, rp, px, py))

    for cx0, cy0, r0, fx0, fy0 in foc_inits:
        u_f, fx_c, fy_c = _eval_focal_u(xs, ys, cx0, cy0, r0, fx0, fy0)
        s_rgb = _solve_hat_stops_1d(u_f, rgb, stop_u, weights=w)
        pred = _eval_stops_1d(u_f, stop_u, s_rgb)
        rm = _weighted_rmse(rgb, pred, weights=w)
        if rm < best_foc_rmse:
            best_foc_rmse = rm
            best_foc_params = (cx0, cy0, r0, fx_c, fy_c)
            best_foc_srgb = s_rgb
            best_foc_pred = pred

    # Fast 2-scale coordinate refinement on the winning focal-radial hypothesis
    if refine and best_foc_params is not None and best_foc_rmse > 0.6:
        cx_c, cy_c, r_c, fx_c, fy_c = best_foc_params
        for frac in (0.06, 0.02):
            step = max(0.6, frac * r_c)
            for _sweep in range(2):
                moved = False
                for dim in (3, 4, 2, 0, 1):  # Refine focal (fx, fy) and radius r FIRST, then outer center (cx, cy)
                    for sgn in (-1.0, 1.0):
                        cand = [cx_c, cy_c, r_c, fx_c, fy_c]
                        cand[dim] += sgn * step
                        if cand[2] < 2.0:
                            continue
                        u_try, fx_n, fy_n = _eval_focal_u(xs, ys, cand[0], cand[1], cand[2], cand[3], cand[4])
                        sr_try = _solve_hat_stops_1d(u_try, rgb, stop_u, weights=w)
                        p_try = _eval_stops_1d(u_try, stop_u, sr_try)
                        rm_try = _weighted_rmse(rgb, p_try, weights=w)
                        if rm_try < best_foc_rmse - 1e-4:
                            best_foc_rmse = rm_try
                            cx_c, cy_c, r_c, fx_c, fy_c = cand[0], cand[1], cand[2], fx_n, fy_n
                            best_foc_srgb = sr_try
                            best_foc_pred = p_try
                            moved = True
                            break
                if not moved:
                    break
        best_foc_params = (cx_c, cy_c, r_c, fx_c, fy_c)

    if best_foc_params is not None:
        cx_c, cy_c, r_c, fx_c, fy_c = best_foc_params
        best_rmse = best_foc_rmse
        if math.hypot(fx_c - cx_c, fy_c - cy_c) >= 0.035 * r_c:
            best_kind = "radial_focal"
            best_geom = (cx_c, cy_c, r_c, fx_c, fy_c)
        else:
            best_kind = "radial"
            best_geom = (cx_c, cy_c, r_c)
        best_srgb = best_foc_srgb
        best_pred = best_foc_pred

    # --- Family B: Rotated Elliptical Radial `(cx, cy, deg, rx, ry)` ---
    best_el_rmse = 1e9
    best_el_params: tuple[float, float, float, float, float] | None = None
    best_el_srgb = np.empty((0, 3))
    best_el_pred = best_pred

    el_inits: list[tuple[float, float, float, float, float]] = []

    # 1) Geometric spatial PCA ellipse (EXACT for rotated elliptical spotlights & badges!)
    dx_g = xs - cx_mean
    dy_g = ys - cy_mean
    gxx = float(np.sum(w * dx_g * dx_g) / sw)
    gyy = float(np.sum(w * dy_g * dy_g) / sw)
    gxy = float(np.sum(w * dx_g * dy_g) / sw)
    ang_g = 0.5 * math.atan2(2.0 * gxy, gxx - gyy)
    ca_g, sa_g = math.cos(ang_g), math.sin(ang_g)
    lx_g = dx_g * ca_g + dy_g * sa_g
    ly_g = -dx_g * sa_g + dy_g * ca_g
    rx_g = float(np.percentile(np.abs(lx_g), 98.5))
    ry_g = float(np.percentile(np.abs(ly_g), 98.5))
    if rx_g >= 2.5 and ry_g >= 2.5:
        ratio_g = max(rx_g, ry_g) / min(rx_g, ry_g)
        if 1.12 <= ratio_g <= 5.5:
            el_inits.append((cx_mean, cy_mean, ang_g, rx_g, ry_g))
            if math.hypot(cx_box - cx_mean, cy_box - cy_mean) > 1.5:
                el_inits.append((cx_box, cy_box, ang_g, rx_g, ry_g))

    # 2) Highlight-lobe weighted PCA ellipse around each peak centroid
    for px, py, core in peaks:
        dx_p = xs - px
        dy_p = ys - py
        c_peak = np.mean(rgb[core], axis=0)
        cdist = np.linalg.norm(rgb - c_peak[None, :], axis=1)
        c_span = max(float(np.percentile(cdist, 90.0)), 1.0)
        w_lobe = w * np.exp(-1.1 * (cdist / c_span) ** 2)
        sw_l = float(np.sum(w_lobe))
        if sw_l > 1e-6:
            cxx = float(np.sum(w_lobe * dx_p * dx_p) / sw_l)
            cyy = float(np.sum(w_lobe * dy_p * dy_p) / sw_l)
            cxy = float(np.sum(w_lobe * dx_p * dy_p) / sw_l)
            ang_p = 0.5 * math.atan2(2.0 * cxy, cxx - cyy)
            ca_p, sa_p = math.cos(ang_p), math.sin(ang_p)
            lx_p = dx_p * ca_p + dy_p * sa_p
            ly_p = -dx_p * sa_p + dy_p * ca_p
            rx_p = float(np.percentile(np.abs(lx_p), 98.0))
            ry_p = float(np.percentile(np.abs(ly_p), 98.0))
            if rx_p >= 2.5 and ry_p >= 2.5:
                ratio_p = max(rx_p, ry_p) / min(rx_p, ry_p)
                if 1.12 <= ratio_p <= 5.5:
                    el_inits.append((px, py, ang_p, rx_p, ry_p))

    for cx0, cy0, ang0, rx0, ry0 in el_inits:
        u_e = _eval_ellip_u(xs, ys, cx0, cy0, ang0, rx0, ry0)
        sr_e = _solve_hat_stops_1d(u_e, rgb, stop_u, weights=w)
        p_e = _eval_stops_1d(u_e, stop_u, sr_e)
        rm_e = _weighted_rmse(rgb, p_e, weights=w)
        if rm_e < best_el_rmse:
            best_el_rmse = rm_e
            best_el_params = (cx0, cy0, ang0, rx0, ry0)
            best_el_srgb = sr_e
            best_el_pred = p_e

    # Fast 2-scale coordinate refinement on winning rotated ellipse (only if competitive with focal/circular)
    if refine and best_el_params is not None and best_el_rmse > 0.6 and best_el_rmse < 1.35 * best_rmse:
        cx_e, cy_e, ang_e, rx_e, ry_e = best_el_params
        r_ref = min(rx_e, ry_e)
        for frac, d_ang in ((0.08, 0.10), (0.025, 0.03)):
            step_pos = max(0.7, frac * r_ref)
            steps = (step_pos, step_pos, d_ang, max(0.8, frac * rx_e), max(0.8, frac * ry_e))
            for dim in range(5):
                for sgn in (-1.0, 1.0):
                    cand = [cx_e, cy_e, ang_e, rx_e, ry_e]
                    cand[dim] += sgn * steps[dim]
                    if cand[3] < 2.0 or cand[4] < 2.0:
                        continue
                    ratio_c = max(cand[3], cand[4]) / min(cand[3], cand[4])
                    if ratio_c > 6.0:
                        continue
                    u_try = _eval_ellip_u(xs, ys, cand[0], cand[1], cand[2], cand[3], cand[4])
                    sr_try = _solve_hat_stops_1d(u_try, rgb, stop_u, weights=w)
                    p_try = _eval_stops_1d(u_try, stop_u, sr_try)
                    rm_try = _weighted_rmse(rgb, p_try, weights=w)
                    if rm_try < best_el_rmse - 1e-4:
                        best_el_rmse = rm_try
                        cx_e, cy_e, ang_e, rx_e, ry_e = cand
                        best_el_srgb = sr_try
                        best_el_pred = p_try
                        break
        best_el_params = (cx_e, cy_e, ang_e, rx_e, ry_e)

    # Prefer elliptical over circular/focal if it gives meaningful accuracy gain (>= 5% lower RMSE)
    if best_el_params is not None and best_el_rmse < 0.95 * best_rmse:
        cx_e, cy_e, ang_e, rx_e, ry_e = best_el_params
        best_rmse = best_el_rmse
        best_kind = "radial_ellip"
        best_geom = (cx_e, cy_e, math.degrees(ang_e), rx_e, ry_e)
        best_srgb = best_el_srgb
        best_pred = best_el_pred

    if len(best_srgb) == 0:
        m = np.mean(rgb, axis=0)
        return 1e9, "radial", (cx_box, cy_box, max(r_box, 2.0)), [(0.0, _rgb_to_hex(*m))], best_pred

    stops = _prune_stops_rdp(stop_u, best_srgb, tol_rgb=tol_prune)
    return best_rmse, best_kind, best_geom, stops, best_pred


def _eval_alpha_hat_1d(u: np.ndarray, stop_u: np.ndarray, alphas: np.ndarray) -> np.ndarray:
    return np.interp(u, stop_u, alphas)


def _solve_feathered_alpha_profile(
    u: np.ndarray,
    res: np.ndarray,
    diff_c: np.ndarray,
    weights: np.ndarray,
    stop_u: np.ndarray,
) -> np.ndarray:
    """Solve exact 1D hat-basis LS for monotonic non-increasing opacity `alpha(u)` with `alpha(1.0) == 0.0`."""
    k = len(stop_u)
    m_free = k - 1  # last stop pinned strictly to 0.0 -> zero outer step seam!
    n = len(u)
    if n == 0 or m_free < 1:
        return np.zeros(k, dtype=np.float64)

    idx = np.clip(np.searchsorted(stop_u, u, side="right") - 1, 0, k - 2)
    du = np.maximum(stop_u[idx + 1] - stop_u[idx], 1e-9)
    t = np.clip((u - stop_u[idx]) / du, 0.0, 1.0)
    b0 = 1.0 - t
    b1 = t

    d2 = np.sum(diff_c * diff_c, axis=1)
    rd = np.sum(res * diff_c, axis=1)
    wd2 = weights * d2
    wrd = weights * rd
    sw = float(np.sum(wd2))
    if sw <= 1e-9:
        return np.zeros(k, dtype=np.float64)

    diag = np.bincount(idx, weights=wd2 * b0 * b0, minlength=k)
    diag += np.bincount(idx + 1, weights=wd2 * b1 * b1, minlength=k)
    off = np.bincount(idx, weights=wd2 * b0 * b1, minlength=k - 1)
    rhs_full = np.bincount(idx, weights=wrd * b0, minlength=k) + np.bincount(idx + 1, weights=wrd * b1, minlength=k)

    A = np.diag(diag[:m_free].copy())
    for j in range(m_free - 1):
        A[j, j + 1] += off[j]
        A[j + 1, j] += off[j]

    # Mild smoothness prior on opacity profile (including smooth zero-slope entry into alpha[-1]=0)
    lam1 = 2.0e-3 * sw
    for j in range(m_free):
        A[j, j] += lam1
        if j + 1 < m_free:
            A[j, j + 1] -= lam1
            A[j + 1, j] -= lam1
            A[j + 1, j + 1] += lam1
    A[np.arange(m_free), np.arange(m_free)] += 1e-5 * sw

    try:
        sol = np.linalg.solve(A, rhs_full[:m_free])
    except np.linalg.LinAlgError:
        sol = np.zeros(m_free, dtype=np.float64)

    al = np.zeros(k, dtype=np.float64)
    al[:m_free] = np.clip(sol, 0.0, 0.98)
    # Enforce smooth monotonic airbrush decay from center to exact 0.0 outer edge (prevents bullseye or pill rims!)
    for j in range(m_free - 2, -1, -1):
        if al[j] < al[j + 1]:
            al[j] = al[j + 1]
    if k >= 5 and al[0] > 1e-4:
        # Smooth outer feather shoulder: guarantees a velvety fade across u=0.5..1.0 instead of a sharp drop at 0.75..1.0
        al[2] = min(al[2], 0.82 * al[0])
        al[3] = min(al[3], 0.45 * al[0], 0.72 * al[2])
    al[-1] = 0.0
    return al


def _eval_feathered_overlay_ellipse(
    xs: np.ndarray,
    ys: np.ndarray,
    rgb: np.ndarray,
    pred_cur: np.ndarray,
    weights: np.ndarray,
    cx: float,
    cy: float,
    ang: float,
    rx: float,
    ry: float,
    stop_u: np.ndarray,
    c_init: np.ndarray,
) -> tuple[float, np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate exact 2-step alternating SVG 1.1 source-over feathered ellipse `(sse_gain, c_ov, alphas, pred_new)`."""
    u = _eval_ellip_u(xs, ys, cx, cy, ang, rx, ry)
    act = u < 0.999
    if int(np.sum(act)) < 10:
        return 0.0, c_init, np.zeros(len(stop_u), dtype=np.float64), pred_cur

    u_a = u[act]
    rgb_a = rgb[act]
    p_a = pred_cur[act]
    w_a = weights[act]
    res_a = rgb_a - p_a

    c_ov = np.clip(c_init.astype(np.float64), 0.0, 255.0)
    alphas = np.zeros(len(stop_u), dtype=np.float64)
    for _ in range(2):
        diff_a = c_ov[None, :] - p_a
        alphas = _solve_feathered_alpha_profile(u_a, res_a, diff_a, w_a, stop_u)
        if alphas[0] < 0.05:
            return 0.0, c_ov, alphas, pred_cur
        a_px = _eval_alpha_hat_1d(u_a, stop_u, alphas)
        wa2 = w_a * a_px * a_px
        den = float(np.sum(wa2))
        if den > 1e-8:
            num = np.sum((w_a * a_px)[:, None] * (rgb_a - (1.0 - a_px)[:, None] * p_a), axis=0)
            c_ov = np.clip(num / den, 0.0, 255.0)

    diff_a = c_ov[None, :] - p_a
    alphas = _solve_feathered_alpha_profile(u_a, res_a, diff_a, w_a, stop_u)
    if alphas[0] < 0.08:
        return 0.0, c_ov, alphas, pred_cur

    a_px = _eval_alpha_hat_1d(u_a, stop_u, alphas)
    new_a = p_a + a_px[:, None] * (c_ov[None, :] - p_a)
    sse_old = float(np.sum(w_a * np.mean(res_a * res_a, axis=1)))
    sse_new = float(np.sum(w_a * np.mean((rgb_a - new_a) ** 2, axis=1)))
    gain = sse_old - sse_new
    if gain <= 0.0:
        return 0.0, c_ov, alphas, pred_cur
    pred_new = pred_cur.copy()
    pred_new[act] = new_a
    return gain, c_ov, alphas, pred_new


def _fit_feathered_overlays_from_samples(
    xs: np.ndarray,
    ys: np.ndarray,
    rgb: np.ndarray,
    weights: np.ndarray,
    pred_base: np.ndarray,
    *,
    is_core: np.ndarray | None = None,
    max_overlays: int = 4,
    target_rmse: float = 3.8,
    min_rmse_drop: float = 0.35,
    refine: bool = True,
) -> tuple[float, list[SvgOverlaySpec], np.ndarray]:
    """Greedily fit localized feathered `<radialGradient stop-opacity="0">` overlays to smooth multi-lobe residuals.

    Uses exact area-integrated SSE lobe scoring (`cw_s * ||mean_r||^2`) + coarse-grid connected-component isolation
    so giant separated lobes (left/right cheek blush, left/right bust highlights, thigh glow) fit cleanly first.
    """
    n = len(xs)
    pred_cur = pred_base.copy()
    sw = float(np.sum(weights))
    if n < 32 or sw <= 1e-9 or max_overlays <= 0:
        return _weighted_rmse(rgb, pred_cur, weights=weights), [], pred_cur

    cur_rmse = _weighted_rmse(rgb, pred_cur, weights=weights)
    if cur_rmse <= target_rmse:
        return cur_rmse, [], pred_cur

    x_min, x_max = float(np.min(xs)), float(np.max(xs))
    y_min, y_max = float(np.min(ys)), float(np.max(ys))
    span_x = max(x_max - x_min, 1.0)
    span_y = max(y_max - y_min, 1.0)
    cs = max(4.0, min(12.0, max(span_x, span_y) / 28.0))
    gw = max(3, min(52, int(math.ceil(span_x / cs)) + 1))
    gh = max(3, min(52, int(math.ceil(span_y / cs)) + 1))
    gx_i = np.clip(((xs - x_min) / max(span_x, 1e-6) * (gw - 1)).astype(np.int32), 0, gw - 1)
    gy_i = np.clip(((ys - y_min) / max(span_y, 1e-6) * (gh - 1)).astype(np.int32), 0, gh - 1)
    cell_flat = gy_i * gw + gx_i
    n_cells = gh * gw

    # Strictly interior weights for peak seeding (never seed an overlay on an outline AA rim!)
    if is_core is not None:
        w_seed = np.where(is_core, weights, 0.0)
    else:
        w_seed = np.where(weights >= 0.25 * float(np.max(weights)), weights, 0.0)
    if float(np.sum(w_seed)) < 1e-6:
        w_seed = weights
    min_cell_w = max(1e-4, 0.0006 * float(np.sum(w_seed)))

    stop_u = np.array([0.0, 0.25, 0.50, 0.75, 1.0], dtype=np.float64)
    overlays: list[SvgOverlaySpec] = []
    banned_cells = np.zeros((gh, gw), dtype=bool)
    consec_fails = 0

    for _ in range(int(max_overlays) + 3):
        if len(overlays) >= int(max_overlays) or cur_rmse <= target_rmse or consec_fails >= 3:
            break
        res = rgb - pred_cur
        # Smooth residual field on coarse grid & rank by exact area-integrated SSE energy `cw_s * ||mean_r||^2`
        cw = np.bincount(cell_flat, weights=w_seed, minlength=n_cells).reshape(gh, gw).astype(np.float32)
        cr = np.zeros((gh, gw, 3), dtype=np.float32)
        for ch in range(3):
            cr[:, :, ch] = np.bincount(cell_flat, weights=w_seed * res[:, ch], minlength=n_cells).reshape(gh, gw)
        cw_s = cv2.GaussianBlur(cw, (3, 3), 0.95, borderType=cv2.BORDER_CONSTANT)
        cr_s = cv2.GaussianBlur(cr, (3, 3), 0.95, borderType=cv2.BORDER_CONSTANT)
        valid_c = (cw_s >= min_cell_w) & (~banned_cells)
        if not bool(np.any(valid_c)):
            break
        mean_r = cr_s / np.maximum(cw_s[:, :, None], 1e-5)
        e_score = np.where(valid_c, cw_s * np.sum(mean_r * mean_r, axis=2), 0.0)
        py_c, px_c = np.unravel_index(int(np.argmax(e_score)), (gh, gw))
        if float(e_score[py_c, px_c]) <= 1e-6:
            break
        peak_vec = mean_r[py_c, px_c].astype(np.float64)
        peak_mag = float(np.linalg.norm(peak_vec))
        if peak_mag < 7.0:
            break
        d_vec = peak_vec / peak_mag

        # Connected-component flood-fill on coarse grid isolates THIS single lobe (separates left vs right cheek/bust!)
        cell_proj = np.sum(mean_r * d_vec[None, None, :].astype(np.float32), axis=2)
        lobe_grid = (cw_s >= 0.35 * min_cell_w) & (cell_proj >= 0.22 * peak_mag)
        lobe_grid[py_c, px_c] = True
        comp_mask = np.zeros((gh, gw), dtype=bool)
        stack = [(int(py_c), int(px_c))]
        comp_mask[py_c, px_c] = True
        while stack:
            cy_q, cx_q = stack.pop()
            for dy_q, dx_q in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                ny_q, nx_q = cy_q + dy_q, cx_q + dx_q
                if 0 <= ny_q < gh and 0 <= nx_q < gw and (not comp_mask[ny_q, nx_q]) and lobe_grid[ny_q, nx_q]:
                    comp_mask[ny_q, nx_q] = True
                    stack.append((ny_q, nx_q))

        pt_proj = res @ d_vec
        in_lobe = comp_mask[gy_i, gx_i] & (pt_proj > 0.15 * peak_mag)
        if int(np.sum(in_lobe)) < 8:
            banned_cells[comp_mask] = True
            consec_fails += 1
            continue

        w_l = weights[in_lobe] * (pt_proj[in_lobe] ** 2)
        sw_l = float(np.sum(w_l))
        if sw_l <= 1e-9:
            banned_cells[comp_mask] = True
            consec_fails += 1
            continue
        xl = xs[in_lobe]
        yl = ys[in_lobe]
        cx0 = float(np.sum(w_l * xl) / sw_l)
        cy0 = float(np.sum(w_l * yl) / sw_l)
        dxl = xl - cx0
        dyl = yl - cy0
        cxx = float(np.sum(w_l * dxl * dxl) / sw_l)
        cyy = float(np.sum(w_l * dyl * dyl) / sw_l)
        cxy = float(np.sum(w_l * dxl * dyl) / sw_l)
        ang0 = 0.5 * math.atan2(2.0 * cxy, cxx - cyy)
        ca, sa = math.cos(ang0), math.sin(ang0)
        lx = dxl * ca + dyl * sa
        ly = -dxl * sa + dyl * ca
        sx_std = math.sqrt(max(float(np.sum(w_l * lx * lx) / sw_l), 4.0))
        sy_std = math.sqrt(max(float(np.sum(w_l * ly * ly) / sw_l), 4.0))

        # Core target color initialization from peak of lobe
        top_thr = float(np.percentile(pt_proj[in_lobe], 75.0))
        core_m = in_lobe & (pt_proj >= top_thr)
        c_init = np.mean(rgb[core_m], axis=0) if int(np.sum(core_m)) >= 4 else np.mean(rgb[in_lobe], axis=0)

        # Test 3 initial radius scales (tight core, standard airbrush, wide soft falloff)
        best_gain = 0.0
        best_params = [cx0, cy0, ang0, max(6.0, 2.5 * sx_std), max(6.0, 2.5 * sy_std)]
        best_c = c_init
        best_al = np.zeros(len(stop_u), dtype=np.float64)
        best_pred = pred_cur

        for r_scale in (2.15, 2.85, 3.55):
            rx_t = max(6.0, r_scale * sx_std)
            ry_t = max(6.0, r_scale * sy_std)
            if max(rx_t, ry_t) / min(rx_t, ry_t) > 6.5:
                if rx_t > ry_t:
                    ry_t = rx_t / 6.5
                else:
                    rx_t = ry_t / 6.5
            g_t, c_t, al_t, p_t = _eval_feathered_overlay_ellipse(
                xs, ys, rgb, pred_cur, weights, cx0, cy0, ang0, rx_t, ry_t, stop_u, c_init,
            )
            if g_t > best_gain:
                best_gain = g_t
                best_params = [cx0, cy0, ang0, rx_t, ry_t]
                best_c, best_al, best_pred = c_t, al_t, p_t

        if best_gain <= 1e-6:
            banned_cells[comp_mask] = True
            consec_fails += 1
            continue

        # Fast 1-scale coordinate refinement on `(rx, ry, cx, cy, ang)`
        if refine:
            cx_e, cy_e, ang_e, rx_e, ry_e = best_params
            r_ref = min(rx_e, ry_e)
            steps = (max(1.0, 0.14 * r_ref), max(1.0, 0.14 * r_ref), 0.14, max(1.2, 0.18 * rx_e), max(1.2, 0.18 * ry_e))
            for dim in (3, 4, 0, 1, 2):
                for sgn in (-1.0, 1.0):
                    cand = [cx_e, cy_e, ang_e, rx_e, ry_e]
                    cand[dim] += sgn * steps[dim]
                    if cand[3] < 4.5 or cand[4] < 4.5:
                        continue
                    if max(cand[3], cand[4]) / min(cand[3], cand[4]) > 7.0:
                        continue
                    g_try, c_try, al_try, p_try = _eval_feathered_overlay_ellipse(
                        xs, ys, rgb, pred_cur, weights, cand[0], cand[1], cand[2], cand[3], cand[4], stop_u, best_c,
                    )
                    if g_try > best_gain * 1.005:
                        best_gain = g_try
                        cx_e, cy_e, ang_e, rx_e, ry_e = cand
                        best_c, best_al, best_pred = c_try, al_try, p_try
                        break
            best_params = [cx_e, cy_e, ang_e, rx_e, ry_e]

        new_rmse = _weighted_rmse(rgb, best_pred, weights=weights)
        drop = cur_rmse - new_rmse
        # Also evaluate LOCAL lobe fidelity inside the overlay's core (`u < 0.75`): on large oil-painting or
        # canvas-spanning compartments (e.g. 400k-subpx dark coat with warm burnt-sienna brushwork), a rich
        # localized 30-RGB patch may only reduce GLOBAL RMSE by ~0.18 RGB while slashing LOCAL error by 10+ RGB!
        u_best = _eval_ellip_u(xs, ys, best_params[0], best_params[1], best_params[2], best_params[3], best_params[4])
        loc_m = u_best < 0.75
        loc_area_subpx = float(np.sum(weights[loc_m])) if bool(np.any(loc_m)) else 0.0
        loc_drop = 0.0
        if loc_area_subpx >= 360.0:
            loc_old = _weighted_rmse(rgb[loc_m], pred_cur[loc_m], weights=weights[loc_m])
            loc_new = _weighted_rmse(rgb[loc_m], best_pred[loc_m], weights=weights[loc_m])
            loc_drop = loc_old - loc_new
        glob_ok = (drop >= min_rmse_drop) or ((drop / max(cur_rmse, 1e-6)) >= 0.045)
        loc_ok = (loc_area_subpx >= 400.0) and (loc_drop >= 4.2) and (best_al[0] >= 0.20)
        if (not glob_ok and not loc_ok) or best_al[0] < 0.11:
            banned_cells[comp_mask] = True
            consec_fails += 1
            continue

        hx_ov = _rgb_to_hex(*best_c)
        # Prune redundant intermediate opacity stops while preserving 0% and exact 100% (`opacity=0.0`)
        ov_stops: list[tuple[float, str, float]] = [(0.0, hx_ov, round(float(best_al[0]), 3))]
        for j_s in range(1, len(stop_u) - 1):
            u_j = float(stop_u[j_s])
            a_j = float(best_al[j_s])
            a_lin = 0.5 * (float(best_al[j_s - 1]) + float(best_al[j_s + 1]))
            if abs(a_j - a_lin) >= 0.03 or j_s == 2:
                ov_stops.append((u_j, hx_ov, round(a_j, 3)))
        ov_stops.append((1.0, hx_ov, 0.0))

        cx_e, cy_e, ang_e, rx_e, ry_e = best_params
        overlays.append(
            SvgOverlaySpec(
                geom=(cx_e, cy_e, math.degrees(ang_e), rx_e, ry_e),
                stops=ov_stops,
            )
        )
        pred_cur = best_pred
        cur_rmse = new_rmse
        consec_fails = 0

    return cur_rmse, overlays, pred_cur


def _check_compartment_fit_guard(
    rgb: np.ndarray,
    pred: np.ndarray,
    weights: np.ndarray,
    sub_rids: np.ndarray,
    max_grad_rmse: float,
    *,
    is_core: np.ndarray | None = None,
) -> bool:
    """Verify global RMSE, core p98 tail error, AND per-subregion mean error so crisp small details (e.g. eye
    catchlights) are NEVER swallowed into a global gradient fit while ignoring 2-subpx outline AA rim fringes."""
    err_px = np.sqrt(np.mean((rgb - pred) ** 2, axis=1))
    sw = float(np.sum(weights))
    rmse = float(math.sqrt(max(0.0, float(np.sum(weights * (err_px * err_px))) / max(sw, 1e-12))))
    if rmse > max_grad_rmse:
        return False

    if is_core is not None and int(np.sum(is_core)) >= 20:
        p98 = float(np.percentile(err_px[is_core], 98.0))
    else:
        p98 = float(np.percentile(err_px, 98.0))
    if p98 > max(18.0, 3.20 * max_grad_rmse):
        return False

    # Per-subregion residual guard: protect any distinct sub-region whose own error is far above threshold
    u_sub, inv_sub, cnt_sub = np.unique(sub_rids, return_inverse=True, return_counts=True)
    if len(u_sub) > 1:
        sub_err_sum = np.bincount(inv_sub, weights=err_px * weights, minlength=len(u_sub))
        sub_w_sum = np.bincount(inv_sub, weights=weights, minlength=len(u_sub))
        sub_mean = sub_err_sum / np.maximum(sub_w_sum, 1e-9)
        sub_cap = max(12.0, 2.00 * max_grad_rmse)
        if bool(np.any((cnt_sub >= 6) & (sub_mean > sub_cap))):
            return False
    return True


def _failing_subregions(
    rgb: np.ndarray,
    pred: np.ndarray,
    weights: np.ndarray,
    sub_rids: np.ndarray,
    max_grad_rmse: float,
) -> set[int]:
    """Return subset of `sub_rids` whose per-subregion residual exceeds the crisp-detail protection cap."""
    err_px = np.sqrt(np.mean((rgb - pred) ** 2, axis=1))
    u_sub, inv_sub, cnt_sub = np.unique(sub_rids, return_inverse=True, return_counts=True)
    if len(u_sub) <= 1:
        return set()
    sub_err_sum = np.bincount(inv_sub, weights=err_px * weights, minlength=len(u_sub))
    sub_w_sum = np.bincount(inv_sub, weights=weights, minlength=len(u_sub))
    sub_mean = sub_err_sum / np.maximum(sub_w_sum, 1e-9)
    sub_cap = max(12.0, 2.00 * max_grad_rmse)
    return {int(u_sub[i]) for i in range(len(u_sub)) if cnt_sub[i] >= 6 and sub_mean[i] > sub_cap}


def _identify_stroke_locked_rids(
    reg_2x: np.ndarray,
    skel_2x: np.ndarray | None,
    n_reg: int,
) -> set[int]:
    """Identify thin verified V5 stroke/linework regions that must stay crisp solid fills."""
    if skel_2x is None or n_reg <= 0:
        return set()
    sk = skel_2x.astype(bool)
    if not bool(np.any(sk)):
        return set()
    areas = np.bincount(reg_2x.ravel(), minlength=n_reg)
    sk_hits = np.bincount(reg_2x[sk].ravel(), minlength=n_reg)
    # A region where >= 18% of pixels lie on 1px V5 skeleton ridge is a narrow line/outline stroke
    # (for a 4px-wide line on 2x grid, 1px centerline is ~25% of area; wide fills have < 2%).
    locked: set[int] = set()
    for r in range(n_reg):
        if areas[r] > 0 and sk_hits[r] >= 8 and (sk_hits[r] / float(areas[r])) >= 0.22:
            locked.add(r)
    return locked


def _sample_region_points(
    reg_2x: np.ndarray,
    sr_smooth_2x: np.ndarray,
    interior_m: np.ndarray,
    jxx: np.ndarray,
    jyy: np.ndarray,
    jxy: np.ndarray,
    target_rids: set[int],
    n_reg: int,
    max_pts_per_rid: int = 1200,
) -> tuple[dict[int, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]], dict[int, tuple[float, float, float]]]:
    """Pre-sample area-proportional core-weighted 1x coordinates, RGB, weights, `is_core`, and structure tensor."""
    in_c = np.zeros(n_reg, dtype=bool)
    for r in target_rids:
        if 0 <= r < n_reg:
            in_c[r] = True
    ys, xs = np.nonzero(in_c[reg_2x])
    if len(ys) == 0:
        return {}, {}
    r_all = reg_2x[ys, xs]
    ord_r = np.argsort(r_all, kind="mergesort")
    ys_s, xs_s, r_s = ys[ord_r], xs[ord_r], r_all[ord_r]
    u_r, starts, counts = np.unique(r_s, return_index=True, return_counts=True)

    pts_map: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
    st_map: dict[int, tuple[float, float, float]] = {}
    for rid, s0, cnt in zip(u_r.tolist(), starts.tolist(), counts.tolist()):
        step = max(1, cnt // max_pts_per_rid)
        yi = ys_s[s0 : s0 + cnt : step]
        xi = xs_s[s0 : s0 + cnt : step]
        intr = interior_m[yi, xi]
        area_scale = float(cnt) / max(float(len(xi)), 1.0)
        w_i = np.where(intr, 1.0, 0.05).astype(np.float64) * area_scale
        pts_map[rid] = (
            (xi.astype(np.float64) + 0.5) * 0.5,
            (yi.astype(np.float64) + 0.5) * 0.5,
            sr_smooth_2x[yi, xi].astype(np.float64),
            w_i,
            intr.astype(bool),
        )
        st_map[rid] = (
            float(np.sum(jxx[yi, xi])) * area_scale,
            float(np.sum(jyy[yi, xi])) * area_scale,
            float(np.sum(jxy[yi, xi])) * area_scale,
        )
    return pts_map, st_map


def merge_gradient_regions_2x(
    reg_2x: np.ndarray,
    reg_pal: np.ndarray,
    pal_plabs: np.ndarray,
    sr_smooth_2x: np.ndarray,
    bnd_2x: np.ndarray,
    *,
    max_grad_rmse: float = 6.2,
    max_seam_bnd: float = 0.25,
    locked_rids: set[int] | None = None,
    skel_2x: np.ndarray | None = None,
    lc_2x: np.ndarray | None = None,
    max_stops: int = 8,
) -> tuple[np.ndarray, np.ndarray, set[int]]:
    """Four-phase V5-boundary-blocked gradient region merger for True SVG Gradient mode:
      - Phase 0 (Kruskal Hard-Wall-Respecting Whole-Compartment Fit): Groups V5-soft & low-contrast painterly
        seams (`lc < 0.20`, `de < 0.17`, `sb < 0.72`) in increasing edge-strength order while strictly NEVER
        collapsing crisp V5 outlines or cast-shadow walls (`hard_walls`); approves either clean single-primitive
        gradients (0A) or seamless multi-lobe feathered-overlay compartments (0B).
      - Phase 1 (Dome-First): Grows concentric highlight/blush cores outward inside complex compartments.
      - Phase 2: Fast O(1) 2D linear-field RAG merge on remaining soft seams.
      - Phase 3: Final multi-stop linear + focal/elliptical radial + pairwise feathered-lobe cleanup.
    Strictly preserves 100% of `locked_rids` (transparent exterior/holes & colored outer borders) and
    verified V5 crisp strokes untouched!
    """
    n_reg = int(reg_2x.max()) + 1
    if n_reg < 2:
        return reg_2x, reg_pal, set()

    ea0, eb0, ew0, sb0, _ = _extract_rag_with_bnd(reg_2x, bnd_2x, n_reg)
    if len(ea0) == 0:
        return reg_2x, reg_pal, set()
    if lc_2x is not None and lc_2x.shape == reg_2x.shape:
        _, _, _, lc0, _ = _extract_rag_with_bnd(reg_2x, lc_2x, n_reg)
    else:
        lc0 = np.zeros(len(ea0), dtype=np.float32)

    imm_locked = set(locked_rids or ())
    stroke_locked = _identify_stroke_locked_rids(reg_2x, skel_2x, n_reg)
    all_locked0 = imm_locked | stroke_locked

    areas0 = np.bincount(reg_2x.ravel(), minlength=n_reg).astype(np.int64)
    la0 = pal_plabs[reg_pal[ea0]]
    lb0 = pal_plabs[reg_pal[eb0]]
    de0 = np.sqrt((la0[:, 0] - lb0[:, 0]) ** 2 + 4.0 * ((la0[:, 1] - lb0[:, 1]) ** 2 + (la0[:, 2] - lb0[:, 2]) ** 2))

    # Unified soft/hard seam classification combining V5 boundary (`s_ab`), V5 drawn-line center (`lc_ab`),
    # perceptual color jump (`d_ab`), and region scale:
    # - True drawn lines (`lc >= 0.16 & sb >= 0.25`), crisp silhouettes (`sb >= 0.62`), small distinct facial/detail
    #   features (`min_area < 600` at `sb >= max_seam_bnd`, e.g. eyebrows/highlights/rims), and crisp color edges
    #   (`sb >= max_seam_bnd & de >= 0.14`, or `sb >= 0.08 & de >= 0.30`) are strictly HARD.
    # - Smooth airbrush transitions (`sb < max_seam_bnd`) AND broad low-contrast painterly brushwork / subtle armor
    #   shading steps (`max_seam_bnd <= sb < 0.62`, `lc < 0.16`, `de < 0.14`, `min_area >= 600`) are SOFT.
    def _is_hard(a: int, b: int, s_ab: float, lc_ab: float, d_ab: float) -> bool:
        if a in all_locked0 or b in all_locked0:
            return True
        if s_ab >= 0.62:
            return True
        if s_ab >= max_seam_bnd:
            # Broad line-free 3D specular highlight / shading dome (e.g. bright bust/thigh highlight
            # with zero drawn ink `lc < 0.04`, `sb < 0.38`, `de < 0.22`, `min_area >= 2400`) is SOFT,
            # while crisp cast/window-blind shadows (`sb >= 0.55`), tattoos/cleavage (`lc >= 0.16`),
            # and small crisp details remain strictly HARD.
            if lc_ab < 0.04 and s_ab < 0.38 and d_ab < 0.22 and min(int(areas0[a]), int(areas0[b])) >= 2400:
                return False
            if lc_ab >= 0.16 or d_ab >= 0.14:
                return True
            if min(int(areas0[a]), int(areas0[b])) < 600:
                return True
        if s_ab >= 0.08 and d_ab >= 0.30:
            return True
        return False

    interior_m0 = _interior_mask_2x(reg_2x, bnd_2x)
    jxx0, jyy0, jxy0 = _compute_interior_structure_tensor_2x(sr_smooth_2x, interior_m0)

    # --- Phase 0: Kruskal-Ordered Hard-Wall-Respecting Whole-Compartment Merge ---
    # Softest seams union FIRST (`sb=0.003` before `sb=0.20` before painterly `sb=0.50`), strictly forbidding any
    # transitive union that would collapse a strong crisp wall (`w >= 32` & `(sb >= 0.45 or lc >= 0.25)`) such as
    # crisp window-blind shadows across stockings or drawn cleavage/armor panel lines!
    par_cc = list(range(n_reg))

    def _fcc(x: int) -> int:
        while par_cc[x] != x:
            par_cc[x] = par_cc[par_cc[x]]
            x = par_cc[x]
        return x

    hard_walls0: dict[int, set[int]] = {}
    soft_edge_list0: list[tuple[float, float, int, int]] = []
    for a, b, w_ab, s_ab, lc_ab, d_ab in zip(
        ea0.tolist(), eb0.tolist(), ew0.tolist(), sb0.tolist(), lc0.tolist(), de0.tolist(),
    ):
        if _is_hard(a, b, s_ab, lc_ab, d_ab):
            if w_ab >= 32 and (s_ab >= 0.45 or lc_ab >= 0.25):
                hard_walls0.setdefault(a, set()).add(b)
                hard_walls0.setdefault(b, set()).add(a)
        else:
            soft_edge_list0.append((s_ab, d_ab, a, b))

    soft_edge_list0.sort(key=lambda z: (z[0], z[1]))
    soft_nodes0: set[int] = set()
    soft_adj0: dict[int, list[int]] = {}
    soft_edge_meta0: dict[tuple[int, int], tuple[float, float]] = {}
    for a, b, _, s_ab, lc_ab, d_ab in zip(
        ea0.tolist(), eb0.tolist(), ew0.tolist(), sb0.tolist(), lc0.tolist(), de0.tolist(),
    ):
        if not _is_hard(a, b, s_ab, lc_ab, d_ab):
            soft_edge_meta0[(min(a, b), max(a, b))] = (s_ab, lc_ab)
    for s_ab, d_ab, a, b in soft_edge_list0:
        ra, rb = _fcc(a), _fcc(b)
        if ra == rb:
            soft_adj0.setdefault(a, []).append(b)
            soft_adj0.setdefault(b, []).append(a)
            continue
        wa_set = hard_walls0.get(ra)
        if wa_set is not None and rb in wa_set:
            continue
        # Union smaller hard-wall set into larger
        if len(hard_walls0.get(ra, ())) < len(hard_walls0.get(rb, ())):
            ra, rb = rb, ra
        par_cc[rb] = ra
        wb_set = hard_walls0.pop(rb, None)
        if wb_set:
            ra_set = hard_walls0.setdefault(ra, set())
            for nb_h in wb_set:
                r_nb = _fcc(nb_h)
                if r_nb != ra:
                    ra_set.add(r_nb)
                    nb_s = hard_walls0.get(r_nb)
                    if nb_s is not None:
                        nb_s.discard(rb)
                        nb_s.add(ra)
        soft_nodes0.add(a)
        soft_nodes0.add(b)
        soft_adj0.setdefault(a, []).append(b)
        soft_adj0.setdefault(b, []).append(a)

    comps: dict[int, list[int]] = {}
    for r in soft_nodes0:
        comps.setdefault(_fcc(r), []).append(r)

    multi_comps = [members for members in comps.values() if len(members) >= 2]
    par0 = list(range(n_reg))
    radial_roots0: set[int] = set()

    def _f0(x: int) -> int:
        while par0[x] != x:
            par0[x] = par0[par0[x]]
            x = par0[x]
        return x

    def _connected_subgroups(sub_members: list[int]) -> list[list[int]]:
        mset = set(sub_members)
        vis: set[int] = set()
        groups: list[list[int]] = []
        for s in sub_members:
            if s in vis:
                continue
            grp: list[int] = []
            stk = [s]
            vis.add(s)
            while stk:
                u = stk.pop()
                grp.append(u)
                for nb in soft_adj0.get(u, ()):
                    if nb in mset and nb not in vis:
                        vis.add(nb)
                        stk.append(nb)
            if len(grp) >= 2:
                groups.append(grp)
        return groups

    if multi_comps:
        cand_p0: set[int] = set()
        for members in multi_comps:
            cand_p0.update(members)
        pts0, st0 = _sample_region_points(reg_2x, sr_smooth_2x, interior_m0, jxx0, jyy0, jxy0, cand_p0, n_reg, max_pts_per_rid=800)
        p0_thr = float(max_grad_rmse)
        p0_ov_thr = float(max_grad_rmse) * 1.28

        for members in multi_comps:
            xs_l, ys_l, cs_l, ws_l, ic_l, rids_l = [], [], [], [], [], []
            txx, tyy, txy = 0.0, 0.0, 0.0
            tot_area_c = 0
            for m in members:
                if m not in pts0:
                    continue
                xm, ym, cm, wm, icm = pts0[m]
                xs_l.append(xm)
                ys_l.append(ym)
                cs_l.append(cm)
                ws_l.append(wm)
                ic_l.append(icm)
                rids_l.append(np.full(len(xm), m, dtype=np.int32))
                sxx, syy, sxy = st0[m]
                txx += sxx
                tyy += syy
                txy += sxy
                tot_area_c += int(areas0[m])
            if len(xs_l) < 2:
                continue
            xs_c = np.concatenate(xs_l)
            ys_c = np.concatenate(ys_l)
            cs_c = np.concatenate(cs_l)
            ws_c = np.concatenate(ws_l)
            ic_c = np.concatenate(ic_l)
            rids_c = np.concatenate(rids_l)
            max_p0_pts = 3200 if tot_area_c >= 40000 else 2000
            if len(xs_c) > max_p0_pts:
                step = max(1, len(xs_c) // max_p0_pts)
                ws_s0 = ws_c[::step]
                ws_e = ws_s0 * (float(np.sum(ws_c)) / max(float(np.sum(ws_s0)), 1e-12))
                xs_e, ys_e, cs_e, ic_e, rids_e = (
                    xs_c[::step], ys_c[::step], cs_c[::step], ic_c[::step], rids_c[::step],
                )
            else:
                xs_e, ys_e, cs_e, ws_e, ic_e, rids_e = xs_c, ys_c, cs_c, ws_c, ic_c, rids_c

            st_ang = 0.5 * math.atan2(2.0 * txy, txx - tyy) if (txx + tyy) > 1e-4 else None
            rmse_l, _, _, pred_l = _fit_linear_from_samples(
                xs_e, ys_e, cs_e, weights=ws_e, st_angle=st_ang, max_stops=max_stops, refine=True,
            )
            ok_l = rmse_l <= p0_thr and _check_compartment_fit_guard(cs_e, pred_l, ws_e, rids_e, p0_thr, is_core=ic_e)

            # Only run heavy radial refinement if linear didn't already achieve ultra-tight fit (< 2.0 RGB)
            need_rad_ref = (not ok_l) or rmse_l > 2.2
            rmse_r, _, _, _, pred_r = _fit_radial_ellip_from_samples(
                xs_e, ys_e, cs_e, weights=ws_e, max_stops=max_stops, refine=need_rad_ref,
            )
            ok_r = rmse_r <= p0_thr and _check_compartment_fit_guard(cs_e, pred_r, ws_e, rids_e, p0_thr, is_core=ic_e)

            if ok_l or ok_r:
                # Phase 0A: Single-primitive whole-compartment merge (zero overlays needed!)
                root = max(members, key=lambda r: int(areas0[r]))
                for m in members:
                    if m != root:
                        par0[m] = root
                        areas0[root] += areas0[m]
                if ok_r and ((not ok_l) or rmse_r < 0.96 * rmse_l):
                    radial_roots0.add(root)
                continue

            # Phase 0B: Multi-lobe seamless soft-compartment merge (e.g. dual cheek blushes, dual bust
            # specular highlights, cylindrical stockings sheen, painterly oil coat/hair) verified with feathered overlays!
            if tot_area_c >= 900:
                mset_c = set(members)
                max_c_sb = 0.0
                max_c_lc = 0.0
                for u_c in members:
                    for v_c in soft_adj0.get(u_c, ()):
                        if u_c < v_c and v_c in mset_c:
                            s_m, lc_m = soft_edge_meta0.get((u_c, v_c), (0.0, 0.0))
                            if s_m > max_c_sb:
                                max_c_sb = s_m
                            if lc_m > max_c_lc:
                                max_c_lc = lc_m
                all_linefree_soft = (max_c_lc < 0.05) and (max_c_sb < 0.38)
                p0_ov_thr_c = max(p0_ov_thr, 8.6) if all_linefree_soft else p0_ov_thr
                base_is_rad = rmse_r < 0.96 * rmse_l
                pred_base = pred_r if base_is_rad else pred_l
                k_ov = min(20, max(5, int(round(math.sqrt(tot_area_c / 2200.0))))) if all_linefree_soft else min(16, max(4, int(round(math.sqrt(tot_area_c / 2600.0)))))
                rmse_ov, ov_list, pred_ov = _fit_feathered_overlays_from_samples(
                    xs_e,
                    ys_e,
                    cs_e,
                    ws_e,
                    pred_base,
                    is_core=ic_e,
                    max_overlays=k_ov,
                    target_rmse=max(2.6, p0_thr * 0.56),
                    min_rmse_drop=0.20,
                    refine=True,
                )
                if rmse_ov <= p0_ov_thr_c and _check_compartment_fit_guard(cs_e, pred_ov, ws_e, rids_e, p0_ov_thr_c, is_core=ic_e):
                    root = max(members, key=lambda r: int(areas0[r]))
                    for m in members:
                        if m != root:
                            par0[m] = root
                            areas0[root] += areas0[m]
                    if base_is_rad:
                        radial_roots0.add(root)
                elif rmse_ov <= p0_ov_thr_c * 1.15:
                    # Smart crisp-detail exclusion: if global smooth shading fits cleanly and ONLY 1-2 tiny
                    # crisp subregions (e.g. nose specular dot / catchlight) exceed the per-subregion guard,
                    # preserve those crisp details intact while seamlessly merging the rest of the compartment!
                    bad_subs = _failing_subregions(cs_e, pred_ov, ws_e, rids_e, p0_ov_thr_c)
                    if bad_subs and len(bad_subs) < len(members) - 1:
                        kept = [m for m in members if m not in bad_subs]
                        for grp in _connected_subgroups(kept):
                            m_grp = np.isin(rids_e, np.asarray(grp, dtype=np.int32))
                            if int(np.sum(m_grp)) < 24:
                                continue
                            rm_g = _weighted_rmse(cs_e[m_grp], pred_ov[m_grp], weights=ws_e[m_grp])
                            if rm_g <= p0_ov_thr_c and _check_compartment_fit_guard(
                                cs_e[m_grp], pred_ov[m_grp], ws_e[m_grp], rids_e[m_grp], p0_ov_thr_c, is_core=ic_e[m_grp],
                            ):
                                root = max(grp, key=lambda r: int(areas0[r]))
                                for m in grp:
                                    if m != root:
                                        par0[m] = root
                                        areas0[root] += areas0[m]
                                if base_is_rad:
                                    radial_roots0.add(root)

    lut0 = np.array([_f0(i) for i in range(n_reg)], dtype=np.int32)
    reg_p0 = lut0[reg_2x]
    u_p0, inv_p0 = np.unique(reg_p0, return_inverse=True)
    reg_p0 = inv_p0.reshape(reg_2x.shape).astype(np.int32)
    pal_p0 = reg_pal[u_p0]
    old2p0 = {int(o): i for i, o in enumerate(u_p0.tolist())}
    radial_p0 = {old2p0[_f0(r)] for r in radial_roots0 if _f0(r) in old2p0}
    locked_p0 = {old2p0[_f0(r)] for r in all_locked0 if _f0(r) in old2p0}
    n_p0 = len(u_p0)

    # --- Phase 1: Concentric Dome-First Growth on Remaining Unmerged Soft Seams ---
    ea1, eb1, ew1, sb1, _ = _extract_rag_with_bnd(reg_p0, bnd_2x, n_p0)
    if len(ea1) == 0:
        return reg_p0, pal_p0, radial_p0

    areas1 = np.bincount(reg_p0.ravel(), minlength=n_p0).astype(np.int64)
    la1 = pal_plabs[pal_p0[ea1]]
    lb1 = pal_plabs[pal_p0[eb1]]
    de1 = np.sqrt((la1[:, 0] - lb1[:, 0]) ** 2 + 4.0 * ((la1[:, 1] - lb1[:, 1]) ** 2 + (la1[:, 2] - lb1[:, 2]) ** 2))

    soft_perim1 = np.zeros(n_p0, dtype=np.float64)
    hard1: set[tuple[int, int]] = set()
    soft_edges1: list[tuple[int, int, int, float]] = []
    for a, b, w_ab, s_ab, d_ab in zip(ea1.tolist(), eb1.tolist(), ew1.tolist(), sb1.tolist(), de1.tolist()):
        if a in locked_p0 or b in locked_p0 or s_ab >= max_seam_bnd or (s_ab >= 0.08 and d_ab >= 0.30):
            hard1.add((min(a, b), max(a, b)))
        else:
            soft_perim1[a] += w_ab
            soft_perim1[b] += w_ab
            soft_edges1.append((a, b, w_ab, s_ab))

    dome_edges: list[tuple[float, int, int, int]] = []
    for a, b, w_ab, _ in soft_edges1:
        inn, out = (a, b) if areas1[a] <= areas1[b] else (b, a)
        frac = w_ab / max(soft_perim1[inn], 1.0)
        if frac >= 0.52 and areas1[inn] >= 40:
            dome_edges.append((-frac, int(areas1[inn]), inn, out))

    par1 = list(range(n_p0))

    def _f1(x: int) -> int:
        while par1[x] != x:
            par1[x] = par1[par1[x]]
            x = par1[x]
        return x

    if dome_edges:
        dome_edges.sort()
        cand1: set[int] = set()
        for _, _, inn, out in dome_edges:
            cand1.add(inn)
            cand1.add(out)
        intr1 = _interior_mask_2x(reg_p0, bnd_2x)
        jxx1, jyy1, jxy1 = _compute_interior_structure_tensor_2x(sr_smooth_2x, intr1)
        pts1, _ = _sample_region_points(reg_p0, sr_smooth_2x, intr1, jxx1, jyy1, jxy1, cand1, n_p0, max_pts_per_rid=1000)
        dome_thr = min(float(max_grad_rmse), 6.0)
        for _pass in range(2):
            changed1 = False
            for _, _, inn, out in dome_edges:
                ri, ro = _f1(inn), _f1(out)
                if ri == ro or (min(ri, ro), max(ri, ro)) in hard1:
                    continue
                if ri not in pts1 or ro not in pts1:
                    continue
                xi, yi, ci, wi, ici = pts1[ri]
                xo, yo, co, wo, ico = pts1[ro]
                xs_c = np.concatenate([xi, xo])
                ys_c = np.concatenate([yi, yo])
                cs_c = np.concatenate([ci, co])
                ws_c = np.concatenate([wi, wo])
                ic_c = np.concatenate([ici, ico])
                rids_c = np.concatenate([np.zeros(len(xi), dtype=np.int32), np.ones(len(xo), dtype=np.int32)])
                st = max(1, len(xs_c) // 1400)
                rmse_r, _, _, _, pred_r = _fit_radial_ellip_from_samples(
                    xs_c[::st], ys_c[::st], cs_c[::st], weights=ws_c[::st], max_stops=max_stops, refine=True,
                )
                if rmse_r <= dome_thr and _check_compartment_fit_guard(cs_c[::st], pred_r, ws_c[::st], rids_c[::st], dome_thr, is_core=ic_c[::st]):
                    if areas1[ro] < areas1[ri]:
                        ri, ro = ro, ri
                    par1[ri] = ro
                    areas1[ro] += areas1[ri]
                    w_sub1 = ws_c[::st]
                    w_sub1 = w_sub1 * (float(np.sum(ws_c)) / max(float(np.sum(w_sub1)), 1e-12))
                    pts1[ro] = (xs_c[::st], ys_c[::st], cs_c[::st], w_sub1, ic_c[::st])
                    radial_p0.add(ro)
                    for ha, hb in list(hard1):
                        if ha == ri or hb == ri:
                            oth = _f1(hb if ha == ri else ha)
                            if oth != ro:
                                hard1.add((min(ro, oth), max(ro, oth)))
                    changed1 = True
            if not changed1:
                break

    lut1 = np.array([_f1(i) for i in range(n_p0)], dtype=np.int32)
    reg_p1 = lut1[reg_p0]
    u_p1, inv_p1 = np.unique(reg_p1, return_inverse=True)
    reg_p1 = inv_p1.reshape(reg_2x.shape).astype(np.int32)
    pal_p1 = pal_p0[u_p1]
    old2p1 = {int(o): i for i, o in enumerate(u_p1.tolist())}
    radial_p1 = {old2p1[_f1(r)] for r in radial_p0 if _f1(r) in old2p1}
    locked_p1 = {old2p1[_f1(r)] for r in locked_p0 if _f1(r) in old2p1}
    n_p1 = len(u_p1)

    # --- Phase 2: Fast O(1) 2D Linear-Field RAG Merge on remaining soft seams ---
    ea, eb, ew, seam_b, _ = _extract_rag_with_bnd(reg_p1, bnd_2x, n_p1)
    if len(ea) == 0:
        return reg_p1, pal_p1, radial_p1

    stats = _compute_linear_stats(reg_p1, sr_smooth_2x, n_p1)
    hard_pairs: set[tuple[int, int]] = set()
    soft_adj: list[dict[int, list[float]]] = [{} for _ in range(n_p1)]

    la = pal_plabs[pal_p1[ea]]
    lb = pal_plabs[pal_p1[eb]]
    de = np.sqrt((la[:, 0] - lb[:, 0]) ** 2 + 4.0 * ((la[:, 1] - lb[:, 1]) ** 2 + (la[:, 2] - lb[:, 2]) ** 2))

    for a, b, w_ab, sb_ab, de_ab in zip(ea.tolist(), eb.tolist(), ew.tolist(), seam_b.tolist(), de.tolist()):
        if a in locked_p1 or b in locked_p1 or sb_ab >= max_seam_bnd or (sb_ab >= 0.08 and de_ab >= 0.30):
            hard_pairs.add((min(a, b), max(a, b)))
        else:
            soft_adj[a][b] = [float(w_ab), float(sb_ab * w_ab)]
            soft_adj[b][a] = [float(w_ab), float(sb_ab * w_ab)]

    parent = list(range(n_p1))

    def _find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    lin_thr = float(max_grad_rmse)
    heap: list[tuple[float, int, int]] = []
    for a in range(n_p1):
        for b in soft_adj[a]:
            if a < b:
                if (a in radial_p1 or b in radial_p1) and min(stats[a, 0], stats[b, 0]) > 2000:
                    continue
                comb = stats[a] + stats[b]
                _, rmse_l = _eval_linear_stats(comb)
                if rmse_l <= lin_thr:
                    heapq.heappush(heap, (rmse_l, a, b))

    while heap:
        _, a0, b0 = heapq.heappop(heap)
        ra, rb = _find(a0), _find(b0)
        if ra == rb or (min(ra, rb), max(ra, rb)) in hard_pairs:
            continue
        edge_info = soft_adj[ra].get(rb)
        if edge_info is None or (edge_info[1] / max(edge_info[0], 1.0)) >= max_seam_bnd:
            continue
        comb = stats[ra] + stats[rb]
        _, rmse_l = _eval_linear_stats(comb)
        if rmse_l > lin_thr:
            continue

        if stats[ra, 0] < stats[rb, 0]:
            ra, rb = rb, ra
        parent[rb] = ra
        stats[ra] = comb
        if rb in radial_p1:
            radial_p1.add(ra)

        soft_adj[ra].pop(rb, None)
        for nb, info_b in soft_adj[rb].items():
            r_nb = _find(nb)
            if r_nb == ra:
                continue
            soft_adj[r_nb].pop(rb, None)
            if (min(ra, r_nb), max(ra, r_nb)) in hard_pairs:
                soft_adj[ra].pop(r_nb, None)
                soft_adj[r_nb].pop(ra, None)
                continue
            if r_nb in soft_adj[ra]:
                soft_adj[ra][r_nb][0] += info_b[0]
                soft_adj[ra][r_nb][1] += info_b[1]
            else:
                soft_adj[ra][r_nb] = [info_b[0], info_b[1]]
            soft_adj[r_nb][ra] = soft_adj[ra][r_nb]
            c_try = stats[ra] + stats[r_nb]
            _, rl_try = _eval_linear_stats(c_try)
            if rl_try <= lin_thr:
                heapq.heappush(heap, (rl_try, min(ra, r_nb), max(ra, r_nb)))
        soft_adj[rb].clear()

    lut = np.array([_find(i) for i in range(n_p1)], dtype=np.int32)
    reg_mid = lut[reg_p1]
    uniq_r, inv_r = np.unique(reg_mid, return_inverse=True)
    reg_mid = inv_r.reshape(reg_2x.shape).astype(np.int32)
    mid_pal = pal_p1[uniq_r]
    p1_to_mid = {int(o): i for i, o in enumerate(uniq_r.tolist())}
    radial_hints: set[int] = {p1_to_mid[_find(r)] for r in radial_p1 if _find(r) in p1_to_mid}
    locked_mid: set[int] = {p1_to_mid[_find(r)] for r in locked_p1 if _find(r) in p1_to_mid}
    n_mid = len(uniq_r)

    # --- Phase 3: Final Multi-Stop Linear + Focal/Elliptical Radial + Pairwise Feathered-Lobe Merge ---
    ea2, eb2, ew2, sb2, _ = _extract_rag_with_bnd(reg_mid, bnd_2x, n_mid)
    areas2 = np.bincount(reg_mid.ravel(), minlength=n_mid)
    if len(ea2) == 0:
        return reg_mid, mid_pal, radial_hints
    if lc_2x is not None and lc_2x.shape == reg_mid.shape:
        _, _, _, lc2, _ = _extract_rag_with_bnd(reg_mid, lc_2x, n_mid)
    else:
        lc2 = np.zeros(len(ea2), dtype=np.float32)

    soft_perim2 = np.zeros(n_mid, dtype=np.float64)
    # Track exact accumulated seam stats `(tot_w, bnd_w, lc_w)` per region pair so merging a concentric
    # specular core (`w=78, sb=0.87, lc=0`) with its outer soft ring (`w=504, sb=0.07, lc=0`) computes
    # the true combined seam (`w=582, sb=0.18, lc=0`) instead of falsely banning a 6x longer soft airbrush seam!
    pair_stats2: dict[tuple[int, int], list[float]] = {}
    hard_locked2: set[tuple[int, int]] = set()
    soft_edges2: list[tuple[int, int, int, float]] = []
    for a, b, w_ab, s_ab, lc_ab in zip(ea2.tolist(), eb2.tolist(), ew2.tolist(), sb2.tolist(), lc2.tolist()):
        k_ab = (a, b) if a < b else (b, a)
        pair_stats2[k_ab] = [float(w_ab), float(s_ab) * float(w_ab), float(lc_ab) * float(w_ab)]
        la2 = pal_plabs[mid_pal[a]]
        lb2 = pal_plabs[mid_pal[b]]
        de2 = math.sqrt(float((la2[0] - lb2[0]) ** 2 + 4.0 * ((la2[1] - lb2[1]) ** 2 + (la2[2] - lb2[2]) ** 2)))
        is_spec_soft = (
            a not in locked_mid
            and b not in locked_mid
            and lc_ab < 0.04
            and s_ab < 0.38
            and de2 < 0.22
            and min(int(areas2[a]), int(areas2[b])) >= 2400
        )
        if a in locked_mid or b in locked_mid:
            hard_locked2.add(k_ab)
        elif (not is_spec_soft) and (s_ab >= max_seam_bnd or (s_ab >= 0.08 and de2 >= 0.30)):
            if w_ab >= 32 and (s_ab >= 0.45 or lc_ab >= 0.25):
                pass  # tracked dynamically in pair_stats2
        else:
            soft_perim2[a] += w_ab
            soft_perim2[b] += w_ab
            soft_edges2.append((a, b, w_ab, s_ab))

    def _pair_is_hard2(ra: int, rb: int) -> bool:
        k = (ra, rb) if ra < rb else (rb, ra)
        if k in hard_locked2 or ra in locked_mid or rb in locked_mid:
            return True
        st_k = pair_stats2.get(k)
        if st_k is None or st_k[0] <= 0.0:
            return False
        w_t, bw_t, lcw_t = st_k
        sb_t = bw_t / w_t
        lc_t = lcw_t / w_t
        # Genuine crisp cast shadow / outline wall (`sb >= 0.45` or drawn line `lc >= 0.25` over `w >= 32`),
        # or strong drawn ink line (`lcw >= 14.0` even along part of a merged seam)!
        if lcw_t >= 14.0 and lc_t >= 0.12:
            return True
        if w_t >= 32.0 and (sb_t >= 0.45 or lc_t >= 0.25):
            return True
        return False

    def _merge_pair_stats2(ra: int, rb: int) -> None:
        # Transfer all incident seam stats from `rb` into `ra` (exact weighted sum!)
        for k_old in list(pair_stats2.keys()):
            if k_old[0] != rb and k_old[1] != rb:
                continue
            vals = pair_stats2.pop(k_old)
            oth = k_old[1] if k_old[0] == rb else k_old[0]
            ro = _f2(oth)
            if ro == ra:
                continue
            k_new = (ra, ro) if ra < ro else (ro, ra)
            if k_new in pair_stats2:
                pair_stats2[k_new][0] += vals[0]
                pair_stats2[k_new][1] += vals[1]
                pair_stats2[k_new][2] += vals[2]
            else:
                pair_stats2[k_new] = vals
        for k_l in list(hard_locked2):
            if k_l[0] == rb or k_l[1] == rb:
                oth = k_l[1] if k_l[0] == rb else k_l[0]
                ro = _f2(oth)
                if ro != ra:
                    hard_locked2.add((ra, ro) if ra < ro else (ro, ra))

    if not soft_edges2:
        return reg_mid, mid_pal, radial_hints

    cand_nodes: set[int] = set()
    for a, b, _, _ in soft_edges2:
        cand_nodes.add(a)
        cand_nodes.add(b)

    intr2 = _interior_mask_2x(reg_mid, bnd_2x)
    jxx2, jyy2, jxy2 = _compute_interior_structure_tensor_2x(sr_smooth_2x, intr2)
    node_pts, node_st = _sample_region_points(reg_mid, sr_smooth_2x, intr2, jxx2, jyy2, jxy2, cand_nodes, n_mid, max_pts_per_rid=1600)

    par2 = list(range(n_mid))

    def _f2(x: int) -> int:
        while par2[x] != x:
            par2[x] = par2[par2[x]]
            x = par2[x]
        return x

    def _edge_prio(item: tuple[int, int, int, float]) -> tuple[float, int]:
        a, b, w_ab, _ = item
        sm = a if areas2[a] <= areas2[b] else b
        frac = w_ab / max(soft_perim2[sm], 1.0)
        return (-frac, int(areas2[sm]))

    soft_edges2.sort(key=_edge_prio)
    rad_thr = float(max_grad_rmse) + 0.5

    for _pass in range(2):
        merged_any = False
        for a, b, _, _ in soft_edges2:
            ra, rb = _f2(a), _f2(b)
            if ra == rb or _pair_is_hard2(ra, rb):
                continue
            if ra not in node_pts or rb not in node_pts:
                continue
            xa, ya, ca, wa, ica = node_pts[ra]
            xb, yb, cb, wb, icb = node_pts[rb]
            xs_c = np.concatenate([xa, xb])
            ys_c = np.concatenate([ya, yb])
            cs_c = np.concatenate([ca, cb])
            ws_c = np.concatenate([wa, wb])
            ic_c = np.concatenate([ica, icb])
            rids_c = np.concatenate([np.zeros(len(xa), dtype=np.int32), np.ones(len(xb), dtype=np.int32)])
            if len(xs_c) > 900:
                st = max(1, len(xs_c) // 900)
                xs_e, ys_e, cs_e, ws_e, ic_e, rids_e = (
                    xs_c[::st], ys_c[::st], cs_c[::st], ws_c[::st], ic_c[::st], rids_c[::st],
                )
            else:
                xs_e, ys_e, cs_e, ws_e, ic_e, rids_e = xs_c, ys_c, cs_c, ws_c, ic_c, rids_c

            sxx = node_st[ra][0] + node_st[rb][0]
            syy = node_st[ra][1] + node_st[rb][1]
            sxy = node_st[ra][2] + node_st[rb][2]
            st_ang = 0.5 * math.atan2(2.0 * sxy, sxx - syy) if (sxx + syy) > 1e-4 else None
            do_ref = (areas2[ra] + areas2[rb]) >= 1200

            rmse_l, _, _, pred_l = _fit_linear_from_samples(
                xs_e, ys_e, cs_e, weights=ws_e, st_angle=st_ang, max_stops=max_stops, refine=do_ref,
            )
            ok_l = rmse_l <= rad_thr and _check_compartment_fit_guard(cs_e, pred_l, ws_e, rids_e, rad_thr, is_core=ic_e)
            rmse_r, _, _, _, pred_r = _fit_radial_ellip_from_samples(
                xs_e, ys_e, cs_e, weights=ws_e, max_stops=max_stops, refine=do_ref and ((not ok_l) or rmse_l > 2.5),
            )
            ok_r = rmse_r <= rad_thr and _check_compartment_fit_guard(cs_e, pred_r, ws_e, rids_e, rad_thr, is_core=ic_e)

            if ok_l or ok_r:
                if areas2[ra] < areas2[rb]:
                    ra, rb = rb, ra
                par2[rb] = ra
                areas2[ra] += areas2[rb]
                st_k = max(1, len(xs_c) // 2400)
                w_sub2 = ws_c[::st_k]
                w_sub2 = w_sub2 * (float(np.sum(ws_c)) / max(float(np.sum(w_sub2)), 1e-12))
                node_pts[ra] = (xs_c[::st_k], ys_c[::st_k], cs_c[::st_k], w_sub2, ic_c[::st_k])
                node_st[ra] = (sxx, syy, sxy)
                if ok_r and ((not ok_l) or rmse_r < 0.96 * rmse_l):
                    radial_hints.add(ra)
                _merge_pair_stats2(ra, rb)
                merged_any = True
        if not merged_any:
            break

    # --- Phase 3B: Pairwise Multi-Lobe Feathered-Overlay Merge on Remaining Line-Free Soft Seams ---
    # Catches large smooth airbrush / specular domes (e.g. dual bust highlights, torso/thigh falloffs)
    # whose global compartment missed Phase 0B by a narrow margin and cannot be explained by 1 primitive alone!
    ov_thr_3b = max(float(max_grad_rmse) * 1.48, 8.8)
    soft_edges3b = sorted(soft_edges2, key=lambda item: (item[3], -item[2]))
    for _pass3b in range(3):
        merged_3b = False
        for a, b, _, s_ab in soft_edges3b:
            ra, rb = _f2(a), _f2(b)
            if ra == rb or _pair_is_hard2(ra, rb):
                continue
            if ra not in node_pts or rb not in node_pts:
                continue
            tot_ab = int(areas2[ra]) + int(areas2[rb])
            if tot_ab < 2400:
                continue
            xa, ya, ca, wa, ica = node_pts[ra]
            xb, yb, cb, wb, icb = node_pts[rb]
            xs_c = np.concatenate([xa, xb])
            ys_c = np.concatenate([ya, yb])
            cs_c = np.concatenate([ca, cb])
            ws_c = np.concatenate([wa, wb])
            ic_c = np.concatenate([ica, icb])
            rids_c = np.concatenate([np.zeros(len(xa), dtype=np.int32), np.ones(len(xb), dtype=np.int32)])
            max_pts_3b = 2800 if tot_ab >= 40000 else 1600
            if len(xs_c) > max_pts_3b:
                st = max(1, len(xs_c) // max_pts_3b)
                ws_s3 = ws_c[::st]
                ws_e = ws_s3 * (float(np.sum(ws_c)) / max(float(np.sum(ws_s3)), 1e-12))
                xs_e, ys_e, cs_e, ic_e, rids_e = (
                    xs_c[::st], ys_c[::st], cs_c[::st], ic_c[::st], rids_c[::st],
                )
            else:
                xs_e, ys_e, cs_e, ws_e, ic_e, rids_e = xs_c, ys_c, cs_c, ws_c, ic_c, rids_c

            sw_e = float(np.sum(ws_e))
            mean_e = np.sum(cs_e * ws_e[:, None], axis=0) / max(sw_e, 1e-12)
            rmse_const = _weighted_rmse(cs_e, np.broadcast_to(mean_e, cs_e.shape), weights=ws_e)

            sxx = node_st[ra][0] + node_st[rb][0]
            syy = node_st[ra][1] + node_st[rb][1]
            sxy = node_st[ra][2] + node_st[rb][2]
            st_ang = 0.5 * math.atan2(2.0 * sxy, sxx - syy) if (sxx + syy) > 1e-4 else None
            rmse_l, _, _, pred_l = _fit_linear_from_samples(
                xs_e, ys_e, cs_e, weights=ws_e, st_angle=st_ang, max_stops=max_stops, refine=True,
            )
            rmse_r, _, _, _, pred_r = _fit_radial_ellip_from_samples(
                xs_e, ys_e, cs_e, weights=ws_e, max_stops=max_stops, refine=(rmse_l > 2.5),
            )
            base_is_rad = rmse_r < 0.96 * rmse_l
            pred_base = pred_r if base_is_rad else pred_l
            k_ov = min(20, max(5, int(round(math.sqrt(tot_ab / 2000.0)))))
            rmse_ov, _, pred_ov = _fit_feathered_overlays_from_samples(
                xs_e,
                ys_e,
                cs_e,
                ws_e,
                pred_base,
                is_core=ic_e,
                max_overlays=k_ov,
                target_rmse=max(2.6, float(max_grad_rmse) * 0.56),
                min_rmse_drop=0.15,
                refine=True,
            )
            if (
                rmse_ov <= ov_thr_3b
                and rmse_ov < 0.85 * max(rmse_const, 1e-6)
                and _check_compartment_fit_guard(cs_e, pred_ov, ws_e, rids_e, ov_thr_3b, is_core=ic_e)
            ):
                if areas2[ra] < areas2[rb]:
                    ra, rb = rb, ra
                par2[rb] = ra
                areas2[ra] += areas2[rb]
                st_k = max(1, len(xs_c) // 2800)
                w_sub3 = ws_c[::st_k]
                w_sub3 = w_sub3 * (float(np.sum(ws_c)) / max(float(np.sum(w_sub3)), 1e-12))
                node_pts[ra] = (xs_c[::st_k], ys_c[::st_k], cs_c[::st_k], w_sub3, ic_c[::st_k])
                node_st[ra] = (sxx, syy, sxy)
                if base_is_rad:
                    radial_hints.add(ra)
                _merge_pair_stats2(ra, rb)
                merged_3b = True
        if not merged_3b:
            break

    lut2 = np.array([_f2(i) for i in range(n_mid)], dtype=np.int32)
    reg_fin = lut2[reg_mid]
    uniq2, inv2 = np.unique(reg_fin, return_inverse=True)
    reg_fin = inv2.reshape(reg_2x.shape).astype(np.int32)
    fin_pal = mid_pal[uniq2]
    old_to_new = {int(o): i for i, o in enumerate(uniq2.tolist())}
    fin_radial = {old_to_new[_f2(r)] for r in radial_hints if _f2(r) in old_to_new}
    return reg_fin, fin_pal, fin_radial


def _stops_color_span(stops: list[tuple[float, str]]) -> float:
    """Return max sRGB channel span across fitted gradient stops (prevents emitting visually flat gradients)."""
    if len(stops) < 2:
        return 0.0
    rgbs = np.array([[int(hx[1:3], 16), int(hx[3:5], 16), int(hx[5:7], 16)] for _, hx in stops], dtype=np.float32)
    return float(np.max(np.ptp(rgbs, axis=0)))


def fit_region_svg_fills(
    reg_2x: np.ndarray,
    reg_pal: np.ndarray,
    pal_hexes: list[str],
    sr_smooth_2x: np.ndarray,
    *,
    bnd_2x: np.ndarray | None = None,
    radial_hints: set[int] | None = None,
    locked_rids: set[int] | None = None,
    exact_solid_rids: set[int] | None = None,
    skel_2x: np.ndarray | None = None,
    min_grad_area_2x: int = 160,
    max_stops: int = 8,
    max_grad_rmse: float = 5.8,
) -> list[SvgFillSpec]:
    """Fit optimal SVG fill (`solid`, `<linearGradient>`, circular/focal/elliptical `<radialGradient>`) per region,
    automatically adding zero-seam feathered `<radialGradient stop-opacity="0">` overlays on multi-lobe smooth regions."""
    n_reg = int(reg_2x.max()) + 1
    areas = np.bincount(reg_2x.ravel(), minlength=n_reg)
    hints = radial_hints or set()
    locked = set(locked_rids or ())
    exact_solid = set(exact_solid_rids or ())
    stroke_locked = _identify_stroke_locked_rids(reg_2x, skel_2x, n_reg)

    specs: list[SvgFillSpec] = [SvgFillSpec(kind="solid", solid_hex=pal_hexes[int(reg_pal[r])]) for r in range(n_reg)]
    cand_rids = {
        r
        for r in range(n_reg)
        if areas[r] >= min_grad_area_2x and r not in locked and r not in exact_solid
    }
    if not cand_rids:
        return specs

    intr_m = _interior_mask_2x(reg_2x, bnd_2x)
    jxx, jyy, jxy = _compute_interior_structure_tensor_2x(sr_smooth_2x, intr_m)
    pts_map, st_map = _sample_region_points(
        reg_2x, sr_smooth_2x, intr_m, jxx, jyy, jxy, cand_rids, n_reg, max_pts_per_rid=4000,
    )
    ov_trigger = max(3.6, min(4.8, 0.70 * float(max_grad_rmse)))
    ov_target = max(2.0, min(2.8, 0.40 * float(max_grad_rmse)))

    for rid in sorted(pts_map.keys()):
        x1, y1, rgb, w_i, is_c = pts_map[rid]
        sw = float(np.sum(w_i))
        mean_c = np.sum(rgb * w_i[:, None], axis=0) / max(sw, 1e-12)
        pred_const = np.broadcast_to(mean_c, rgb.shape)
        rmse_const = _weighted_rmse(rgb, pred_const, weights=w_i)
        solid_hx = _rgb_to_hex(*mean_c)

        if rid in stroke_locked or rmse_const < 1.35:
            specs[rid] = SvgFillSpec(kind="solid", solid_hex=solid_hx)
            continue

        txx, tyy, txy = st_map[rid]
        st_ang = 0.5 * math.atan2(2.0 * txy, txx - tyy) if (txx + tyy) > 1e-4 else None
        area_r = int(areas[rid])
        do_refine = area_r >= 700

        rmse_lin, geom_lin, stops_lin, pred_lin = _fit_linear_from_samples(
            x1, y1, rgb, weights=w_i, st_angle=st_ang, max_stops=max_stops, refine=do_refine,
        )
        do_rad_refine = do_refine and (rmse_lin > 2.2 or rid in hints)
        rmse_rad, rad_kind, geom_rad, stops_rad, pred_rad = _fit_radial_ellip_from_samples(
            x1, y1, rgb, weights=w_i, max_stops=max_stops, refine=do_rad_refine,
        )

        span_lin = _stops_color_span(stops_lin)
        span_rad = _stops_color_span(stops_rad)
        rad_bias = 0.99 if rid in hints else 0.94
        rad_valid = (
            len(stops_rad) >= 2
            and (
                (rmse_rad <= 0.82 * rmse_const and span_rad >= 4.5)
                or (rmse_rad <= 0.95 * rmse_const and span_rad >= 8.0 and len(stops_rad) <= 5)
            )
        )
        lin_valid = (
            len(stops_lin) >= 2
            and (
                (rmse_lin <= 0.85 * rmse_const and span_lin >= 4.0)
                or (rmse_lin <= 0.965 * rmse_const and span_lin >= 6.5 and len(stops_lin) <= 5)
            )
        )

        if rad_valid and (not lin_valid or rmse_rad <= rad_bias * rmse_lin):
            sp = SvgFillSpec(kind=rad_kind, solid_hex=solid_hx, geom=geom_rad, stops=stops_rad)
            base_rmse, base_pred = rmse_rad, pred_rad
        elif lin_valid:
            sp = SvgFillSpec(kind="linear", solid_hex=solid_hx, geom=geom_lin, stops=stops_lin)
            base_rmse, base_pred = rmse_lin, pred_lin
        else:
            sp = SvgFillSpec(kind="solid", solid_hex=solid_hx)
            base_rmse, base_pred = rmse_const, pred_const

        # Multi-lobe feathered `<radialGradient stop-opacity="0">` overlays on sizable smooth/painterly regions where
        # a single linear/radial primitive still leaves significant 2D shading (oil painting, stockings, dual cheeks/busts).
        if area_r >= 2400 and base_rmse > ov_trigger:
            k_ov = min(20, max(6, int(round(math.sqrt(area_r / 800.0))))) if area_r >= 40000 else min(16, max(4, int(round(math.sqrt(area_r / 2200.0)))))
            _, ovs, _ = _fit_feathered_overlays_from_samples(
                x1,
                y1,
                rgb,
                w_i,
                base_pred,
                is_core=is_c,
                max_overlays=k_ov,
                target_rmse=ov_target,
                min_rmse_drop=0.12 if area_r >= 40000 else (0.28 if area_r >= 20000 else 0.50),
                refine=True,
            )
            if ovs:
                sp.overlays = ovs

        specs[rid] = sp

    return specs


def build_svg_overlay_defs_and_els(
    rid: int,
    d_str: str,
    overlays: list[SvgOverlaySpec],
    defs_lines: list[str],
) -> list[str]:
    """Emit `<clipPath>` + feathered `<radialGradient stop-opacity="0">` defs and clipped `<rect>` overlay tags."""
    if not overlays:
        return []
    cp_id = f"cp{rid}"
    defs_lines.append(f'    <clipPath id="{cp_id}"><path d="{d_str}" fill-rule="evenodd"/></clipPath>')
    rect_els: list[str] = []
    for j, ov in enumerate(overlays):
        gid = f"ov{rid}_{j}"
        cx, cy, deg, rx, ry = ov.geom
        defs_lines.append(
            f'    <radialGradient id="{gid}" gradientUnits="userSpaceOnUse" cx="0" cy="0" r="1" '
            f'gradientTransform="translate({_fmt(cx)} {_fmt(cy)}) rotate({_fmt(deg)}) scale({_fmt(rx)} {_fmt(ry)})">'
        )
        for off, hx, op in ov.stops:
            op_s = "0" if op <= 0.001 else f"{op:.3f}".rstrip("0").rstrip(".")
            defs_lines.append(f'      <stop offset="{off * 100.0:.1f}%" stop-color="{hx}" stop-opacity="{op_s}"/>')
        defs_lines.append("    </radialGradient>")
        rad = math.radians(deg)
        ca, sa = math.cos(rad), math.sin(rad)
        hx_box = math.hypot(rx * ca, ry * sa) + 1.5
        hy_box = math.hypot(rx * sa, ry * ca) + 1.5
        rect_els.append(
            f'    <rect class="grad-overlay" clip-path="url(#{cp_id})" '
            f'x="{_fmt(cx - hx_box)}" y="{_fmt(cy - hy_box)}" '
            f'width="{_fmt(2.0 * hx_box)}" height="{_fmt(2.0 * hy_box)}" fill="url(#{gid})"/>'
        )
    return rect_els


def build_svg_defs_and_fill_attr(
    rid: int,
    spec: SvgFillSpec,
    defs_lines: list[str],
) -> str:
    """Emit standard SVG 1.1 `<linearGradient>` / `<radialGradient>` into `defs_lines` and return fill attr."""
    if spec.kind == "linear" and spec.stops and len(spec.stops) >= 2:
        gid = f"lg{rid}"
        x1, y1, x2, y2 = spec.geom
        defs_lines.append(
            f'    <linearGradient id="{gid}" gradientUnits="userSpaceOnUse" '
            f'x1="{_fmt(x1)}" y1="{_fmt(y1)}" x2="{_fmt(x2)}" y2="{_fmt(y2)}">'
        )
        for off, hx in spec.stops:
            defs_lines.append(f'      <stop offset="{off * 100.0:.1f}%" stop-color="{hx}"/>')
        defs_lines.append("    </linearGradient>")
        return f"url(#{gid})"
    if spec.kind == "radial" and spec.stops and len(spec.stops) >= 2:
        gid = f"rg{rid}"
        cx, cy, r = spec.geom
        defs_lines.append(
            f'    <radialGradient id="{gid}" gradientUnits="userSpaceOnUse" '
            f'cx="{_fmt(cx)}" cy="{_fmt(cy)}" r="{_fmt(r)}">'
        )
        for off, hx in spec.stops:
            defs_lines.append(f'      <stop offset="{off * 100.0:.1f}%" stop-color="{hx}"/>')
        defs_lines.append("    </radialGradient>")
        return f"url(#{gid})"
    if spec.kind == "radial_focal" and spec.stops and len(spec.stops) >= 2:
        gid = f"fg{rid}"
        cx, cy, r, fx, fy = spec.geom
        defs_lines.append(
            f'    <radialGradient id="{gid}" gradientUnits="userSpaceOnUse" '
            f'cx="{_fmt(cx)}" cy="{_fmt(cy)}" r="{_fmt(r)}" fx="{_fmt(fx)}" fy="{_fmt(fy)}">'
        )
        for off, hx in spec.stops:
            defs_lines.append(f'      <stop offset="{off * 100.0:.1f}%" stop-color="{hx}"/>')
        defs_lines.append("    </radialGradient>")
        return f"url(#{gid})"
    if spec.kind == "radial_ellip" and spec.stops and len(spec.stops) >= 2:
        gid = f"eg{rid}"
        cx, cy, deg, rx, ry = spec.geom
        defs_lines.append(
            f'    <radialGradient id="{gid}" gradientUnits="userSpaceOnUse" cx="0" cy="0" r="1" '
            f'gradientTransform="translate({_fmt(cx)} {_fmt(cy)}) rotate({_fmt(deg)}) scale({_fmt(rx)} {_fmt(ry)})">'
        )
        for off, hx in spec.stops:
            defs_lines.append(f'      <stop offset="{off * 100.0:.1f}%" stop-color="{hx}"/>')
        defs_lines.append("    </radialGradient>")
        return f"url(#{gid})"
    return spec.solid_hex

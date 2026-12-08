"""Stage 1 V4-guided SVG `<linearGradient>` and elliptical `<radialGradient>` merging & fitting.

Strictly merges ONLY across V4-interior soft seams (`seam_bnd < 0.22`) verified by:
  1. O(1) 2D linear-field sufficient statistics (fast planar/cylindrical shading merge),
  2. Multi-stop 1D linear & elliptical `<radialGradient>` RMSE verification on remaining soft seams
     (merges curved oval chest/cheek/bodice/thigh highlights & 3-color sunsets cleanly!),
preserving 100% of Stage 1 V4 hard linework, eyes, tattoos, and crisp color boundaries untouched!
"""
from __future__ import annotations

from dataclasses import dataclass
import heapq
import math
import numpy as np

from .primitive_fit import _fmt


@dataclass
class SvgFillSpec:
    kind: str  # "solid" | "linear" | "radial" | "radial_ellip"
    solid_hex: str
    # "linear": (x1, y1, x2, y2)
    # "radial": (cx, cy, r)
    # "radial_ellip": (cx, cy, deg, rx, ry)
    geom: tuple[float, ...] = ()
    stops: list[tuple[float, str]] | None = None


def _rgb_to_hex(r: float, g: float, b: float) -> str:
    ri = max(0, min(255, int(round(r))))
    gi = max(0, min(255, int(round(g))))
    bi = max(0, min(255, int(round(b))))
    return f"#{ri:02x}{gi:02x}{bi:02x}"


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
    xf = ((xx.ravel().astype(np.float64) + 0.5) / scale)
    yf = ((yy.ravel().astype(np.float64) + 0.5) / scale)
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


def _sample_stops_1d(u: np.ndarray, rgb: np.ndarray, stop_u: np.ndarray) -> np.ndarray:
    """Smooth triangular-kernel weighted RGB sampling at 1D positions `stop_u` in [0..1]."""
    k = len(stop_u)
    step = 1.0 / max(k - 1, 1)
    out = np.zeros((k, 3), dtype=np.float64)
    valid = np.zeros(k, dtype=bool)
    for i, su in enumerate(stop_u):
        w = np.maximum(0.0, 1.0 - np.abs(u - su) / (1.15 * step))
        sw = float(np.sum(w))
        if sw > 1e-6:
            out[i] = np.sum(rgb * w[:, None], axis=0) / sw
            valid[i] = True
    if not np.any(valid):
        out[:] = np.mean(rgb, axis=0)
        return out
    if not np.all(valid):
        vi = np.flatnonzero(valid)
        for c in range(3):
            out[:, c] = np.interp(stop_u, stop_u[vi], out[vi, c])
    return np.clip(out, 0.0, 255.0)


def _eval_stops_1d(u: np.ndarray, stop_u: np.ndarray, stop_rgb: np.ndarray) -> np.ndarray:
    pred = np.empty((len(u), 3), dtype=np.float64)
    for c in range(3):
        pred[:, c] = np.interp(u, stop_u, stop_rgb[:, c])
    return pred


def _prune_stops(stop_u: np.ndarray, stop_rgb: np.ndarray, tol_rgb: float = 1.6) -> list[tuple[float, str]]:
    """Drop redundant interior stops if linearly interpolated within `tol_rgb` of neighbors."""
    keep = [0]
    for i in range(1, len(stop_u) - 1):
        u0 = stop_u[keep[-1]]
        u1 = stop_u[-1]
        t = (stop_u[i] - u0) / max(u1 - u0, 1e-9)
        interp = stop_rgb[keep[-1]] * (1.0 - t) + stop_rgb[-1] * t
        if float(np.max(np.abs(stop_rgb[i] - interp))) > tol_rgb:
            keep.append(i)
    keep.append(len(stop_u) - 1)
    return [(float(stop_u[i]), _rgb_to_hex(*stop_rgb[i])) for i in keep]


def _fit_linear_from_samples(
    xs: np.ndarray,
    ys: np.ndarray,
    rgb: np.ndarray,
    *,
    max_stops: int = 6,
) -> tuple[float, tuple[float, float, float, float], list[tuple[float, str]]]:
    """Fit a multi-stop `<linearGradient>` along the principal 1D RGB gradient axis."""
    n = len(xs)
    if n < 12:
        m = np.mean(rgb, axis=0)
        return 1e9, (0.0, 0.0, 1.0, 0.0), [(0.0, _rgb_to_hex(*m))]

    mx = float(np.mean(xs))
    my = float(np.mean(ys))
    dx = xs - mx
    dy = ys - my
    sx = float(np.dot(dx, dx))
    sy = float(np.dot(dy, dy))
    sxy = float(np.dot(dx, dy))
    det = sx * sy - sxy * sxy
    if det <= 1e-6:
        m = np.mean(rgb, axis=0)
        return 1e9, (mx, my, mx + 1.0, my), [(0.0, _rgb_to_hex(*m))]

    mc = np.mean(rgb, axis=0)
    dc = rgb - mc[None, :]
    rx = dx @ dc
    ry = dy @ dc
    gx = (sy * rx - sxy * ry) / det
    gy = (-sxy * rx + sx * ry) / det

    m11 = float(np.dot(gx, gx))
    m22 = float(np.dot(gy, gy))
    m12 = float(np.dot(gx, gy))
    if (m11 + m22) <= 1e-10:
        m = np.mean(rgb, axis=0)
        return 1e9, (mx, my, mx + 1.0, my), [(0.0, _rgb_to_hex(*m))]
    ang = 0.5 * math.atan2(2.0 * m12, m11 - m22)
    ux = math.cos(ang)
    uy = math.sin(ang)

    t = dx * ux + dy * uy
    t0 = float(np.percentile(t, 1.5))
    t1 = float(np.percentile(t, 98.5))
    span = t1 - t0
    if span < 2.0:
        m = np.mean(rgb, axis=0)
        return 1e9, (mx, my, mx + 1.0, my), [(0.0, _rgb_to_hex(*m))]

    u = np.clip((t - t0) / span, 0.0, 1.0)
    n_st = max(2, min(14, int(max_stops)))
    stop_u = np.linspace(0.0, 1.0, n_st, dtype=np.float64)
    stop_rgb = _sample_stops_1d(u, rgb, stop_u)
    pred = _eval_stops_1d(u, stop_u, stop_rgb)
    rmse = float(np.sqrt(np.mean((rgb - pred) ** 2)))
    tol_prune = 1.0 if n_st >= 9 else (1.6 if n_st >= 6 else 2.6)
    stops = _prune_stops(stop_u, stop_rgb, tol_rgb=tol_prune)

    x1 = mx + t0 * ux
    y1 = my + t0 * uy
    x2 = mx + t1 * ux
    y2 = my + t1 * uy
    return rmse, (x1, y1, x2, y2), stops


def _fit_radial_ellip_from_samples(
    xs: np.ndarray,
    ys: np.ndarray,
    rgb: np.ndarray,
    *,
    max_stops: int = 6,
) -> tuple[float, str, tuple[float, ...], list[tuple[float, str]]]:
    """Fit BOTH circular and PCA-oriented elliptical `<radialGradient>` centered at the intensity/chroma extremum,
    returning the best `(rmse, kind, geom, stops)`."""
    n = len(xs)
    if n < 16:
        m = np.mean(rgb, axis=0)
        return 1e9, "radial", (0.0, 0.0, 1.0), [(0.0, _rgb_to_hex(*m))]

    # Find extremum peak: compare luminance extremum & chroma extremum (handles rosy cheek blush!)
    lum = 0.299 * rgb[:, 0] + 0.587 * rgb[:, 1] + 0.114 * rgb[:, 2]
    med_c = np.median(rgb, axis=0)
    dev_c = np.linalg.norm(rgb - med_c[None, :], axis=1)

    # Always evaluate all 3 extremum peak candidates (bright highlight, dark core, max chroma deviation)
    peak_masks = (
        lum >= np.percentile(lum, 92),
        lum <= np.percentile(lum, 8),
        dev_c >= np.percentile(dev_c, 92),
    )

    n_st = max(2, min(14, int(max_stops)))
    stop_u = np.linspace(0.0, 1.0, n_st, dtype=np.float64)
    tol_prune = 1.0 if n_st >= 9 else (1.6 if n_st >= 6 else 2.6)
    best_rmse = 1e9
    best_kind = "radial"
    best_geom: tuple[float, ...] = (0.0, 0.0, 1.0)
    best_stops: list[tuple[float, str]] = []

    for core in peak_masks:
        if int(np.sum(core)) < 4:
            continue
        cx = float(np.mean(xs[core]))
        cy = float(np.mean(ys[core]))
        dx = xs - cx
        dy = ys - cy

        # 1) Circular radial fit
        dist = np.hypot(dx, dy)
        r_max = float(np.percentile(dist, 98.0))
        if r_max >= 2.5:
            u_c = np.clip(dist / r_max, 0.0, 1.0)
            s_rgb = _sample_stops_1d(u_c, rgb, stop_u)
            pred = _eval_stops_1d(u_c, stop_u, s_rgb)
            rmse_c = float(np.sqrt(np.mean((rgb - pred) ** 2)))
            if rmse_c < best_rmse:
                best_rmse = rmse_c
                best_kind = "radial"
                best_geom = (cx, cy, r_max)
                best_stops = _prune_stops(stop_u, s_rgb, tol_rgb=tol_prune)

        # 2) Elliptical radial fit via weighted PCA of the peak-to-midtone lobe
        # Weight pixels closer to peak more strongly so ellipse matches the actual highlight/blush shape!
        c_peak = np.mean(rgb[core], axis=0)
        cdist = np.linalg.norm(rgb - c_peak[None, :], axis=1)
        c_span = max(float(np.percentile(cdist, 90)), 1.0)
        w_lobe = np.exp(-1.2 * (cdist / c_span) ** 2)
        sw = float(np.sum(w_lobe))
        if sw > 1e-6:
            cxx = float(np.sum(w_lobe * dx * dx)) / sw
            cyy = float(np.sum(w_lobe * dy * dy)) / sw
            cxy = float(np.sum(w_lobe * dx * dy)) / sw
            ang = 0.5 * math.atan2(2.0 * cxy, cxx - cyy)
            ca, sa = math.cos(ang), math.sin(ang)
            lx = dx * ca + dy * sa
            ly = -dx * sa + dy * ca
            rx = float(np.percentile(np.abs(lx), 97.5))
            ry = float(np.percentile(np.abs(ly), 97.5))
            if rx >= 2.5 and ry >= 2.5:
                # Only use elliptical if genuinely anisotropic (ratio > 1.18) and bounded (<= 4.5)
                ratio = max(rx, ry) / min(rx, ry)
                if 1.18 < ratio <= 4.5:
                    u_e = np.clip(np.hypot(lx / rx, ly / ry), 0.0, 1.0)
                    s_rgb_e = _sample_stops_1d(u_e, rgb, stop_u)
                    pred_e = _eval_stops_1d(u_e, stop_u, s_rgb_e)
                    rmse_e = float(np.sqrt(np.mean((rgb - pred_e) ** 2)))
                    # Require meaningful improvement (at least 6% lower RMSE than circular)
                    if rmse_e < 0.94 * best_rmse:
                        best_rmse = rmse_e
                        best_kind = "radial_ellip"
                        best_geom = (cx, cy, math.degrees(ang), rx, ry)
                        best_stops = _prune_stops(stop_u, s_rgb_e, tol_rgb=tol_prune)

    return best_rmse, best_kind, best_geom, best_stops


def merge_gradient_regions_2x(
    reg_2x: np.ndarray,
    reg_pal: np.ndarray,
    pal_plabs: np.ndarray,
    sr_smooth_2x: np.ndarray,
    bnd_2x: np.ndarray,
    *,
    max_grad_rmse: float = 6.2,
    max_seam_bnd: float = 0.22,
) -> tuple[np.ndarray, np.ndarray, set[int]]:
    """Three-phase V4-boundary-blocked gradient region merger:
      - Phase 1 (Dome-First): Grow concentric highlight/blush cores (cheeks, chest domes, satin
        sheen, 3D spheres) outward across soft enclosing seams (`soft_perim` fraction >= 0.52)
        BEFORE outer midtone bands glue across different body parts!
      - Phase 2: Fast O(1) 2D linear-field RAG merge on remaining non-dome soft seams.
      - Phase 3: Final multi-stop linear/elliptical cleanup on leftover soft islands (`RMSE <= thr`).
    """
    n_reg = int(reg_2x.max()) + 1
    if n_reg < 2:
        return reg_2x, reg_pal, set()

    ea0, eb0, ew0, sb0, _ = _extract_rag_with_bnd(reg_2x, bnd_2x, n_reg)
    if len(ea0) == 0:
        return reg_2x, reg_pal, set()

    areas0 = np.bincount(reg_2x.ravel(), minlength=n_reg).astype(np.int64)
    la0 = pal_plabs[reg_pal[ea0]]
    lb0 = pal_plabs[reg_pal[eb0]]
    de0 = np.sqrt((la0[:, 0] - lb0[:, 0]) ** 2 + 4.0 * ((la0[:, 1] - lb0[:, 1]) ** 2 + (la0[:, 2] - lb0[:, 2]) ** 2))

    # --- Phase 1: Concentric Elliptical-Radial Dome Growth FIRST (prevents trapping inner highlights!) ---
    soft_perim0 = np.zeros(n_reg, dtype=np.float64)
    hard0: set[tuple[int, int]] = set()
    soft_edges0: list[tuple[int, int, int, float]] = []
    for a, b, w_ab, s_ab, d_ab in zip(ea0.tolist(), eb0.tolist(), ew0.tolist(), sb0.tolist(), de0.tolist()):
        if s_ab >= max_seam_bnd or d_ab >= 0.28:
            hard0.add((min(a, b), max(a, b)))
        else:
            soft_perim0[a] += w_ab
            soft_perim0[b] += w_ab
            soft_edges0.append((a, b, w_ab, s_ab))

    # Find genuine enclosing soft-dome cores (smaller region >= 52% soft-enclosed by one neighbor)
    dome_edges: list[tuple[float, int, int, int]] = []  # (-frac, area_small, inner, outer)
    for a, b, w_ab, _ in soft_edges0:
        if areas0[a] <= areas0[b]:
            inn, out = a, b
        else:
            inn, out = b, a
        frac = w_ab / max(soft_perim0[inn], 1.0)
        if frac >= 0.52 and areas0[inn] >= 40:
            dome_edges.append((-frac, int(areas0[inn]), inn, out))

    par0 = list(range(n_reg))
    radial_roots0: set[int] = set()

    def _f0(x: int) -> int:
        while par0[x] != x:
            par0[x] = par0[par0[x]]
            x = par0[x]
        return x

    if dome_edges:
        dome_edges.sort()
        cand0: set[int] = set()
        for _, _, inn, out in dome_edges:
            cand0.add(inn)
            cand0.add(out)
        in_c0 = np.zeros(n_reg, dtype=bool)
        for c in cand0:
            in_c0[c] = True
        ys0, xs0 = np.nonzero(in_c0[reg_2x])
        r0 = reg_2x[ys0, xs0]
        ord0 = np.argsort(r0, kind="mergesort")
        ys0, xs0, r0 = ys0[ord0], xs0[ord0], r0[ord0]
        u0, st0, cnt0 = np.unique(r0, return_index=True, return_counts=True)
        pts0: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        for rid, s_i, c_i in zip(u0.tolist(), st0.tolist(), cnt0.tolist()):
            step = max(1, c_i // 1000)
            yi = ys0[s_i : s_i + c_i : step]
            xi = xs0[s_i : s_i + c_i : step]
            pts0[rid] = (
                (xi.astype(np.float64) + 0.5) * 0.5,
                (yi.astype(np.float64) + 0.5) * 0.5,
                sr_smooth_2x[yi, xi].astype(np.float64),
            )

        dome_thr = min(float(max_grad_rmse), 5.8)
        for _pass in range(2):
            changed0 = False
            for _, _, inn, out in dome_edges:
                ri, ro = _f0(inn), _f0(out)
                if ri == ro:
                    continue
                if (min(ri, ro), max(ri, ro)) in hard0:
                    continue
                if ri not in pts0 or ro not in pts0:
                    continue
                xi, yi, ci = pts0[ri]
                xo, yo, co = pts0[ro]
                xs_c = np.concatenate([xi, xo])
                ys_c = np.concatenate([yi, yo])
                cs_c = np.concatenate([ci, co])
                st = max(1, len(xs_c) // 1400)
                rmse_r, _, _, _ = _fit_radial_ellip_from_samples(xs_c[::st], ys_c[::st], cs_c[::st])
                if rmse_r <= dome_thr:
                    if areas0[ro] < areas0[ri]:
                        ri, ro = ro, ri
                    par0[ri] = ro
                    areas0[ro] += areas0[ri]
                    pts0[ro] = (xs_c[::st], ys_c[::st], cs_c[::st])
                    radial_roots0.add(ro)
                    for ha, hb in list(hard0):
                        if ha == ri or hb == ri:
                            oth = _f0(hb if ha == ri else ha)
                            if oth != ro:
                                hard0.add((min(ro, oth), max(ro, oth)))
                    changed0 = True
            if not changed0:
                break

    lut0 = np.array([_f0(i) for i in range(n_reg)], dtype=np.int32)
    reg_p1 = lut0[reg_2x]
    u_p1, inv_p1 = np.unique(reg_p1, return_inverse=True)
    reg_p1 = inv_p1.reshape(reg_2x.shape).astype(np.int32)
    pal_p1 = reg_pal[u_p1]
    old2p1 = {int(o): i for i, o in enumerate(u_p1.tolist())}
    radial_p1 = {old2p1[_f0(r)] for r in radial_roots0 if _f0(r) in old2p1}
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
        if sb_ab >= max_seam_bnd or de_ab >= 0.28:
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
                # Don't let linear merge greedily destroy already-built radial domes unless super linear
                if (a in radial_p1 or b in radial_p1) and min(stats[a, 0], stats[b, 0]) > 2000:
                    continue
                comb = stats[a] + stats[b]
                _, rmse_l = _eval_linear_stats(comb)
                if rmse_l <= lin_thr:
                    heapq.heappush(heap, (rmse_l, a, b))

    while heap:
        _, a0, b0 = heapq.heappop(heap)
        ra, rb = _find(a0), _find(b0)
        if ra == rb:
            continue
        if (min(ra, rb), max(ra, rb)) in hard_pairs:
            continue
        edge_info = soft_adj[ra].get(rb)
        if edge_info is None:
            continue
        if (edge_info[1] / max(edge_info[0], 1.0)) >= max_seam_bnd:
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
    n_mid = len(uniq_r)

    # --- Phase 3: Final Multi-Stop Linear + Elliptical Radial Merge on Remaining Soft Seams ---
    ea2, eb2, ew2, sb2, _ = _extract_rag_with_bnd(reg_mid, bnd_2x, n_mid)
    areas2 = np.bincount(reg_mid.ravel(), minlength=n_mid)
    if len(ea2) == 0:
        return reg_mid, mid_pal, radial_hints

    soft_perim2 = np.zeros(n_mid, dtype=np.float64)
    hard2: set[tuple[int, int]] = set()
    soft_edges2: list[tuple[int, int, int, float]] = []
    for a, b, w_ab, s_ab in zip(ea2.tolist(), eb2.tolist(), ew2.tolist(), sb2.tolist()):
        la2 = pal_plabs[mid_pal[a]]
        lb2 = pal_plabs[mid_pal[b]]
        de2 = math.sqrt(float((la2[0] - lb2[0]) ** 2 + 4.0 * ((la2[1] - lb2[1]) ** 2 + (la2[2] - lb2[2]) ** 2)))
        if s_ab >= max_seam_bnd or de2 >= 0.30:
            hard2.add((min(a, b), max(a, b)))
        else:
            soft_perim2[a] += w_ab
            soft_perim2[b] += w_ab
            soft_edges2.append((a, b, w_ab, s_ab))

    if not soft_edges2:
        return reg_mid, mid_pal, radial_hints

    # Pre-sample pixels once for every region participating in soft edges (~0.08s)
    cand_nodes: set[int] = set()
    for a, b, _, _ in soft_edges2:
        cand_nodes.add(a)
        cand_nodes.add(b)

    node_pts: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    in_cand = np.zeros(n_mid, dtype=bool)
    for cn in cand_nodes:
        in_cand[cn] = True
    ys_all, xs_all = np.nonzero(in_cand[reg_mid])
    r_all = reg_mid[ys_all, xs_all]
    ord_r = np.argsort(r_all, kind="mergesort")
    ys_s, xs_s, r_s = ys_all[ord_r], xs_all[ord_r], r_all[ord_r]
    u_cn, st_cn, cnt_cn = np.unique(r_s, return_index=True, return_counts=True)
    for rid, s0, cnt in zip(u_cn.tolist(), st_cn.tolist(), cnt_cn.tolist()):
        step = max(1, cnt // 1000)
        yi = ys_s[s0 : s0 + cnt : step]
        xi = xs_s[s0 : s0 + cnt : step]
        node_pts[rid] = (
            (xi.astype(np.float64) + 0.5) * 0.5,
            (yi.astype(np.float64) + 0.5) * 0.5,
            sr_smooth_2x[yi, xi].astype(np.float64),
        )

    par2 = list(range(n_mid))

    def _f2(x: int) -> int:
        while par2[x] != x:
            par2[x] = par2[par2[x]]
            x = par2[x]
        return x

    # Prioritize soft edges where the smaller region's soft perimeter is heavily enclosed by its neighbor
    # (concentric highlights / blush cores / thigh rings merge inside-out first!)
    def _edge_prio(item: tuple[int, int, int, float]) -> tuple[float, int]:
        a, b, w_ab, _ = item
        sm = a if areas2[a] <= areas2[b] else b
        frac = w_ab / max(soft_perim2[sm], 1.0)
        return (-frac, int(areas2[sm]))

    soft_edges2.sort(key=_edge_prio)
    rad_thr = float(max_grad_rmse) + 0.6

    for _pass in range(2):
        merged_any = False
        for a, b, _, _ in soft_edges2:
            ra, rb = _f2(a), _f2(b)
            if ra == rb:
                continue
            if (min(ra, rb), max(ra, rb)) in hard2:
                continue
            if ra not in node_pts or rb not in node_pts:
                continue
            xa, ya, ca = node_pts[ra]
            xb, yb, cb = node_pts[rb]
            xs_c = np.concatenate([xa, xb])
            ys_c = np.concatenate([ya, yb])
            cs_c = np.concatenate([ca, cb])
            # Cap evaluation sample to 1600 pts for speed
            if len(xs_c) > 1600:
                st = max(1, len(xs_c) // 1600)
                xs_e, ys_e, cs_e = xs_c[::st], ys_c[::st], cs_c[::st]
            else:
                xs_e, ys_e, cs_e = xs_c, ys_c, cs_c

            # Evaluate BOTH multi-stop linear (handles 3-stop curved ramps!) AND elliptical radial!
            rmse_l, _, _ = _fit_linear_from_samples(xs_e, ys_e, cs_e)
            rmse_r, _, _, _ = _fit_radial_ellip_from_samples(xs_e, ys_e, cs_e)
            best_m = min(rmse_l, rmse_r)
            if best_m <= rad_thr:
                # Merge smaller into larger
                if areas2[ra] < areas2[rb]:
                    ra, rb = rb, ra
                par2[rb] = ra
                areas2[ra] += areas2[rb]
                st_k = max(1, len(xs_c) // 1600)
                node_pts[ra] = (xs_c[::st_k], ys_c[::st_k], cs_c[::st_k])
                if rmse_r < rmse_l:
                    radial_hints.add(ra)
                # Propagate hard barriers onto ra
                for other_a, other_b in list(hard2):
                    if other_a == rb or other_b == rb:
                        o = other_b if other_a == rb else other_a
                        ro = _f2(o)
                        if ro != ra:
                            hard2.add((min(ra, ro), max(ra, ro)))
                merged_any = True
        if not merged_any:
            break

    lut2 = np.array([_f2(i) for i in range(n_mid)], dtype=np.int32)
    reg_fin = lut2[reg_mid]
    uniq2, inv2 = np.unique(reg_fin, return_inverse=True)
    reg_fin = inv2.reshape(reg_2x.shape).astype(np.int32)
    fin_pal = mid_pal[uniq2]
    old_to_new = {int(o): i for i, o in enumerate(uniq2.tolist())}
    fin_radial = {old_to_new[_f2(r)] for r in radial_hints if _f2(r) in old_to_new}
    return reg_fin, fin_pal, fin_radial


def fit_region_svg_fills(
    reg_2x: np.ndarray,
    reg_pal: np.ndarray,
    pal_hexes: list[str],
    sr_smooth_2x: np.ndarray,
    *,
    radial_hints: set[int] | None = None,
    min_grad_area_2x: int = 160,
    max_stops: int = 6,
) -> list[SvgFillSpec]:
    """Fit optimal SVG fill (`solid`, `<linearGradient>`, circular or elliptical `<radialGradient>`) per region."""
    n_reg = int(reg_2x.max()) + 1
    areas = np.bincount(reg_2x.ravel(), minlength=n_reg)
    hints = radial_hints or set()

    specs: list[SvgFillSpec] = [SvgFillSpec(kind="solid", solid_hex=pal_hexes[int(reg_pal[r])]) for r in range(n_reg)]
    big_mask = areas >= min_grad_area_2x
    if not np.any(big_mask):
        return specs

    px_big = big_mask[reg_2x]
    ys, xs = np.nonzero(px_big)
    r_ids = reg_2x[ys, xs]
    order = np.argsort(r_ids, kind="mergesort")
    r_s = r_ids[order]
    ys_s = ys[order]
    xs_s = xs[order]
    u_r, starts, counts = np.unique(r_s, return_index=True, return_counts=True)

    for rid, s0, cnt in zip(u_r.tolist(), starts.tolist(), counts.tolist()):
        step = max(1, cnt // 3200)
        yi = ys_s[s0 : s0 + cnt : step]
        xi = xs_s[s0 : s0 + cnt : step]
        rgb = sr_smooth_2x[yi, xi].astype(np.float64)
        mean_c = np.mean(rgb, axis=0)
        rmse_const = float(np.sqrt(np.mean((rgb - mean_c[None, :]) ** 2)))
        solid_hx = _rgb_to_hex(*mean_c)

        if rmse_const < 2.8:
            specs[rid] = SvgFillSpec(kind="solid", solid_hex=solid_hx)
            continue

        x1 = (xi.astype(np.float64) + 0.5) * 0.5
        y1 = (yi.astype(np.float64) + 0.5) * 0.5
        rmse_lin, geom_lin, stops_lin = _fit_linear_from_samples(x1, y1, rgb, max_stops=max_stops)
        rmse_rad, rad_kind, geom_rad, stops_rad = _fit_radial_ellip_from_samples(x1, y1, rgb, max_stops=max_stops)

        rad_bias = 0.98 if rid in hints else 0.92
        if rmse_rad <= 0.74 * rmse_const and rmse_rad <= rad_bias * rmse_lin and len(stops_rad) >= 2:
            specs[rid] = SvgFillSpec(kind=rad_kind, solid_hex=solid_hx, geom=geom_rad, stops=stops_rad)
        elif rmse_lin <= 0.76 * rmse_const and len(stops_lin) >= 2:
            specs[rid] = SvgFillSpec(kind="linear", solid_hex=solid_hx, geom=geom_lin, stops=stops_lin)
        else:
            specs[rid] = SvgFillSpec(kind="solid", solid_hex=solid_hx)

    return specs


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

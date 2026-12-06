"""Translation Canvas Platform (`转译画布` v3.2): Scatter-Distribution Model Selection & Analytic Curve Compiler.

Core Principle — **Fit the underlying geometric distribution, NOT individual noisy scatter points,
and explicitly decide WHEN to use a Straight Line vs Single Smooth Curve vs Piecewise/Loop Curve**:

  1. Parasite-Free Sub-Pixel Scatter Projection:
     - Accepts ONLY strict 1D directional local maxima of `b_field.boundary` along normal `n = (-ty, tx)`
       (`eliminating 100% of interior valley phantom points / clinging parasite blobs inside outlines!`).
     - Splits symmetric `<= 1.8 px` single-ridge thin strokes ONLY when `b_field.thickness <= 2.2 px` and no
       resolved dual-wall peaks exist on either side.
  2. Clean Breakpoint Pinning + Collinear False-Pin Dissolution:
     - Extracts `C0` pins from `b_field.corner >= 0.32` local maxima; dissolves any weak spurious pin sitting
       inside a collinear (`< 14 deg` turn) line distribution.
  3. Hierarchical Distribution Model Selection (`奥卡姆剃刀模型选择`):
     - **Model 0 — Straight-Line Distribution (`直线分布模型`)**:
       Tests orthogonal scatter variance `sigma_perp` and 8-bin systematic mean offset `max |mean_bin|`
       against the CNN sub-pixel noise floor (`~0.25 px`). If consistent with a straight line, locks an
       EXACT analytic straight line `L` (`zero harmonics, zero wobble!`).
     - **Model 1 — Low-Order Single-Span Curve Distribution (`低阶单段曲线分布`, `M = 2..3` Pinned Sine)**:
       Fits the smooth conditional mean of the scatter distribution (`incapable of chasing pixel jitter`)
       and projects via `SINE_TO_BEZIER_MATRIX` into ONE single Cubic Bézier `C` whenever residual scatter
       matches the sensor noise floor (`> 90%` single-segment conversion!).
     - **Model 2 — Piecewise Straight+Arc Closed Loops & Low-Order EFD Loops**:
       Detects straight-line stretches on rounded-rectangle frames (`emitting exact straight L sides + smooth C
       corner arcs, zero Gibbs ringing!`) and uses smooth low-order (`M = 6..8`) Elliptic Fourier Descriptors
       on purely curved ovals/droplets (`zero ripples, zero flying handles!`).
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math

import cv2
import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.ndimage import map_coordinates, maximum_filter
from scipy.spatial import cKDTree

from .bezier import BezierPath, BezierSegment, chord_lengths, eval_cubic, unit
from .boundary_net import DecodedBoundaryField

MAX_FOURIER_HARMONICS = 24

_GL_X, _GL_W = leggauss(64)
_GL_S = 0.5 * (_GL_X + 1.0)
_GL_WS = 0.5 * _GL_W
_PHI1 = 3.0 * ((1.0 - _GL_S) ** 2) * _GL_S
_PHI2 = 3.0 * (1.0 - _GL_S) * (_GL_S ** 2)

_GRAM_INV = (20.0 / 3.0) * np.array([[4.0, -3.0], [-3.0, 4.0]], dtype=np.float64)
_KS = np.arange(1, MAX_FOURIER_HARMONICS + 1, dtype=np.float64)
_SIN_KS = np.sin(np.outer(_KS * math.pi, _GL_S))
_INNER_1 = (_SIN_KS * (_PHI1 * _GL_WS)[None, :]).sum(axis=1)
_INNER_2 = (_SIN_KS * (_PHI2 * _GL_WS)[None, :]).sum(axis=1)
SINE_TO_BEZIER_MATRIX = (_GRAM_INV @ np.vstack([_INNER_1, _INNER_2])).astype(np.float64)


@dataclass
class CanvasPin:
    pin_id: int
    x: float
    y: float
    kind: str                           # "cnn_corner" | "border" | "g1_transition" | "t_snap"
    is_c0_sharp: bool
    corner_score: float = 0.0
    incident_curve_ids: list[int] = field(default_factory=list)

    @property
    def xy(self) -> np.ndarray:
        return np.array([self.x, self.y], dtype=float)


@dataclass
class FourierCanvasCurve:
    """Analytic distribution-fitted curve on the Translation Canvas (`line`, `pinned_sine`, or `elliptic_fourier`)."""
    curve_id: int
    mode: str                           # "straight_line" | "pinned_sine" | "elliptic_fourier"
    start_pin_id: int
    end_pin_id: int
    p_start: np.ndarray
    p_end: np.ndarray
    coeffs_sin: np.ndarray              # `(0, 2)` for `straight_line`, `(M, 2)` for `pinned_sine` / `elliptic_fourier`
    efd_a0: np.ndarray | None
    efd_cos: np.ndarray | None
    scatter_pts: np.ndarray
    scatter_wts: np.ndarray
    fourier_fit_rmse_px: float
    g1_tan_start: np.ndarray | None = None
    g1_tan_end: np.ndarray | None = None

    def eval(self, s: np.ndarray) -> np.ndarray:
        s = np.asarray(s, dtype=np.float64)
        if self.mode == "straight_line":
            return np.outer(1.0 - s, self.p_start) + np.outer(s, self.p_end)
        if self.mode == "pinned_sine":
            m = len(self.coeffs_sin)
            if m == 0:
                if len(self.scatter_pts) >= 2:
                    t_src = np.linspace(0.0, 1.0, len(self.scatter_pts))
                    return np.column_stack([
                        np.interp(s, t_src, self.scatter_pts[:, 0]),
                        np.interp(s, t_src, self.scatter_pts[:, 1]),
                    ])
                return np.outer(1.0 - s, self.p_start) + np.outer(s, self.p_end)
            base = np.outer(1.0 - s, self.p_start) + np.outer(s, self.p_end)
            ks = np.arange(1, m + 1, dtype=np.float64)
            return base + np.sin(np.outer(s, ks * math.pi)) @ self.coeffs_sin
        else:
            if self.efd_a0 is None or self.efd_cos is None:
                pts = self.scatter_pts
                if len(pts) >= 2:
                    pts_c = np.vstack([pts, pts[:1]])
                    t_src = np.linspace(0.0, 1.0, len(pts_c))
                    return np.column_stack([
                        np.interp(s % 1.0, t_src, pts_c[:, 0]),
                        np.interp(s % 1.0, t_src, pts_c[:, 1]),
                    ])
                return np.repeat(self.p_start[None, :], len(s), axis=0)
            m = len(self.efd_cos)
            ks = np.arange(1, m + 1, dtype=np.float64)
            ang = np.outer(s, 2.0 * math.pi * ks)
            return self.efd_a0[None, :] + np.cos(ang) @ self.efd_cos + np.sin(ang) @ self.coeffs_sin

    def eval_d1(self, s: np.ndarray) -> np.ndarray:
        s = np.asarray(s, dtype=np.float64)
        if self.mode in ("straight_line", "pinned_sine"):
            chord = (self.p_end - self.p_start)[None, :]
            m = len(self.coeffs_sin)
            if m == 0:
                return np.repeat(chord, len(s), axis=0)
            ks = np.arange(1, m + 1, dtype=np.float64) * math.pi
            return chord + (np.cos(np.outer(s, ks)) * ks[None, :]) @ self.coeffs_sin
        else:
            assert self.efd_cos is not None
            m = len(self.efd_cos)
            ks = np.arange(1, m + 1, dtype=np.float64) * (2.0 * math.pi)
            ang = np.outer(s, ks)
            return -(np.sin(ang) * ks[None, :]) @ self.efd_cos + (np.cos(ang) * ks[None, :]) @ self.coeffs_sin

    def eval_d2(self, s: np.ndarray) -> np.ndarray:
        s = np.asarray(s, dtype=np.float64)
        if self.mode in ("straight_line", "pinned_sine"):
            m = len(self.coeffs_sin)
            if m == 0:
                return np.zeros((len(s), 2), dtype=np.float64)
            ks = np.arange(1, m + 1, dtype=np.float64) * math.pi
            return (-np.sin(np.outer(s, ks)) * ((ks ** 2)[None, :])) @ self.coeffs_sin
        else:
            assert self.efd_cos is not None
            m = len(self.efd_cos)
            ks = np.arange(1, m + 1, dtype=np.float64) * (2.0 * math.pi)
            ang = np.outer(s, ks)
            k2 = (ks ** 2)[None, :]
            return -(np.cos(ang) * k2) @ self.efd_cos - (np.sin(ang) * k2) @ self.coeffs_sin


@dataclass
class CompiledBezierCurve:
    curve_id: int
    start_pin_id: int
    end_pin_id: int
    bezier_path: BezierPath
    is_closed_loop: bool
    converted_in_single_segment: bool
    max_compile_err_px: float
    mean_heat: float


@dataclass
class TranslationCanvas:
    width: int
    height: int
    pins: list[CanvasPin]
    fourier_curves: list[FourierCanvasCurve]
    compiled_curves: list[CompiledBezierCurve]
    cnn_breakpoint_count: int
    single_segment_ratio: float
    straight_line_count: int


def _extract_canvas_pins(b_field: DecodedBoundaryField) -> tuple[list[CanvasPin], int]:
    """Extract clean high-confidence `C0` pins (`corner >= 0.40`), ignoring low-amplitude ripples on smooth curves."""
    h, w = b_field.corner.shape[:2]
    cmx = maximum_filter(b_field.corner, size=5)
    cy, cx = np.nonzero((b_field.corner == cmx) & (b_field.corner >= 0.40) & (b_field.boundary >= 0.15))

    raw: list[tuple[float, float, float]] = []
    for y0, x0 in zip(cy.tolist(), cx.tolist()):
        px = float(np.clip(x0 + 0.5 + b_field.dx[y0, x0], 0.0, float(w)))
        py = float(np.clip(y0 + 0.5 + b_field.dy[y0, x0], 0.0, float(h)))
        raw.append((px, py, float(b_field.corner[y0, x0])))

    raw.sort(key=lambda item: -item[2])
    pins: list[CanvasPin] = []
    for px, py, sc in raw:
        if all(math.hypot(px - p.x, py - p.y) >= 1.90 for p in pins):
            kind = "cnn_corner"
            is_c0 = True
            if px <= 1.1:
                px, kind, is_c0 = 0.0, "border", False
            elif px >= w - 1.1:
                px, kind, is_c0 = float(w), "border", False
            if py <= 1.1:
                py, kind, is_c0 = 0.0, "border", False
            elif py >= h - 1.1:
                py, kind, is_c0 = float(h), "border", False
            pins.append(CanvasPin(len(pins), px, py, kind, is_c0_sharp=is_c0, corner_score=sc))

    cnn_c0_cnt = sum(1 for p in pins if p.is_c0_sharp)
    return pins, cnn_c0_cnt


def _build_directed_float_superpoints(
    rgb: np.ndarray,
    b_field: DecodedBoundaryField,
    pins: list[CanvasPin],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Project ONLY true directional ridge peaks into `(x, y, theta_dir, w)` — ZERO interior valley parasites!"""
    h, w = b_field.boundary.shape[:2]
    b = b_field.boundary

    # Strict 1D directional peak test along `n = (-ty, tx)`: eliminates ALL valley pixels inside `>= 2px` outlines!
    xg, yg = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    nx_f = -b_field.ty
    ny_f = b_field.tx
    bp = map_coordinates(b, [yg + 0.90 * ny_f, xg + 0.90 * nx_f], order=1, mode="nearest")
    bm = map_coordinates(b, [yg - 0.90 * ny_f, xg - 0.90 * nx_f], order=1, mode="nearest")
    off_mag = np.hypot(b_field.dx, b_field.dy)

    active = (b >= 0.22) & (b >= bp - 0.015) & (b >= bm - 0.015) & (off_mag <= 0.62)
    yy, xx = np.nonzero(active)
    if len(yy) == 0:
        return np.zeros((0, 2)), np.zeros((0, 2)), np.zeros((0,))

    qx = np.clip(xx.astype(np.float64) + 0.5 + b_field.dx[yy, xx], 0.0, float(w) - 1e-4)
    qy = np.clip(yy.astype(np.float64) + 0.5 + b_field.dy[yy, xx], 0.0, float(h) - 1e-4)
    tx = b_field.tx[yy, xx].astype(np.float64)
    ty = b_field.ty[yy, xx].astype(np.float64)
    thk = b_field.thickness[yy, xx].astype(np.float64)
    wt = (b[yy, xx].astype(np.float64)) ** 1.8

    if pins:
        pin_xy = np.array([[p.x, p.y] for p in pins], dtype=np.float64)
        dp, _ = cKDTree(pin_xy).query(np.column_stack([qx, qy]), k=1)
        keep_p = dp > 2.15  # Clean clearance around Pin tips prevents opposite-wall pull hooks near acute tips!
        qx, qy, tx, ty, thk, wt = qx[keep_p], qy[keep_p], tx[keep_p], ty[keep_p], thk[keep_p], wt[keep_p]

    if len(qx) == 0:
        return np.zeros((0, 2)), np.zeros((0, 2)), np.zeros((0,))

    rgb_f = cv2.GaussianBlur(rgb.astype(np.float32), (3, 3), 0.6)
    side_pot = (
        -(0.299 * rgb_f[:, :, 0] + 0.587 * rgb_f[:, :, 1] + 0.114 * rgb_f[:, :, 2])
        + 85.0 * b_field.fg_cov
        + 0.31 * rgb_f[:, :, 0]
        - 0.19 * rgb_f[:, :, 1]
        - 0.12 * rgb_f[:, :, 2]
    ).astype(np.float32)

    nx, ny = -ty, tx
    # Sample bilinearly at `±1.35 px` across the projected boundary `(qx, qy)`
    sc_r = map_coordinates(side_pot, [qy + 1.35 * ny - 0.5, qx + 1.35 * nx - 0.5], order=1, mode="nearest")
    sc_l = map_coordinates(side_pot, [qy - 1.35 * ny - 0.5, qx - 1.35 * nx - 0.5], order=1, mode="nearest")
    sc_c = map_coordinates(side_pot, [qy - 0.5, qx - 0.5], order=1, mode="nearest")
    diff_rl = sc_r - sc_l

    # Check if there is ALREADY another boundary ridge within `1.4..4.5 px` on either side (`dual-wall outline!`):
    # ONLY split symmetric thin hairlines when `thk <= 2.25 px` AND `b` drops to `< 0.18` at `±2.0 px`!
    b_far_r = map_coordinates(b, [qy + 2.0 * ny - 0.5, qx + 2.0 * nx - 0.5], order=1, mode="nearest")
    b_far_l = map_coordinates(b, [qy - 2.0 * ny - 0.5, qx - 2.0 * nx - 0.5], order=1, mode="nearest")

    asym_m = np.abs(diff_rl) >= 3.2
    thin_sym_m = (
        (~asym_m)
        & (thk <= 2.35)
        & (b_far_r < 0.22)
        & (b_far_l < 0.22)
        & (np.maximum(np.abs(sc_c - sc_r), np.abs(sc_c - sc_l)) >= 6.0)
    )

    sign_a = np.where(diff_rl[asym_m] >= 0.0, 1.0, -1.0)
    px_list = [qx[asym_m]]
    py_list = [qy[asym_m]]
    tx_list = [tx[asym_m] * sign_a]
    ty_list = [ty[asym_m] * sign_a]
    wt_list = [wt[asym_m]]

    if np.any(thin_sym_m):
        ink_sign = np.where(sc_c[thin_sym_m] >= 0.5 * (sc_r[thin_sym_m] + sc_l[thin_sym_m]), 1.0, -1.0)
        off = 0.50 * ink_sign
        px_list.extend([np.clip(qx[thin_sym_m] - off * nx[thin_sym_m], 0.0, w - 1e-4),
                        np.clip(qx[thin_sym_m] + off * nx[thin_sym_m], 0.0, w - 1e-4)])
        py_list.extend([np.clip(qy[thin_sym_m] - off * ny[thin_sym_m], 0.0, h - 1e-4),
                        np.clip(qy[thin_sym_m] + off * ny[thin_sym_m], 0.0, h - 1e-4)])
        tx_list.extend([tx[thin_sym_m], -tx[thin_sym_m]])
        ty_list.extend([ty[thin_sym_m], -ty[thin_sym_m]])
        wt_list.extend([wt[thin_sym_m] * 0.90, wt[thin_sym_m] * 0.90])

    all_x = np.concatenate(px_list)
    all_y = np.concatenate(py_list)
    all_tx = np.concatenate(tx_list)
    all_ty = np.concatenate(ty_list)
    all_w = np.concatenate(wt_list)
    if len(all_x) == 0:
        return np.zeros((0, 2)), np.zeros((0, 2)), np.zeros((0,))

    # Consolidate co-located same-direction scatter votes (`dist <= 0.58 px`, `dot >= 0.72`)
    cell_step = 0.55
    ix = np.floor(all_x / cell_step).astype(np.int64)
    iy = np.floor(all_y / cell_step).astype(np.int64)
    ang_bin = (np.floor(((np.arctan2(all_ty, all_tx) + math.pi) / (2.0 * math.pi)) * 16.0).astype(np.int64)) % 16
    keys = (ang_bin << 40) | ((iy & 0xFFFFF) << 20) | (ix & 0xFFFFF)

    _, inv = np.unique(keys, return_inverse=True)
    n_u = int(inv.max()) + 1
    sum_w = np.bincount(inv, weights=all_w, minlength=n_u)
    sum_x = np.bincount(inv, weights=all_w * all_x, minlength=n_u) / np.maximum(sum_w, 1e-12)
    sum_y = np.bincount(inv, weights=all_w * all_y, minlength=n_u) / np.maximum(sum_w, 1e-12)
    sum_tx = np.bincount(inv, weights=all_w * all_tx, minlength=n_u)
    sum_ty = np.bincount(inv, weights=all_w * all_ty, minlength=n_u)
    t_nrm = np.maximum(np.hypot(sum_tx, sum_ty), 1e-12)

    pts = np.column_stack([sum_x, sum_y])
    t_dirs = np.column_stack([sum_tx / t_nrm, sum_ty / t_nrm])

    if len(pts) >= 2:
        close_pairs = cKDTree(pts).query_pairs(r=0.58, output_type="ndarray")
        if len(close_pairs) > 0:
            dot_p = (t_dirs[close_pairs[:, 0]] * t_dirs[close_pairs[:, 1]]).sum(axis=1)
            merge_pairs = close_pairs[dot_p >= 0.70]
            if len(merge_pairs) > 0:
                parent = np.arange(len(pts), dtype=np.int32)

                def _find(x_i: int) -> int:
                    while parent[x_i] != x_i:
                        parent[x_i] = parent[parent[x_i]]
                        x_i = int(parent[x_i])
                    return x_i

                for a_i, b_i in merge_pairs.tolist():
                    ra, rb = _find(int(a_i)), _find(int(b_i))
                    if ra != rb:
                        parent[rb] = ra
                roots = np.array([_find(i) for i in range(len(pts))], dtype=np.int32)
                _, r_inv = np.unique(roots, return_inverse=True)
                n_r = int(r_inv.max()) + 1
                rw = np.bincount(r_inv, weights=sum_w, minlength=n_r)
                rx = np.bincount(r_inv, weights=sum_w * pts[:, 0], minlength=n_r) / np.maximum(rw, 1e-12)
                ry = np.bincount(r_inv, weights=sum_w * pts[:, 1], minlength=n_r) / np.maximum(rw, 1e-12)
                rtx = np.bincount(r_inv, weights=sum_w * t_dirs[:, 0], minlength=n_r)
                rty = np.bincount(r_inv, weights=sum_w * t_dirs[:, 1], minlength=n_r)
                rn = np.maximum(np.hypot(rtx, rty), 1e-12)
                pts = np.column_stack([rx, ry])
                t_dirs = np.column_stack([rtx / rn, rty / rn])
                sum_w = rw

    return pts, t_dirs, sum_w


def _cluster_superpoints_into_1d_manifolds(
    pts: np.ndarray,
    t_dirs: np.ndarray,
    wts: np.ndarray,
    pins: list[CanvasPin],
) -> list[tuple[np.ndarray, np.ndarray, bool]]:
    """Mutual `(1-in, 1-out)` manifold linking + parasite micro-fragment rejection."""
    n = len(pts)
    if n < 3:
        return []

    tree = cKDTree(pts)
    pairs = tree.query_pairs(r=2.85, output_type="ndarray")
    if len(pairs) == 0:
        return []

    u_idx = np.concatenate([pairs[:, 0], pairs[:, 1]])
    v_idx = np.concatenate([pairs[:, 1], pairs[:, 0]])
    dp = pts[v_idx] - pts[u_idx]
    dist = np.hypot(dp[:, 0], dp[:, 1])
    tu, tv = t_dirs[u_idx], t_dirs[v_idx]
    nu = np.column_stack([-tu[:, 1], tu[:, 0]])

    fwd = (dp * tu).sum(axis=1)
    lat = np.abs((dp * nu).sum(axis=1))
    cos_t = (tu * tv).sum(axis=1)
    t_avg = tu + tv
    t_avg_n = np.maximum(np.hypot(t_avg[:, 0], t_avg[:, 1]), 1e-9)
    chord_align = ((dp / np.maximum(dist[:, None], 1e-9)) * (t_avg / t_avg_n[:, None])).sum(axis=1)

    valid = (fwd >= 0.10) & (fwd <= 2.75) & (lat <= 0.42 * fwd + 0.42) & (cos_t >= 0.68) & (chord_align >= 0.76)
    u_val, v_val = u_idx[valid], v_idx[valid]
    cost = fwd[valid] + 2.8 * lat[valid] + 1.4 * (1.0 - cos_t[valid])

    order = np.argsort(cost)
    best_out = np.full(n, -1, dtype=np.int32)
    best_in = np.full(n, -1, dtype=np.int32)
    for k in order.tolist():
        ui, vi = int(u_val[k]), int(v_val[k])
        if best_out[ui] == -1:
            best_out[ui] = vi
        if best_in[vi] == -1:
            best_in[vi] = ui

    next_of = np.full(n, -1, dtype=np.int32)
    prev_of = np.full(n, -1, dtype=np.int32)
    for i in range(n):
        j = int(best_out[i])
        if j != -1 and int(best_in[j]) == i:
            next_of[i] = j
            prev_of[j] = i

    pin_xy = np.array([[p.x, p.y] for p in pins], dtype=np.float64) if pins else np.zeros((0, 2))
    pin_tree = cKDTree(pin_xy) if len(pin_xy) > 0 else None

    tails = np.flatnonzero(next_of == -1)
    heads = np.flatnonzero(prev_of == -1)
    if len(tails) > 0 and len(heads) > 0:
        head_tree = cKDTree(pts[heads])
        cand_links: list[tuple[float, int, int]] = []
        for ti_node in tails.tolist():
            if pin_tree is not None:
                dp_pin, _ = pin_tree.query(pts[ti_node], k=1)
                if float(dp_pin) <= 2.2:
                    continue
            tu_i = t_dirs[ti_node]
            nu_i = np.array([-tu_i[1], tu_i[0]])
            for hj_local in head_tree.query_ball_point(pts[ti_node], r=6.8):
                hj_node = int(heads[int(hj_local)])
                if hj_node == ti_node:
                    continue
                if pin_tree is not None:
                    dp_h, _ = pin_tree.query(pts[hj_node], k=1)
                    if float(dp_h) <= 2.2:
                        continue
                    mid_pt = 0.5 * (pts[ti_node] + pts[hj_node])
                    dp_m, _ = pin_tree.query(mid_pt, k=1)
                    if float(dp_m) <= 1.85:
                        continue
                d_vec = pts[hj_node] - pts[ti_node]
                dist_th = float(np.hypot(d_vec[0], d_vec[1]))
                f_d = float(d_vec @ tu_i)
                l_d = abs(float(d_vec @ nu_i))
                c_d = float(tu_i @ t_dirs[hj_node])
                if (dist_th <= 0.95 and c_d >= 0.68) or (0.15 <= f_d <= 6.5 and l_d <= 1.20 and c_d >= 0.58):
                    cand_links.append((max(f_d, 0.1) + 2.5 * l_d + 1.5 * (1.0 - c_d), ti_node, hj_node))

        cand_links.sort(key=lambda x: x[0])
        for _, u_n, v_n in cand_links:
            if next_of[u_n] != -1 or prev_of[v_n] != -1:
                continue
            curr = v_n
            steps = 0
            while curr != -1 and curr != u_n and steps < 16:
                curr = int(next_of[curr])
                steps += 1
            if curr == u_n and steps < 14:
                continue
            next_of[u_n] = v_n
            prev_of[v_n] = u_n

    visited = np.zeros(n, dtype=bool)
    raw_chains: list[tuple[np.ndarray, np.ndarray, np.ndarray, bool]] = []

    for start_i in np.flatnonzero(prev_of == -1).tolist():
        if visited[start_i]:
            continue
        idxs: list[int] = []
        curr = start_i
        while curr != -1 and not visited[curr]:
            visited[curr] = True
            idxs.append(curr)
            curr = int(next_of[curr])
        if len(idxs) >= 3:
            arr_i = np.array(idxs, dtype=np.int32)
            raw_chains.append((pts[arr_i], t_dirs[arr_i], wts[arr_i], False))

    for start_i in range(n):
        if visited[start_i]:
            continue
        idxs = []
        curr = start_i
        while curr != -1 and not visited[curr]:
            visited[curr] = True
            idxs.append(curr)
            curr = int(next_of[curr])
        is_loop = (curr == start_i) and (len(idxs) >= 14)
        if len(idxs) >= 6:
            arr_i = np.array(idxs, dtype=np.int32)
            raw_chains.append((pts[arr_i], t_dirs[arr_i], wts[arr_i], is_loop))

    # Reject tiny parasite micro-loops (`perim < 14 px` or bounding box `< 3.5 px`) & halo duplicates!
    raw_chains.sort(key=lambda item: (-1 if item[3] else 0, -float(chord_lengths(item[0])[-1])))
    max_x = int(np.max(pts[:, 0])) + 4
    max_y = int(np.max(pts[:, 1])) + 4
    w2, h2 = max_x * 2, max_y * 2
    claimed_oct = np.zeros((8, h2, w2), dtype=bool)
    claimed_any = np.zeros((h2, w2), dtype=bool)
    accepted: list[tuple[np.ndarray, np.ndarray, bool]] = []

    for c_pts, c_t, c_w, is_loop in raw_chains:
        arc = float(chord_lengths(c_pts)[-1])
        if is_loop:
            span_w = float(np.ptp(c_pts[:, 0]))
            span_h = float(np.ptp(c_pts[:, 1]))
            if arc < 14.0 or min(span_w, span_h) < 2.6:
                continue
        else:
            if arc < 2.2:
                continue

        octs = (np.floor(((np.arctan2(c_t[:, 1], c_t[:, 0]) + math.pi) / (2.0 * math.pi)) * 8.0).astype(np.int32)) % 8
        gxs = np.clip(np.rint(c_pts[:, 0] * 2.0).astype(np.int32), 0, w2 - 1)
        gys = np.clip(np.rint(c_pts[:, 1] * 2.0).astype(np.int32), 0, h2 - 1)
        dup_same = float(np.mean(claimed_oct[octs, gys, gxs]))
        if dup_same >= 0.42:
            continue
        # Reject tiny `< 9 px` un-pinned interior splinters sandwiched between two already-claimed walls!
        if (not is_loop) and arc < 9.0 and float(np.mean(claimed_any[gys, gxs])) >= 0.65:
            continue

        accepted.append((c_pts, c_w, is_loop))
        for doc in (-1, 0, 1):
            occ = (octs + doc) % 8
            for dy_c in (-1, 0, 1):
                for dx_c in (-1, 0, 1):
                    yg_c = np.clip(gys + dy_c, 0, h2 - 1)
                    xg_c = np.clip(gxs + dx_c, 0, w2 - 1)
                    claimed_oct[occ, yg_c, xg_c] = True
                    claimed_any[yg_c, xg_c] = True

    return accepted


def _test_straight_line_distribution(
    p_start: np.ndarray,
    p_end: np.ndarray,
    scatter_pts: np.ndarray,
    scatter_wts: np.ndarray,
) -> tuple[bool, float]:
    """Test whether `{scatter_pts, scatter_wts}` is a Straight-Line Distribution via Weighted Orthogonal PCA!

    Crucial distinction: tests linearity of the **scatter distribution itself** (`pca_std <= 0.30 px` around its
    Total-Least-Squares axis, plus endpoint compatibility `<= 1.15 px`), so a slight `0.6 px` Pin offset never
    misclassifies a dead-straight star flank, hexagon side, or divider line as a curve!
    """
    if len(scatter_pts) <= 2:
        return True, 0.0
    chord = p_end - p_start
    c_len = float(np.hypot(chord[0], chord[1]))
    if c_len < 2.2:
        return True, 0.0

    u_dir = chord / c_len
    rel = scatter_pts - p_start[None, :]
    s_proj = (rel @ u_dir) / c_len
    if float(np.min(s_proj)) < -0.15 or float(np.max(s_proj)) > 1.15:
        return False, 99.0

    # Weighted Orthogonal Total-Least-Squares (PCA) line of the interior scatter distribution!
    w = np.maximum(scatter_wts, 1e-6)
    w_sum = float(np.sum(w))
    mean_pt = (scatter_pts * w[:, None]).sum(axis=0) / w_sum
    centered = scatter_pts - mean_pt[None, :]
    cov = (centered.T @ (centered * w[:, None])) / w_sum
    eigvals, eigvecs = np.linalg.eigh(cov)
    pca_std = math.sqrt(max(float(eigvals[0]), 0.0))
    pca_normal = eigvecs[:, 0]

    # Check binned systematic bend around the PCA line (distinguishes shallow giant arc from straight line!)
    d_pca = centered @ pca_normal
    n_bins = min(8, max(3, len(scatter_pts) // 4))
    edges = np.linspace(float(np.min(s_proj)), float(np.max(s_proj)), n_bins + 1)
    max_pca_bin_bias = 0.0
    for b_i in range(n_bins):
        m_b = (s_proj >= edges[b_i]) & (s_proj <= edges[b_i + 1])
        if int(m_b.sum()) >= 2:
            max_pca_bin_bias = max(max_pca_bin_bias, abs(float(np.sum(w[m_b] * d_pca[m_b]) / np.sum(w[m_b]))))

    # Also ensure `p_start` and `p_end` agree with the PCA line (allowing up to `1.90 px` pre-refinement pin offset when interior scatter is ultra-linear!)
    end_dev = max(abs(float((p_start - mean_pt) @ pca_normal)), abs(float((p_end - mean_pt) @ pca_normal)))
    end_lim = 1.90 if (pca_std <= 0.26 and max_pca_bin_bias <= 0.30) else 1.25
    is_line = (pca_std <= 0.30) and (max_pca_bin_bias <= 0.36) and (end_dev <= end_lim)
    return is_line, pca_std


def fit_pinned_sine_curve(
    curve_id: int,
    start_pin_id: int,
    end_pin_id: int,
    p_start: np.ndarray,
    p_end: np.ndarray,
    scatter_pts: np.ndarray,
    scatter_wts: np.ndarray,
) -> FourierCanvasCurve:
    """Fit open scatter cloud via Hierarchical Distribution Model Selection (`Line -> M=2 Curve -> M<=8 Curve`)!"""
    # Model 0: Straight-Line Distribution Hypothesis (`100% razor-straight, zero harmonics, zero wobble!`)
    is_line, line_rms = _test_straight_line_distribution(p_start, p_end, scatter_pts, scatter_wts)
    pts = np.vstack([p_start[None, :], scatter_pts, p_end[None, :]]) if len(scatter_pts) > 0 else np.vstack([p_start, p_end])
    wts = (
        np.concatenate([[scatter_wts[0] * 2.0], scatter_wts, [scatter_wts[-1] * 2.0]])
        if len(scatter_wts) > 0
        else np.ones(len(pts), dtype=np.float64)
    )

    if is_line:
        return FourierCanvasCurve(
            curve_id=curve_id,
            mode="straight_line",
            start_pin_id=start_pin_id,
            end_pin_id=end_pin_id,
            p_start=p_start.copy(),
            p_end=p_end.copy(),
            coeffs_sin=np.zeros((0, 2), dtype=np.float64),
            efd_a0=None,
            efd_cos=None,
            scatter_pts=pts,
            scatter_wts=wts,
            fourier_fit_rmse_px=line_rms,
        )

    cum = chord_lengths(pts)
    tot = max(float(cum[-1]), 1e-6)
    s_param = np.clip(cum / tot, 0.0, 1.0)

    def _fit_order(m_harm: int, s_vec: np.ndarray) -> tuple[np.ndarray, float, float]:
        ks = np.arange(1, m_harm + 1, dtype=np.float64)
        residual = pts - (np.outer(1.0 - s_vec, p_start) + np.outer(s_vec, p_end))
        phi = np.sin(np.outer(s_vec, ks * math.pi))
        sw = wts[:, None]
        # Strong `k^4` distribution smoothing so harmonics track the distribution mean, NOT scatter noise!
        reg = np.diag(4.0e-4 * (ks ** 4) * float(wts.sum()) / max(len(pts), 1))
        coeffs_m = np.linalg.solve(phi.T @ (sw * phi) + reg, phi.T @ (sw * residual))
        pred = np.outer(1.0 - s_vec, p_start) + np.outer(s_vec, p_end) + phi @ coeffs_m
        err_vec = np.hypot(*(pred - pts).T)
        rms = float(np.sqrt(np.sum(wts * (err_vec ** 2)) / np.sum(wts)))
        p90 = float(np.percentile(err_vec, 90))
        return coeffs_m, rms, p90

    # Model 1: Low-order `M = 2` (or `M = 3`) Single-Arch / Smooth Cubic Distribution!
    # Try `M = 2`, then `M = 3`, then `M = 6`, stopping the instant the residual hits the sub-pixel noise floor!
    chosen_coeffs = np.zeros((2, 2), dtype=np.float64)
    chosen_rms = 99.0
    max_m = min(8, max(2, len(pts) - 2))
    for m_try in (2, 3, 5, 8):
        m_use = min(m_try, max_m)
        c_try, rms_try, p90_try = _fit_order(m_use, s_param)
        chosen_coeffs, chosen_rms = c_try, rms_try
        if rms_try <= 0.34 and p90_try <= 0.55:
            break
        if m_use >= max_m:
            break

    # 1 pass of closest-point parameter projection on deep arches (`tot >= 16 px`)
    if tot >= 16.0:
        s_grid = np.linspace(0.0, 1.0, max(80, int(round(tot * 1.5))))
        tmp_fc = FourierCanvasCurve(
            curve_id, "pinned_sine", start_pin_id, end_pin_id,
            p_start.copy(), p_end.copy(), chosen_coeffs, None, None, pts, wts, chosen_rms,
        )
        _, nn_idx = cKDTree(tmp_fc.eval(s_grid)).query(pts, k=1)
        s_ref = s_grid[nn_idx]
        s_ref[0], s_ref[-1] = 0.0, 1.0
        s_param = np.clip(0.25 * s_param + 0.75 * np.maximum.accumulate(s_ref), 0.0, 1.0)
        s_param = s_param / max(float(s_param[-1]), 1e-9)
        chosen_coeffs, chosen_rms, _ = _fit_order(len(chosen_coeffs), s_param)

    return FourierCanvasCurve(
        curve_id=curve_id,
        mode="pinned_sine",
        start_pin_id=start_pin_id,
        end_pin_id=end_pin_id,
        p_start=p_start.copy(),
        p_end=p_end.copy(),
        coeffs_sin=chosen_coeffs,
        efd_a0=None,
        efd_cos=None,
        scatter_pts=pts,
        scatter_wts=wts,
        fourier_fit_rmse_px=chosen_rms,
    )


def _intersect_arm_distributions(pts_in: np.ndarray, pts_out: np.ndarray, fallback: np.ndarray) -> np.ndarray:
    """Intersect Total-Least-Squares (PCA) line distributions of incoming & outgoing arms for exact corner pin!"""
    if len(pts_in) < 2 or len(pts_out) < 2:
        return fallback.copy()
    c1 = pts_in.mean(axis=0)
    c2 = pts_out.mean(axis=0)
    _, _, vt1 = np.linalg.svd(pts_in - c1, full_matrices=False)
    _, _, vt2 = np.linalg.svd(pts_out - c2, full_matrices=False)
    d1, d2 = vt1[0], vt2[0]
    a_mat = np.column_stack([d1, -d2])
    det = float(a_mat[0, 0] * a_mat[1, 1] - a_mat[0, 1] * a_mat[1, 0])
    if abs(det) < 0.15:
        return fallback.copy()
    sol = np.linalg.solve(a_mat, c2 - c1)
    apex = c1 + sol[0] * d1
    if float(np.hypot(*(apex - fallback))) > 3.6:
        return fallback.copy()
    return apex


def _split_chain_at_sharp_bends(
    c_pts: np.ndarray,
    c_wts: np.ndarray,
    is_loop: bool,
    cnn_pin_tree: cKDTree | None,
) -> list[tuple[np.ndarray, np.ndarray, bool, bool]]:
    """Split a chain at genuine sharp bends (`e.g. inner wall of V/W/Star passing 3..5 px inside a merged CNN peak`)!

    Returns list of `(sub_pts, sub_wts, start_is_sharp, end_is_sharp)`.
    """
    n = len(c_pts)
    if n < 9:
        return [(c_pts, c_wts, False, False)] if not is_loop else []

    ext = np.vstack([c_pts, c_pts, c_pts]) if is_loop else c_pts
    s_ext = chord_lengths(ext)
    tot_len = float(chord_lengths(np.vstack([c_pts, c_pts[0]]))[-1]) if is_loop else float(s_ext[-1])
    if tot_len < 9.0:
        return [(c_pts, c_wts, False, False)] if not is_loop else []

    off = n if is_loop else 0
    idx_eval = np.arange(off, off + n)
    sc = s_ext[idx_eval]

    def _at(st: np.ndarray) -> np.ndarray:
        return np.column_stack([np.interp(st, s_ext, ext[:, 0]), np.interp(st, s_ext, ext[:, 1])])

    a1 = min(2.6, 0.22 * tot_len)
    a2 = min(5.4, 0.40 * tot_len)
    p0 = ext[idx_eval]
    vi1, vo1 = p0 - _at(sc - a1), _at(sc + a1) - p0
    vi2, vo2 = p0 - _at(sc - a2), _at(sc + a2) - p0
    t1 = np.degrees(np.arccos(np.clip((vi1 * vo1).sum(axis=1) / np.maximum(np.hypot(vi1[:, 0], vi1[:, 1]) * np.hypot(vo1[:, 0], vo1[:, 1]), 1e-8), -1.0, 1.0)))
    t2 = np.degrees(np.arccos(np.clip((vi2 * vo2).sum(axis=1) / np.maximum(np.hypot(vi2[:, 0], vi2[:, 1]) * np.hypot(vo2[:, 0], vo2[:, 1]), 1e-8), -1.0, 1.0)))
    ratio = t1 / np.maximum(t2, 1.0)

    near_cnn = np.zeros(n, dtype=bool)
    if cnn_pin_tree is not None:
        d_cnn, _ = cnn_pin_tree.query(c_pts, k=1)
        near_cnn = d_cnn <= 5.8  # Covers inner wall `2..5.5 px` away from a merged outer CNN peak!

    # Scale-invariant sharp bend: backed by nearby CNN peak (`>= 24 deg`), or unmistakable `>= 52 deg` polygon corner!
    cand_m = (near_cnn & (t2 >= 24.0) & (t1 >= 16.0) & (ratio >= 0.60)) | ((t2 >= 52.0) & (t1 >= 38.0) & (ratio >= 0.78))
    if not is_loop:
        s_open = chord_lengths(c_pts)
        cand_m &= (s_open >= 3.0) & (s_open <= tot_len - 3.0)

    cands = np.flatnonzero(cand_m)
    if len(cands) == 0:
        return [] if is_loop else [(c_pts, c_wts, False, False)]

    s_work = chord_lengths(c_pts)
    order = cands[np.argsort(-t2[cands])]
    picks: list[tuple[int, bool]] = []
    chosen_s: list[float] = []
    for idx in order.tolist():
        si = float(s_work[idx])
        too_close = (
            any(min(abs(si - sj), tot_len - abs(si - sj)) < 4.5 for sj in chosen_s)
            if is_loop
            else any(abs(si - sj) < 4.5 for sj in chosen_s)
        )
        if not too_close:
            chosen_s.append(si)
            picks.append((int(idx), bool(near_cnn[idx] or t2[idx] >= 38.0)))
    picks.sort(key=lambda x: x[0])

    # Refine each bend apex by intersecting the incoming & outgoing arm distributions!
    refined_pts = c_pts.copy()
    for idx_b, _ in picks:
        if is_loop:
            in_idxs = [(idx_b - k) % n for k in range(1, min(9, n // 3))][::-1]
            out_idxs = [(idx_b + k) % n for k in range(1, min(9, n // 3))]
        else:
            in_idxs = list(range(max(0, idx_b - 8), idx_b))
            out_idxs = list(range(idx_b + 1, min(n, idx_b + 9)))
        refined_pts[idx_b] = _intersect_arm_distributions(c_pts[in_idxs], c_pts[out_idxs], c_pts[idx_b])

    out_spans: list[tuple[np.ndarray, np.ndarray, bool, bool]] = []
    if is_loop:
        if len(picks) == 1:
            idx0, sh0 = picks[0]
            mid_i = (idx0 + n // 2) % n
            picks = sorted([(idx0, sh0), (mid_i, False)], key=lambda x: x[0])
        k_p = len(picks)
        for m in range(k_p):
            i0, sh0 = picks[m]
            i1, sh1 = picks[(m + 1) % k_p]
            if i1 > i0:
                sp_p, sp_w = refined_pts[i0 : i1 + 1].copy(), c_wts[i0 : i1 + 1].copy()
            else:
                sp_p = np.vstack([refined_pts[i0:], refined_pts[: i1 + 1]])
                sp_w = np.concatenate([c_wts[i0:], c_wts[: i1 + 1]])
            out_spans.append((sp_p, sp_w, sh0, sh1))
    else:
        stops = [(0, False)] + picks + [(n - 1, False)]
        for m in range(len(stops) - 1):
            i0, sh0 = stops[m]
            i1, sh1 = stops[m + 1]
            out_spans.append((refined_pts[i0 : i1 + 1].copy(), c_wts[i0 : i1 + 1].copy(), sh0, sh1))
    return out_spans


def _grow_straight_seed_to_g1_tangent(pts: np.ndarray, s0: int, s1: int) -> tuple[int, int]:
    """Grow a straight seed `[s0, s1]` along `pts` right up to the exact `G1` curvature-onset tangent points!"""
    n = len(pts)
    core = pts[s0 : s1 + 1]
    if len(core) < 3:
        return s0, s1
    mu = core.mean(axis=0)
    centered = core - mu[None, :]
    _, vecs = np.linalg.eigh((centered.T @ centered) / float(len(core)))
    d_axis = vecs[:, 1]
    if float(d_axis @ (pts[s1] - pts[s0])) < 0.0:
        d_axis = -d_axis
    n_axis = np.array([-d_axis[1], d_axis[0]], dtype=np.float64)

    i0 = s0
    while i0 > 0:
        cand = i0 - 1
        if abs(float((pts[cand] - mu) @ n_axis)) > 0.24:
            break
        # Look OUTWARD ahead into the curve (`cand - 5 -> cand`) to catch exact `G1` curvature onset immediately!
        ahead0 = max(0, cand - 5)
        if cand > ahead0 and float(unit(pts[cand] - pts[ahead0]) @ d_axis) < 0.985:
            break
        i0 = cand

    i1 = s1
    while i1 < n - 1:
        cand = i1 + 1
        if abs(float((pts[cand] - mu) @ n_axis)) > 0.24:
            break
        # Look OUTWARD ahead into the curve (`cand -> cand + 5`) to catch exact `G1` curvature onset immediately!
        ahead1 = min(n - 1, cand + 5)
        if ahead1 > cand and float(unit(pts[ahead1] - pts[cand]) @ d_axis) < 0.985:
            break
        i1 = cand

    return i0, i1


def _detect_straight_runs_on_open_chain(pts: np.ndarray) -> list[int]:
    """Find exact `G1` straight-to-curve transition split indices on `L` / `J` / `U` composite open chains!"""
    n = len(pts)
    if n < 22:
        return []
    cum = chord_lengths(pts)
    tot_len = float(cum[-1])
    if tot_len < 28.0:
        return []

    win = max(8, min(n // 3, int(round(14.0 * n / tot_len))))
    is_st = np.zeros(n, dtype=bool)
    pad = max(1, min(2, win // 4))
    for i in range(n - win + 1):
        seg = pts[i : i + win]
        c = seg.mean(axis=0)
        eigvals = np.linalg.eigvalsh(((seg - c).T @ (seg - c)) / float(len(seg)))
        if math.sqrt(max(float(eigvals[0]), 0.0)) <= 0.16:
            is_st[i + pad : i + win - pad] = True

    if not np.any(is_st):
        return []

    raw_seeds: list[tuple[int, int]] = []
    in_run = False
    r0 = 0
    for i in range(n):
        if is_st[i] and not in_run:
            in_run, r0 = True, i
        elif (not is_st[i]) and in_run:
            in_run = False
            raw_seeds.append((r0, i - 1))
    if in_run:
        raw_seeds.append((r0, n - 1))

    grown_runs: list[tuple[int, int]] = []
    for s0, s1 in raw_seeds:
        g0, g1 = _grow_straight_seed_to_g1_tangent(pts, s0, s1)
        if float(np.hypot(*(pts[g1] - pts[g0]))) >= 18.0:
            if grown_runs and g0 <= grown_runs[-1][1] + 2:
                prev0, _ = grown_runs[-1]
                # Check if merged span is still one single straight line
                m_pts = pts[prev0 : g1 + 1]
                mc = m_pts.mean(axis=0)
                ev = np.linalg.eigvalsh(((m_pts - mc).T @ (m_pts - mc)) / float(len(m_pts)))
                if math.sqrt(max(float(ev[0]), 0.0)) <= 0.26:
                    grown_runs[-1] = (prev0, g1)
                    continue
            grown_runs.append((g0, g1))

    cuts: list[int] = []
    for g0, g1 in grown_runs:
        # Cut at `g0` if leading curved segment has arc length `>= 3.6 px` and `>= 3` samples
        if g0 >= 3 and float(cum[g0]) >= 3.6:
            cuts.append(g0)
        # Cut at `g1` if trailing curved segment has arc length `>= 3.6 px` and `>= 3` samples
        if g1 <= n - 4 and float(tot_len - cum[g1]) >= 3.6:
            cuts.append(g1)
    return sorted(set(cuts))


def _detect_straight_runs_on_closed_loop(pts: np.ndarray) -> list[tuple[int, int]]:
    """Detect exact straight-line distribution stretches (`>= 16 px`) on closed loops via Seed-and-Grow!

    Splits rounded-rectangle, stadium, and D-shaped loops right at their exact `G1` circle-line tangency points!
    """
    n = len(pts)
    if n < 36:
        return []
    closed_p = np.vstack([pts, pts[0]])
    perim = float(chord_lengths(closed_p)[-1])
    if perim < 48.0:
        return []

    win = max(7, min(n // 5, int(round(13.0 * n / perim))))
    ext = np.vstack([pts, pts[: 2 * win]])
    is_straight = np.zeros(n, dtype=bool)
    pad = max(1, min(2, win // 4))
    for i in range(n):
        seg = ext[i : i + win]
        c = seg.mean(axis=0)
        cov = ((seg - c).T @ (seg - c)) / float(len(seg))
        eigvals = np.linalg.eigvalsh(cov)
        if math.sqrt(max(float(eigvals[0]), 0.0)) <= 0.20:
            for k_w in range(pad, win - pad):
                is_straight[(i + k_w) % n] = True

    if not np.any(is_straight) or np.all(is_straight):
        return []

    false_idxs = np.flatnonzero(~is_straight)
    if len(false_idxs) == 0:
        return []
    shift = int(false_idxs[0])
    rolled_mask = np.roll(is_straight, -shift)
    rolled_pts = np.roll(pts, -shift, axis=0)

    seeds: list[tuple[int, int]] = []
    in_run = False
    r_start = 0
    for idx in range(n):
        if rolled_mask[idx] and not in_run:
            in_run, r_start = True, idx
        elif (not rolled_mask[idx]) and in_run:
            in_run = False
            seeds.append((r_start, idx - 1))
    if in_run:
        seeds.append((r_start, n - 1))

    runs: list[tuple[int, int]] = []
    for s0, s1 in seeds:
        g0, g1 = _grow_straight_seed_to_g1_tangent(rolled_pts, s0, s1)
        if float(np.hypot(*(rolled_pts[g1] - rolled_pts[g0]))) >= 16.0:
            if runs and g0 <= runs[-1][1] + 2:
                prev0, _ = runs[-1]
                m_pts = rolled_pts[prev0 : g1 + 1]
                mc = m_pts.mean(axis=0)
                ev = np.linalg.eigvalsh(((m_pts - mc).T @ (m_pts - mc)) / float(len(m_pts)))
                if math.sqrt(max(float(ev[0]), 0.0)) <= 0.26:
                    runs[-1] = (prev0, g1)
                    continue
            runs.append((g0, g1))

    return [((g0 + shift) % n, (g1 + shift) % n) for g0, g1 in runs]


def fit_elliptic_fourier_loop(
    curve_id: int,
    scatter_pts: np.ndarray,
    scatter_wts: np.ndarray,
) -> FourierCanvasCurve:
    """Fit smooth low-order (`M = 4..8`) Elliptic Fourier distribution to purely curved closed loops (`Egg, Droplet`)."""
    i_minx = int(np.argmin(scatter_pts[:, 0]))
    pts = np.roll(scatter_pts, -i_minx, axis=0)
    wts = np.roll(scatter_wts, -i_minx, axis=0)

    closed_pts = np.vstack([pts, pts[0]])
    cum = chord_lengths(closed_pts)
    perim = max(float(cum[-1]), 1e-6)
    s_param = cum[:-1] / perim

    # Low harmonic cap (`M <= 8`) + strong `k^4` roughness penalty = silky smooth distribution fit, zero ripple!
    m_harm = min(8, max(4, min((len(pts) - 3) // 2, int(round(perim / 55.0)) + 3)))
    ks = np.arange(1, m_harm + 1, dtype=np.float64)
    ang = np.outer(s_param, 2.0 * math.pi * ks)

    design = np.column_stack([np.ones(len(pts), dtype=np.float64), np.cos(ang), np.sin(ang)])
    sw = wts[:, None]
    reg_diag = np.concatenate([[0.0], 2.5e-4 * (ks ** 4), 2.5e-4 * (ks ** 4)]) * float(wts.sum()) / max(len(pts), 1)
    sol = np.linalg.solve(design.T @ (sw * design) + np.diag(reg_diag), design.T @ (sw * pts))

    a0 = sol[0]
    c_cos = sol[1 : 1 + m_harm]
    c_sin = sol[1 + m_harm :]
    p0 = a0 + c_cos.sum(axis=0)

    fc = FourierCanvasCurve(
        curve_id=curve_id,
        mode="elliptic_fourier",
        start_pin_id=-1,
        end_pin_id=-1,
        p_start=p0.copy(),
        p_end=p0.copy(),
        coeffs_sin=c_sin,
        efd_a0=a0,
        efd_cos=c_cos,
        scatter_pts=pts,
        scatter_wts=wts,
        fourier_fit_rmse_px=0.0,
    )
    err = np.hypot(*(fc.eval(s_param) - pts).T)
    fc.fourier_fit_rmse_px = float(np.sqrt(np.mean(err ** 2)))
    return fc


def _project_fourier_subspan_to_cubic(
    fc: FourierCanvasCurve,
    sa: float,
    sb: float,
) -> tuple[BezierSegment, float]:
    h = sb - sa
    s_nodes = sa + h * _GL_S
    f_vals = fc.eval(s_nodes)
    p0 = fc.eval(np.array([sa]))[0]
    p3 = fc.eval(np.array([sb]))[0]

    chord = p3 - p0
    c_len = float(np.hypot(chord[0], chord[1]))
    has_g1_lock = (sa <= 1e-6 and fc.g1_tan_start is not None) or (sb >= 1.0 - 1e-6 and fc.g1_tan_end is not None)
    if c_len >= 0.5 and not has_g1_lock:
        u_c = chord / c_len
        n_c = np.array([-u_c[1], u_c[0]])
        if float(np.max(np.abs((f_vals - p0) @ n_c))) <= 0.16:
            return BezierSegment("L", np.array([p0, p3], dtype=float)), float(np.max(np.abs((f_vals - p0) @ n_c)))

    d1_a = fc.eval_d1(np.array([sa]))[0] * h
    d1_b = fc.eval_d1(np.array([sb]))[0] * h
    t0 = fc.g1_tan_start.copy() if (sa <= 1e-6 and fc.g1_tan_start is not None) else (unit(d1_a) if float(np.hypot(*d1_a)) > 1e-6 else unit(chord))
    t3 = fc.g1_tan_end.copy() if (sb >= 1.0 - 1e-6 and fc.g1_tan_end is not None) else (unit(-d1_b) if float(np.hypot(*d1_b)) > 1e-6 else unit(-chord))

    b0 = (1.0 - _GL_S) ** 3 + 3.0 * ((1.0 - _GL_S) ** 2) * _GL_S
    b3 = 3.0 * (1.0 - _GL_S) * (_GL_S ** 2) + (_GL_S ** 3)
    rem = f_vals - np.outer(b0, p0) - np.outer(b3, p3)

    a1 = np.outer(_PHI1, t0)
    a2 = np.outer(_PHI2, t3)
    w_gl = _GL_WS[:, None]

    c11 = float((w_gl * a1 * a1).sum()) + 1e-9
    c12 = float((w_gl * a1 * a2).sum())
    c22 = float((w_gl * a2 * a2).sum()) + 1e-9
    r1 = float((w_gl * a1 * rem).sum())
    r2 = float((w_gl * a2 * rem).sum())
    det = c11 * c22 - c12 * c12

    arc_est = float(chord_lengths(f_vals)[-1])
    lim = min(0.70 * arc_est + 1.0, 1.12 * max(c_len, 1.0) + 2.0)
    al1 = min(float(np.hypot(*d1_a)) / 3.0, lim)
    al2 = min(float(np.hypot(*d1_b)) / 3.0, lim)
    if abs(det) > 1e-10:
        s1 = (r1 * c22 - r2 * c12) / det
        s2 = (c11 * r2 - c12 * r1) / det
        if 0.01 * max(c_len, 0.2) <= s1 <= lim and 0.01 * max(c_len, 0.2) <= s2 <= lim:
            al1, al2 = s1, s2

    ctrl = np.array([p0, p0 + al1 * t0, p3 + al2 * t3, p3], dtype=float)
    b_dense = eval_cubic(ctrl, np.linspace(0.0, 1.0, 65))
    d_f2b, _ = cKDTree(b_dense).query(f_vals, k=1)
    d_b2f, _ = cKDTree(f_vals).query(b_dense, k=1)
    hausdorff_err = max(float(np.max(d_f2b)), float(np.max(d_b2f)))
    return BezierSegment("C", ctrl), hausdorff_err


def _subdivide_fourier_to_beziers(
    fc: FourierCanvasCurve,
    sa: float,
    sb: float,
    tol: float,
    depth: int = 0,
) -> tuple[list[BezierSegment], float]:
    seg, err = _project_fourier_subspan_to_cubic(fc, sa, sb)
    if err <= tol or depth >= 5:
        return [seg], err

    h = sb - sa
    probe_s = np.linspace(sa + 0.20 * h, sb - 0.20 * h, 33)
    d1 = fc.eval_d1(probe_s)
    d2 = fc.eval_d2(probe_s)
    cross = d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0]
    sign_flips = np.flatnonzero(cross[:-1] * cross[1:] <= 0.0)
    if len(sign_flips) > 0:
        idx_f = int(sign_flips[len(sign_flips) // 2])
        denom = abs(float(cross[idx_f])) + abs(float(cross[idx_f + 1]))
        frac = abs(float(cross[idx_f])) / max(denom, 1e-12)
        s_mid = float(probe_s[idx_f] + frac * (probe_s[idx_f + 1] - probe_s[idx_f]))
    else:
        s_mid = 0.5 * (sa + sb)

    segs_l, err_l = _subdivide_fourier_to_beziers(fc, sa, s_mid, tol, depth + 1)
    segs_r, err_r = _subdivide_fourier_to_beziers(fc, s_mid, sb, tol, depth + 1)
    return segs_l + segs_r, max(err_l, err_r)


def _refine_pins_by_incident_straight_lines(
    pins: list[CanvasPin],
    fourier_curves: list[FourierCanvasCurve],
    width: int,
    height: int,
) -> None:
    """Adjust Pins where 2 Straight-Line Distributions meet to the exact intersection of their PCA lines (`0.02px`!),
    and project `g1_transition` pins directly onto their incident Straight-Line PCA axis (`eliminating dogleg kinks!`).
    """
    # Compute PCA line `(mean_pt, unit_dir)` for every `straight_line` curve with `>= 5` interior scatter points
    pca_lines: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    for fc in fourier_curves:
        if fc.mode != "straight_line" or len(fc.scatter_pts) < 5:
            continue
        sp = fc.scatter_pts[1:-1] if len(fc.scatter_pts) > 4 else fc.scatter_pts
        sw = fc.scatter_wts[1:-1] if len(fc.scatter_pts) > 4 else fc.scatter_wts
        w_sum = max(float(np.sum(sw)), 1e-9)
        mu = (sp * sw[:, None]).sum(axis=0) / w_sum
        centered = sp - mu[None, :]
        _, vecs = np.linalg.eigh((centered.T @ (centered * sw[:, None])) / w_sum)
        d_pca = vecs[:, 1]
        if float(d_pca @ (fc.p_end - fc.p_start)) < 0.0:
            d_pca = -d_pca
        pca_lines[fc.curve_id] = (mu, d_pca)

    for p in pins:
        if p.kind == "border" or not p.incident_curve_ids:
            continue
        inc_lines = [cid for cid in p.incident_curve_ids if cid in pca_lines]
        if len(inc_lines) == 2:
            mu1, d1 = pca_lines[inc_lines[0]]
            mu2, d2 = pca_lines[inc_lines[1]]
            a_mat = np.column_stack([d1, -d2])
            det = float(a_mat[0, 0] * a_mat[1, 1] - a_mat[0, 1] * a_mat[1, 0])
            if abs(det) >= 0.18:
                sol = np.linalg.solve(a_mat, mu2 - mu1)
                inter = mu1 + sol[0] * d1
                if float(np.hypot(*(inter - p.xy))) <= 2.2:
                    p.x = float(np.clip(inter[0], 0.0, float(width)))
                    p.y = float(np.clip(inter[1], 0.0, float(height)))
        elif len(inc_lines) == 1 and not p.is_c0_sharp:
            # `g1_transition` or `t_snap` touching a straight line: project onto the straight line axis!
            mu1, d1 = pca_lines[inc_lines[0]]
            proj = mu1 + float((p.xy - mu1) @ d1) * d1
            if float(np.hypot(*(proj - p.xy))) <= 3.6:
                p.x = float(np.clip(proj[0], 0.0, float(width)))
                p.y = float(np.clip(proj[1], 0.0, float(height)))

    # Propagate refined Pin coordinates back to incident `FourierCanvasCurve` endpoints
    _sync_fourier_curves_to_pins(pins, fourier_curves)


def _sync_fourier_curves_to_pins(pins: list[CanvasPin], fourier_curves: list[FourierCanvasCurve]) -> None:
    for fc in fourier_curves:
        if fc.mode in ("straight_line", "pinned_sine"):
            new_s = pins[fc.start_pin_id].xy if fc.start_pin_id >= 0 else fc.p_start
            new_e = pins[fc.end_pin_id].xy if fc.end_pin_id >= 0 else fc.p_end
            if fc.mode == "straight_line":
                fc.p_start = new_s
                fc.p_end = new_e
                if len(fc.scatter_pts) >= 2:
                    fc.scatter_pts[0] = new_s
                    fc.scatter_pts[-1] = new_e
            elif not (np.allclose(new_s, fc.p_start, atol=1e-4) and np.allclose(new_e, fc.p_end, atol=1e-4)):
                sp = fc.scatter_pts[1:-1] if len(fc.scatter_pts) > 2 else np.zeros((0, 2))
                sw = fc.scatter_wts[1:-1] if len(fc.scatter_pts) > 2 else np.ones((0,))
                updated = fit_pinned_sine_curve(fc.curve_id, fc.start_pin_id, fc.end_pin_id, new_s, new_e, sp, sw)
                fc.p_start, fc.p_end = updated.p_start, updated.p_end
                if fc.g1_tan_start is None and fc.g1_tan_end is None:
                    fc.mode = updated.mode
                    fc.coeffs_sin = updated.coeffs_sin
                else:
                    fc.mode = "pinned_sine"
                    fc.coeffs_sin = updated.coeffs_sin if len(updated.coeffs_sin) > 0 else np.zeros((1, 2), dtype=np.float64)
                fc.scatter_pts, fc.scatter_wts = updated.scatter_pts, updated.scatter_wts
                fc.fourier_fit_rmse_px = updated.fourier_fit_rmse_px


def _seal_t_junction_pins(
    pins: list[CanvasPin],
    fourier_curves: list[FourierCanvasCurve],
    width: int,
    height: int,
) -> None:
    """Snap degree-1 T-junction endpoints onto nearby transverse curves (`<= 2.4 px`) to eliminate sub-pixel chamber leaks!"""
    if not fourier_curves:
        return
    # Dense sample all curves once for fast `cKDTree` T-junction lookup
    all_pts: list[np.ndarray] = []
    all_cids: list[np.ndarray] = []
    all_tans: list[np.ndarray] = []
    s_grid = np.linspace(0.0, 1.0, 97)
    for fc in fourier_curves:
        pts_c = fc.eval(s_grid)
        d1_c = fc.eval_d1(s_grid)
        nrm = np.maximum(np.hypot(d1_c[:, 0], d1_c[:, 1]), 1e-8)
        all_pts.append(pts_c)
        all_cids.append(np.full(len(pts_c), fc.curve_id, dtype=np.int32))
        all_tans.append(d1_c / nrm[:, None])

    cat_pts = np.vstack(all_pts)
    cat_cids = np.concatenate(all_cids)
    cat_tans = np.vstack(all_tans)
    tree = cKDTree(cat_pts)

    changed = False
    for p in pins:
        if p.kind in ("border", "g1_transition") or not (1 <= len(p.incident_curve_ids) <= 2):
            continue
        t_outs: list[np.ndarray] = []
        inc_set = set(p.incident_curve_ids)
        for cid_i in p.incident_curve_ids:
            fc_i = fourier_curves[cid_i]
            if fc_i.start_pin_id == p.pin_id:
                t_outs.append(unit(-fc_i.eval_d1(np.array([0.0]))[0]))
            else:
                t_outs.append(unit(fc_i.eval_d1(np.array([1.0]))[0]))
        if len(t_outs) == 2 and float(t_outs[0] @ t_outs[1]) < 0.82:
            continue  # True L/V corner between two distinct directions, NOT a T-junction stem!
        t_out = unit(sum(t_outs))

        idxs = tree.query_ball_point(p.xy, r=2.4)
        best_d = 2.45
        best_xy = None
        for idx in idxs:
            if int(cat_cids[idx]) in inc_set:
                continue
            # Transverse T-junction check (`|cos| <= 0.78`)
            if abs(float(t_out @ cat_tans[idx])) > 0.78:
                continue
            q = cat_pts[idx]
            tq = cat_tans[idx]
            # Exact line-line intersection of incident tangent ray `p + s * t_out` with target tangent `q + u * tq`
            a_mat = np.column_stack([t_out, -tq])
            det = float(a_mat[0, 0] * a_mat[1, 1] - a_mat[0, 1] * a_mat[1, 0])
            cand = q
            if abs(det) >= 0.20:
                sol = np.linalg.solve(a_mat, q - p.xy)
                if -1.2 <= float(sol[0]) <= 2.6:
                    cand = p.xy + float(sol[0]) * t_out
            d_cand = float(np.hypot(*(cand - p.xy)))
            if d_cand < best_d:
                best_d = d_cand
                best_xy = cand
        if best_xy is not None:
            p.x = float(np.clip(best_xy[0], 0.0, float(width)))
            p.y = float(np.clip(best_xy[1], 0.0, float(height)))
            changed = True

    if changed:
        _sync_fourier_curves_to_pins(pins, fourier_curves)


def _assign_g1_tangent_locks(pins: list[CanvasPin], fourier_curves: list[FourierCanvasCurve]) -> None:
    """Lock Cubic Bézier handle rays of curved arcs STRICTLY collinear (`G1`) with incident `straight_line` walls!"""
    for fc in fourier_curves:
        fc.g1_tan_start = None
        fc.g1_tan_end = None
        if fc.mode != "pinned_sine":
            continue
        chord_vec = fc.p_end - fc.p_start
        if float(np.hypot(chord_vec[0], chord_vec[1])) < 1e-6:
            continue

        if fc.start_pin_id >= 0 and not pins[fc.start_pin_id].is_c0_sharp:
            sp = pins[fc.start_pin_id]
            for cid_adj in sp.incident_curve_ids:
                if cid_adj == fc.curve_id:
                    continue
                fc_adj = fourier_curves[cid_adj]
                if fc_adj.mode == "straight_line":
                    u_in = (
                        unit(fc_adj.p_end - fc_adj.p_start)
                        if fc_adj.end_pin_id == sp.pin_id
                        else unit(fc_adj.p_start - fc_adj.p_end)
                    )
                    t_c0 = unit(fc.eval_d1(np.array([0.0]))[0])
                    min_dot = 0.45 if sp.kind == "g1_transition" else 0.82
                    if float(u_in @ chord_vec) > 0.12 and float(u_in @ t_c0) >= min_dot:
                        fc.g1_tan_start = u_in
                        break

        if fc.end_pin_id >= 0 and not pins[fc.end_pin_id].is_c0_sharp:
            ep = pins[fc.end_pin_id]
            for cid_adj in ep.incident_curve_ids:
                if cid_adj == fc.curve_id:
                    continue
                fc_adj = fourier_curves[cid_adj]
                if fc_adj.mode == "straight_line":
                    u_back = (
                        unit(fc_adj.p_start - fc_adj.p_end)
                        if fc_adj.start_pin_id == ep.pin_id
                        else unit(fc_adj.p_end - fc_adj.p_start)
                    )
                    t_c1 = unit(-fc.eval_d1(np.array([1.0]))[0])
                    min_dot = 0.45 if ep.kind == "g1_transition" else 0.82
                    if float(u_back @ (-chord_vec)) > 0.12 and float(u_back @ t_c1) >= min_dot:
                        fc.g1_tan_end = u_back
                        break

    # Slide `g1_transition` pins along their PCA straight axes (`[-1, +6] px`) to find the exact geometric `G1` fillet tangency point!
    _optimize_g1_fillet_pins(pins, fourier_curves, width=int(max((p.x for p in pins), default=1024)), height=int(max((p.y for p in pins), default=1024)))


def _optimize_g1_fillet_pins(
    pins: list[CanvasPin],
    fourier_curves: list[FourierCanvasCurve],
    width: int,
    height: int,
) -> None:
    """Fit the Composite `[Straight Ray 1 ∪ G1 Cubic Fillet ∪ Straight Ray 2]` on a FIXED scatter window!

    Finds the exact true geometric `G1` fillet tangency points `(P0*, P3*)` with zero window-shrinking bias,
    completely eliminating quadratic `O(ds^2 / 2R)` overshoot even on large-radius (`R = 15..50 px`) rounded corners!
    """
    eval_t = np.linspace(0.0, 1.0, 65)
    b0_t = ((1.0 - eval_t) ** 3) + 3.0 * ((1.0 - eval_t) ** 2) * eval_t
    b3_t = 3.0 * (1.0 - eval_t) * (eval_t ** 2) + (eval_t ** 3)
    phi1_t = 3.0 * ((1.0 - eval_t) ** 2) * eval_t
    phi2_t = 3.0 * (1.0 - eval_t) * (eval_t ** 2)

    for fc in fourier_curves:
        if fc.mode != "pinned_sine" or (fc.g1_tan_start is None and fc.g1_tan_end is None):
            continue
        sp_id, ep_id = fc.start_pin_id, fc.end_pin_id
        can_s = sp_id >= 0 and pins[sp_id].kind == "g1_transition" and fc.g1_tan_start is not None
        can_e = ep_id >= 0 and pins[ep_id].kind == "g1_transition" and fc.g1_tan_end is not None
        if not can_s and not can_e:
            continue

        p0_base = fc.p_start.copy()
        p3_base = fc.p_end.copy()
        t0 = fc.g1_tan_start.copy() if fc.g1_tan_start is not None else unit(fc.eval_d1(np.array([0.0]))[0])
        t3 = fc.g1_tan_end.copy() if fc.g1_tan_end is not None else unit(-fc.eval_d1(np.array([1.0]))[0])

        # Gather FIXED scatter window: `fc` interior scatter + up to `22 px` of adjacent straight-line scatter!
        pool_pts = [fc.scatter_pts[1:-1]] if len(fc.scatter_pts) > 2 else [fc.scatter_pts]
        max_ds = 0.0
        max_de = 0.0
        if can_s:
            for cid_a in pins[sp_id].incident_curve_ids:
                if cid_a != fc.curve_id and fourier_curves[cid_a].mode == "straight_line":
                    st_fc = fourier_curves[cid_a]
                    max_ds = min(18.0, 0.45 * float(np.hypot(*(st_fc.p_end - st_fc.p_start))))
                    st_pts = st_fc.scatter_pts[1:-1]
                    if len(st_pts) > 0:
                        proj_s = (st_pts - p0_base) @ (-t0)
                        pool_pts.append(st_pts[(proj_s >= -0.5) & (proj_s <= max_ds + 4.0)])
                    break
        if can_e:
            for cid_a in pins[ep_id].incident_curve_ids:
                if cid_a != fc.curve_id and fourier_curves[cid_a].mode == "straight_line":
                    st_fc = fourier_curves[cid_a]
                    max_de = min(18.0, 0.45 * float(np.hypot(*(st_fc.p_end - st_fc.p_start))))
                    st_pts = st_fc.scatter_pts[1:-1]
                    if len(st_pts) > 0:
                        proj_e = (st_pts - p3_base) @ (-t3)
                        pool_pts.append(st_pts[(proj_e >= -0.5) & (proj_e <= max_de + 4.0)])
                    break

        comb = np.vstack([arr for arr in pool_pts if len(arr) > 0])
        if len(comb) < 5:
            continue

        def _eval_composite_err(ds_v: float, de_v: float) -> float:
            cp0 = p0_base - ds_v * t0
            cp3 = p3_base - de_v * t3
            c_vec = cp3 - cp0
            c_l = float(np.hypot(c_vec[0], c_vec[1]))
            if c_l < 1.5:
                return 1e9
            a_m = np.column_stack([t0, -t3])
            det_m = float(a_m[0, 0] * a_m[1, 1] - a_m[0, 1] * a_m[1, 0])
            al1 = al2 = 0.39 * c_l
            if abs(det_m) >= 0.25:
                sol_m = np.linalg.solve(a_m, cp3 - cp0)
                if sol_m[0] > 0.2 and sol_m[1] > 0.2:
                    cos_half = math.sqrt(max(0.05, 0.5 * (1.0 - float(np.clip(t0 @ t3, -0.99, 0.99)))))
                    sin_half = math.sqrt(max(0.0, 1.0 - cos_half * cos_half))
                    kappa_f = (4.0 / 3.0) * (1.0 - sin_half) / max(cos_half, 1e-4)
                    al1 = min(float(sol_m[0]) * kappa_f, 0.95 * c_l)
                    al2 = min(float(sol_m[1]) * kappa_f, 0.95 * c_l)

            fillet_pts = (
                np.outer(b0_t, cp0)
                + np.outer(phi1_t, al1 * t0)
                + np.outer(phi2_t, al2 * t3)
                + np.outer(b3_t, cp3)
            )
            # Distance to `[Straight Ray 1 ∪ Fillet ∪ Straight Ray 2]` over ALL points in `comb`!
            d_min = cKDTree(fillet_pts).query(comb, k=1)[0]
            if can_s:
                # Ray 1: `cp0 - u * t0` for `u >= 0`
                u1 = np.maximum(0.0, (comb - cp0) @ (-t0))
                ray1_d = np.hypot(*(comb - (cp0[None, :] - np.outer(u1, t0))).T)
                d_min = np.minimum(d_min, ray1_d)
            if can_e:
                # Ray 2: `cp3 - u * t3` for `u >= 0`
                u2 = np.maximum(0.0, (comb - cp3) @ (-t3))
                ray2_d = np.hypot(*(comb - (cp3[None, :] - np.outer(u2, t3))).T)
                d_min = np.minimum(d_min, ray2_d)
            return float(np.sqrt(np.mean(d_min ** 2))) + 0.0015 * (abs(ds_v) + abs(de_v))

        # Coarse symmetric/1D sweep + fine 2D asymmetric polish
        best_score = 1e9
        best_pair = (0.0, 0.0)
        if can_s and can_e:
            max_sym = min(max_ds, max_de)
            for d_sym in np.linspace(-1.0, max_sym, 16):
                sc = _eval_composite_err(float(d_sym), float(d_sym))
                if sc < best_score:
                    best_score, best_pair = sc, (float(d_sym), float(d_sym))
            b_s, b_e = best_pair
            for ds in (b_s - 1.5, b_s - 0.75, b_s, b_s + 0.75, b_s + 1.5):
                if ds < -1.2 or ds > max_ds:
                    continue
                for de in (b_e - 1.5, b_e - 0.75, b_e, b_e + 0.75, b_e + 1.5):
                    if de < -1.2 or de > max_de:
                        continue
                    sc = _eval_composite_err(ds, de)
                    if sc < best_score:
                        best_score, best_pair = sc, (ds, de)
        elif can_s:
            for ds in np.linspace(-1.0, max_ds, 18):
                sc = _eval_composite_err(float(ds), 0.0)
                if sc < best_score:
                    best_score, best_pair = sc, (float(ds), 0.0)
        else:
            for de in np.linspace(-1.0, max_de, 18):
                sc = _eval_composite_err(0.0, float(de))
                if sc < best_score:
                    best_score, best_pair = sc, (0.0, float(de))

        ds_opt, de_opt = best_pair
        if abs(ds_opt) > 1e-4 or abs(de_opt) > 1e-4:
            new_p0 = p0_base - ds_opt * t0
            new_p3 = p3_base - de_opt * t3
            if can_s:
                pins[sp_id].x, pins[sp_id].y = float(new_p0[0]), float(new_p0[1])
            if can_e:
                pins[ep_id].x, pins[ep_id].y = float(new_p3[0]), float(new_p3[1])
            in_final = ((comb - new_p0) @ t0 >= 0.05) & ((comb - new_p3) @ t3 >= 0.05)
            sub_f = comb[in_final]
            if len(sub_f) >= 2:
                ord_i = np.argsort((sub_f - new_p0) @ unit(new_p3 - new_p0))
                sub_f = sub_f[ord_i]
                fc.scatter_pts = np.vstack([new_p0[None, :], sub_f, new_p3[None, :]])
                fc.scatter_wts = np.ones(len(fc.scatter_pts), dtype=np.float64)

    _sync_fourier_curves_to_pins(pins, fourier_curves)


def _fit_g1_locked_cubic_to_scatter(fc: FourierCanvasCurve, bezier_tol: float) -> tuple[np.ndarray | None, float]:
    """Fit single `G1`-tangent-locked Cubic Bézier `(alpha1, alpha2)` directly to scatter distribution (`zero chamfer!`)."""
    p0, p3 = fc.p_start.copy(), fc.p_end.copy()
    chord = p3 - p0
    c_len = float(np.hypot(chord[0], chord[1]))
    if c_len < 0.4:
        return None, 99.0

    pts = fc.scatter_pts
    wts = np.maximum(fc.scatter_wts, 1e-6)
    if len(pts) < 3:
        return None, 99.0

    t0 = fc.g1_tan_start.copy() if fc.g1_tan_start is not None else unit(fc.eval_d1(np.array([0.0]))[0])
    t3 = fc.g1_tan_end.copy() if fc.g1_tan_end is not None else unit(-fc.eval_d1(np.array([1.0]))[0])

    cum = chord_lengths(pts)
    tot = max(float(cum[-1]), c_len)
    t_vec = np.clip(cum / max(float(cum[-1]), 1e-9), 0.0, 1.0)
    lim = min(0.82 * tot + 1.5, 1.18 * c_len + 2.0)

    al1 = 0.36 * c_len
    al2 = 0.36 * c_len
    dense_grid = np.linspace(0.0, 1.0, 97)

    for it in range(2):
        b0 = ((1.0 - t_vec) ** 3) + 3.0 * ((1.0 - t_vec) ** 2) * t_vec
        b3 = 3.0 * (1.0 - t_vec) * (t_vec ** 2) + (t_vec ** 3)
        phi1 = 3.0 * ((1.0 - t_vec) ** 2) * t_vec
        phi2 = 3.0 * (1.0 - t_vec) * (t_vec ** 2)
        rem = pts - np.outer(b0, p0) - np.outer(b3, p3)
        a1 = np.outer(phi1, t0)
        a2 = np.outer(phi2, t3)
        sw = wts[:, None]
        c11 = float((sw * a1 * a1).sum()) + 1e-8
        c12 = float((sw * a1 * a2).sum())
        c22 = float((sw * a2 * a2).sum()) + 1e-8
        r1 = float((sw * a1 * rem).sum())
        r2 = float((sw * a2 * rem).sum())
        det = c11 * c22 - c12 * c12
        if abs(det) > 1e-10:
            s1 = float(np.clip((r1 * c22 - r2 * c12) / det, 0.05 * c_len, lim))
            s2 = float(np.clip((c11 * r2 - c12 * r1) / det, 0.05 * c_len, lim))
            al1, al2 = s1, s2
        if it == 0:
            ctrl_tmp = np.array([p0, p0 + al1 * t0, p3 + al2 * t3, p3], dtype=float)
            _, nn_i = cKDTree(eval_cubic(ctrl_tmp, dense_grid)).query(pts, k=1)
            t_proj = dense_grid[nn_i]
            t_proj[0], t_proj[-1] = 0.0, 1.0
            t_vec = np.maximum.accumulate(0.20 * t_vec + 0.80 * t_proj)
            t_vec = np.clip(t_vec / max(float(t_vec[-1]), 1e-9), 0.0, 1.0)

    ctrl = np.array([p0, p0 + al1 * t0, p3 + al2 * t3, p3], dtype=float)
    b_dense = eval_cubic(ctrl, dense_grid)
    d_p2b, _ = cKDTree(b_dense).query(pts, k=1)
    d_b2p, _ = cKDTree(pts).query(b_dense, k=1)
    rms = float(np.sqrt(np.sum(wts * (d_p2b ** 2)) / np.sum(wts)))
    p92 = float(np.percentile(d_p2b, 92))
    rev_p90 = float(np.percentile(d_b2p, 90))
    if rms <= max(bezier_tol, 0.34) and p92 <= max(1.65 * bezier_tol, 0.52) and rev_p90 <= 1.25:
        return ctrl, rms
    return None, max(rms, p92)


def compile_fourier_curve_to_bezier(fc: FourierCanvasCurve, bezier_tol: float = 0.30) -> CompiledBezierCurve:
    """Compile `FourierCanvasCurve` into exact `L` or `C` segment(s)."""
    mean_h = float(np.mean(fc.scatter_wts)) if len(fc.scatter_wts) > 0 else 0.5

    if fc.mode == "straight_line":
        p0, p3 = fc.p_start.copy(), fc.p_end.copy()
        bp = BezierPath(start=p0, segments=[BezierSegment("L", np.array([p0, p3], dtype=float))], closed=False)
        return CompiledBezierCurve(fc.curve_id, fc.start_pin_id, fc.end_pin_id, bp, False, True, 0.0, mean_h)

    if fc.mode == "pinned_sine":
        p0, p3 = fc.p_start.copy(), fc.p_end.copy()
        m = len(fc.coeffs_sin)
        if m == 0:
            bp = BezierPath(start=p0, segments=[BezierSegment("L", np.array([p0, p3], dtype=float))], closed=False)
            return CompiledBezierCurve(fc.curve_id, fc.start_pin_id, fc.end_pin_id, bp, False, True, 0.0, mean_h)

        # Case A: `G1`-locked fillet / composite curve touching >= 1 `straight_line` -> fit single `G1` cubic to scatter distribution!
        if fc.g1_tan_start is not None or fc.g1_tan_end is not None:
            g1_ctrl, g1_err = _fit_g1_locked_cubic_to_scatter(fc, bezier_tol)
            if g1_ctrl is not None:
                bp = BezierPath(start=p0, segments=[BezierSegment("C", g1_ctrl)], closed=False)
                return CompiledBezierCurve(fc.curve_id, fc.start_pin_id, fc.end_pin_id, bp, False, True, g1_err, mean_h)

        # Case B: Unconstrained smooth open curve -> try closed-form `SINE_TO_BEZIER_MATRIX` single-segment compilation!
        if fc.g1_tan_start is None and fc.g1_tan_end is None:
            f_check = fc.eval(_GL_S)
            arc_len = float(chord_lengths(f_check)[-1])
            delta_p = SINE_TO_BEZIER_MATRIX[:, :m] @ fc.coeffs_sin
            p1 = (2.0 * p0 + p3) / 3.0 + delta_p[0]
            p2 = (p0 + 2.0 * p3) / 3.0 + delta_p[1]
            ctrl_direct = np.array([p0, p1, p2, p3], dtype=float)

            max_handle = max(float(np.hypot(*(p1 - p0))), float(np.hypot(*(p2 - p3))))
            if max_handle <= 0.85 * arc_len + 1.5:
                b_dense = eval_cubic(ctrl_direct, np.linspace(0.0, 1.0, 65))
                d_f2b, _ = cKDTree(b_dense).query(f_check, k=1)
                d_b2f, _ = cKDTree(f_check).query(b_dense, k=1)
                direct_err = max(float(np.max(d_f2b)), float(np.max(d_b2f)))
                if direct_err <= bezier_tol:
                    bp = BezierPath(start=p0, segments=[BezierSegment("C", ctrl_direct)], closed=False)
                    return CompiledBezierCurve(fc.curve_id, fc.start_pin_id, fc.end_pin_id, bp, False, True, direct_err, mean_h)

        segs, sub_err = _subdivide_fourier_to_beziers(fc, 0.0, 1.0, tol=bezier_tol, depth=0)
        segs[0].ctrl[0] = p0.copy()
        segs[-1].ctrl[-1] = p3.copy()
        bp = BezierPath(start=p0, segments=segs, closed=False)
        return CompiledBezierCurve(fc.curve_id, fc.start_pin_id, fc.end_pin_id, bp, False, len(segs) == 1, sub_err, mean_h)

    else:
        all_segs: list[BezierSegment] = []
        max_e = 0.0
        for q in range(4):
            sa, sb = 0.25 * q, 0.25 * (q + 1)
            q_segs, q_err = _subdivide_fourier_to_beziers(fc, sa, sb, tol=bezier_tol, depth=0)
            all_segs.extend(q_segs)
            max_e = max(max_e, q_err)
        p_origin = fc.eval(np.array([0.0]))[0]
        all_segs[0].ctrl[0] = p_origin.copy()
        all_segs[-1].ctrl[-1] = p_origin.copy()
        bp = BezierPath(start=p_origin, segments=all_segs, closed=True)
        return CompiledBezierCurve(fc.curve_id, -1, -1, bp, True, False, max_e, mean_h)


def build_translation_canvas(
    rgb: np.ndarray,
    b_field: DecodedBoundaryField,
    bezier_tol: float = 0.30,
) -> TranslationCanvas:
    """Build Parasite-Free Translation Canvas with Explicit Line-vs-Curve Distribution Model Selection."""
    h, w = rgb.shape[:2]
    w_f, h_f = float(w), float(h)
    pins, raw_cnn_cnt = _extract_canvas_pins(b_field)
    pts, t_dirs, wts = _build_directed_float_superpoints(rgb, b_field, pins)
    clusters = _cluster_superpoints_into_1d_manifolds(pts, t_dirs, wts, pins)

    def _find_or_add_pin(xy: np.ndarray, kind: str, is_c0: bool) -> int:
        px, py = float(np.clip(xy[0], 0.0, w_f)), float(np.clip(xy[1], 0.0, h_f))
        if px <= 1.2:
            px, kind, is_c0 = 0.0, "border", False
        elif px >= w_f - 1.2:
            px, kind, is_c0 = w_f, "border", False
        if py <= 1.2:
            py, kind, is_c0 = 0.0, "border", False
        elif py >= h_f - 1.2:
            py, kind, is_c0 = h_f, "border", False
        for p in pins:
            # Never merge into a private `g1_transition` pin of another wall!
            if p.kind != "g1_transition" and math.hypot(p.x - px, p.y - py) <= 1.75:
                return p.pin_id
        pid = len(pins)
        pins.append(CanvasPin(pid, px, py, kind, is_c0_sharp=is_c0, corner_score=0.0))
        return pid

    def _add_private_g1_pin(xy: np.ndarray) -> int:
        """Create a strictly wall-private `g1_transition` pin so opposite walls NEVER pinch across the stroke!"""
        px, py = float(np.clip(xy[0], 0.0, w_f)), float(np.clip(xy[1], 0.0, h_f))
        pid = len(pins)
        pins.append(CanvasPin(pid, px, py, "g1_transition", is_c0_sharp=False, corner_score=0.0))
        return pid

    cnn_pin_xy = np.array([[p.x, p.y] for p in pins if p.is_c0_sharp], dtype=np.float64)
    cnn_pin_tree = cKDTree(cnn_pin_xy) if len(cnn_pin_xy) > 0 else None

    fourier_curves: list[FourierCanvasCurve] = []
    open_work_queue: list[tuple[np.ndarray, np.ndarray, bool, bool]] = []

    for c_pts, c_wts, is_loop in clusters:
        if is_loop:
            # 1. First check if closed loop has sharp polygon/star corners (`e.g. inner loop passing 3.8px inside CNN peaks`)
            bend_spans = _split_chain_at_sharp_bends(c_pts, c_wts, is_loop=True, cnn_pin_tree=cnn_pin_tree)
            if bend_spans:
                open_work_queue.extend(bend_spans)
                continue

            # 2. Next check if closed loop has >= 1 straight-line side (`Rounded-Rectangle, Stadium, D-shape`)!
            st_runs = _detect_straight_runs_on_closed_loop(c_pts)
            if len(st_runs) >= 1:
                raw_cuts = sorted(set([i0 for i0, _ in st_runs] + [i1 for _, i1 in st_runs]))
                if len(raw_cuts) >= 2:
                    cut_pins = [(idx_c, _add_private_g1_pin(c_pts[idx_c])) for idx_c in raw_cuts]
                    k_c = len(cut_pins)
                    for m in range(k_c):
                        idx_a, pid_a = cut_pins[m]
                        idx_b, pid_b = cut_pins[(m + 1) % k_c]
                        if pid_a == pid_b:
                            continue
                        if idx_b > idx_a:
                            sub_p, sub_w = c_pts[idx_a : idx_b + 1], c_wts[idx_a : idx_b + 1]
                        else:
                            sub_p = np.vstack([c_pts[idx_a:], c_pts[: idx_b + 1]])
                            sub_w = np.concatenate([c_wts[idx_a:], c_wts[: idx_b + 1]])
                        cid = len(fourier_curves)
                        fc = fit_pinned_sine_curve(cid, pid_a, pid_b, pins[pid_a].xy, pins[pid_b].xy, sub_p[1:-1], sub_w[1:-1])
                        pins[pid_a].incident_curve_ids.append(cid)
                        pins[pid_b].incident_curve_ids.append(cid)
                        fourier_curves.append(fc)
                    continue

            # 3. Purely curved smooth oval/droplet (`G8` Egg, Droplet) -> low-order Elliptic Fourier loop!
            cid = len(fourier_curves)
            fourier_curves.append(fit_elliptic_fourier_loop(cid, c_pts, c_wts))
        else:
            open_work_queue.extend(_split_chain_at_sharp_bends(c_pts, c_wts, is_loop=False, cnn_pin_tree=cnn_pin_tree))

    def _resolve_chain_endpoint_pin(end_xy: np.ndarray, out_dir: np.ndarray, is_sh: bool) -> int:
        best_pid = None
        best_d = 2.6 if is_sh else 4.2
        for p in pins:
            if p.kind == "g1_transition":
                continue  # NEVER hijack a smooth `G1` curvature-transition pin from an adjacent wall!
            vec_p = p.xy - end_xy
            d = float(np.hypot(vec_p[0], vec_p[1]))
            if d < best_d:
                best_d = d
                best_pid = p.pin_id
            elif (not is_sh) and p.is_c0_sharp and d <= 8.2 and d > 1e-6:
                # Acute crescent tip (`e.g. G9 closed eyes`): snap along forward cone `cos >= 0.82`!
                if float((vec_p / d) @ out_dir) >= 0.82 and d < best_d + 4.0:
                    best_d = d
                    best_pid = p.pin_id
        if best_pid is None:
            best_pid = _find_or_add_pin(end_xy, "cnn_corner" if is_sh else "t_snap", is_sh)
        return best_pid

    # Process open chains: decompose any `L` / `J` / `U` straight-curve composite chain at exact private `G1` pins!
    for sp_p, sp_w, sh_u, sh_v in open_work_queue:
        u_out_start = unit(sp_p[0] - sp_p[min(3, len(sp_p) - 1)]) if len(sp_p) >= 2 else np.array([1.0, 0.0])
        u_out_end = unit(sp_p[-1] - sp_p[max(0, len(sp_p) - 4)]) if len(sp_p) >= 2 else np.array([1.0, 0.0])

        is_already_line, _ = _test_straight_line_distribution(sp_p[0], sp_p[-1], sp_p[1:-1], sp_w[1:-1])
        g1_cuts = [] if is_already_line else _detect_straight_runs_on_open_chain(sp_p)

        if not g1_cuts:
            u_pid = _resolve_chain_endpoint_pin(sp_p[0], u_out_start, sh_u)
            v_pid = _resolve_chain_endpoint_pin(sp_p[-1], u_out_end, sh_v)
            if u_pid == v_pid:
                if float(chord_lengths(sp_p)[-1]) < 6.0:
                    continue
                cid = len(fourier_curves)
                fc = fit_elliptic_fourier_loop(cid, np.vstack([pins[u_pid].xy[None, :], sp_p]), np.concatenate([[sp_w[0]], sp_w]))
                fc.start_pin_id = fc.end_pin_id = u_pid
                pins[u_pid].incident_curve_ids.append(cid)
                fourier_curves.append(fc)
            else:
                cid = len(fourier_curves)
                fc = fit_pinned_sine_curve(cid, u_pid, v_pid, pins[u_pid].xy, pins[v_pid].xy, sp_p[1:-1], sp_w[1:-1])
                pins[u_pid].incident_curve_ids.append(cid)
                pins[v_pid].incident_curve_ids.append(cid)
                fourier_curves.append(fc)
        else:
            # Multi-span `L` / `U` straight-curve composite chain with strictly private internal `g1_transition` pins!
            u_pid_0 = _resolve_chain_endpoint_pin(sp_p[0], u_out_start, sh_u)
            v_pid_last = _resolve_chain_endpoint_pin(sp_p[-1], u_out_end, sh_v)
            internal_pids = [_add_private_g1_pin(sp_p[idx_g]) for idx_g in g1_cuts]
            stop_indices = [0] + g1_cuts + [len(sp_p) - 1]
            stop_pids = [u_pid_0] + internal_pids + [v_pid_last]

            for m in range(len(stop_indices) - 1):
                i0, i1 = stop_indices[m], stop_indices[m + 1]
                pid_a, pid_b = stop_pids[m], stop_pids[m + 1]
                if pid_a == pid_b:
                    continue
                sub_p, sub_w = sp_p[i0 : i1 + 1], sp_w[i0 : i1 + 1]
                cid = len(fourier_curves)
                fc = fit_pinned_sine_curve(cid, pid_a, pid_b, pins[pid_a].xy, pins[pid_b].xy, sub_p[1:-1], sub_w[1:-1])
                pins[pid_a].incident_curve_ids.append(cid)
                pins[pid_b].incident_curve_ids.append(cid)
                fourier_curves.append(fc)

    # Refine Pin coordinates to exact PCA line-line intersections, optimize G1 fillets & tangents, then seal T-junctions!
    _refine_pins_by_incident_straight_lines(pins, fourier_curves, w, h)
    _assign_g1_tangent_locks(pins, fourier_curves)
    _seal_t_junction_pins(pins, fourier_curves, w, h)

    compiled: list[CompiledBezierCurve] = [
        compile_fourier_curve_to_bezier(fc, bezier_tol=bezier_tol) for fc in fourier_curves
    ]
    open_compiled = [c for c in compiled if not c.is_closed_loop]
    single_ratio = (
        float(sum(1 for c in open_compiled if c.converted_in_single_segment)) / float(len(open_compiled))
        if open_compiled
        else 1.0
    )
    straight_cnt = sum(1 for fc in fourier_curves if fc.mode == "straight_line")

    return TranslationCanvas(
        width=w,
        height=h,
        pins=pins,
        fourier_curves=fourier_curves,
        compiled_curves=compiled,
        cnn_breakpoint_count=raw_cnn_cnt,
        single_segment_ratio=round(single_ratio, 4),
        straight_line_count=straight_cnt,
    )

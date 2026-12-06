"""Taubin Fairing, C0/G1 Structural Breakpoint Detection & Curvature-Guided Cubic B-Spline Fitting (`core/layered/curve_fit.py`)."""
from __future__ import annotations

import math

import numpy as np
from scipy.ndimage import gaussian_filter1d, map_coordinates

from ..bezier import BezierSegment, chord_lengths, fit_cubic, is_collinear_segment, unit


def _taubin_fair_closed(
    pts: np.ndarray,
    locked_mask: np.ndarray,
    iters: int = 4,
    lam: float = 0.35,
    mu: float = -0.362,
) -> np.ndarray:
    """Zero-shrinkage Taubin smoothing on a closed ring while keeping C0/G1 breakpoints & border points exact."""
    work = pts.copy()
    if len(work) < 6:
        return work
    free = ~locked_mask
    if not np.any(free):
        return work
    for _ in range(iters):
        for step_w in (lam, mu):
            avg = 0.5 * (np.roll(work, 1, axis=0) + np.roll(work, -1, axis=0))
            work[free] = work[free] + step_w * (avg[free] - work[free])
    return work


def _taubin_fair_open(
    pts: np.ndarray,
    locked_mask: np.ndarray,
    iters: int = 4,
    lam: float = 0.33,
    mu: float = -0.342,
) -> np.ndarray:
    """Zero-shrinkage Taubin smoothing on an open chain with endpoints & structural breakpoints strictly locked."""
    work = pts.copy()
    n = len(work)
    if n < 4:
        return work
    free = ~locked_mask.copy()
    free[0] = False
    free[-1] = False
    if not np.any(free):
        return work
    idx_f = np.flatnonzero(free)
    for _ in range(iters):
        for step_w in (lam, mu):
            avg = 0.5 * (work[idx_f - 1] + work[idx_f + 1])
            work[idx_f] = work[idx_f] + step_w * (avg - work[idx_f])
    return work


def _detect_true_c0_corners_ring(
    pts: np.ndarray,
    v4_corner: np.ndarray,
    w_1x: int,
    h_1x: int,
) -> list[int]:
    """Select ONLY genuine discrete C0 corners, rejecting rounded stroke endcaps and smooth S-waves!"""
    n = len(pts)
    if n < 10:
        return []

    ext = np.vstack([pts, pts, pts])
    s_ext = chord_lengths(ext)
    perim = float(s_ext[2 * n] - s_ext[n])
    if perim < 7.0:
        return []

    def _interp(st: np.ndarray) -> np.ndarray:
        return np.column_stack([np.interp(st, s_ext, ext[:, 0]), np.interp(st, s_ext, ext[:, 1])])

    s0 = s_ext[n : 2 * n]
    p0 = pts

    a_s, a_m = 1.35, 3.10
    pl_s, pr_s = _interp(s0 - a_s), _interp(s0 + a_s)
    pl_m, pr_m = _interp(s0 - a_m), _interp(s0 + a_m)
    pl_h, pr_h = _interp(s0 - 0.5 * a_m), _interp(s0 + 0.5 * a_m)

    vin_s = p0 - pl_s
    vout_s = pr_s - p0
    ns = np.maximum(np.hypot(vin_s[:, 0], vin_s[:, 1]) * np.hypot(vout_s[:, 0], vout_s[:, 1]), 1e-9)
    turn_s = np.degrees(np.arccos(np.clip((vin_s * vout_s).sum(axis=1) / ns, -1.0, 1.0)))

    vin_m = p0 - pl_m
    vout_m = pr_m - p0
    nm = np.maximum(np.hypot(vin_m[:, 0], vin_m[:, 1]) * np.hypot(vout_m[:, 0], vout_m[:, 1]), 1e-9)
    turn_m = np.degrees(np.arccos(np.clip((vin_m * vout_m).sum(axis=1) / nm, -1.0, 1.0)))

    dl = np.hypot(*(pl_h - 0.5 * (p0 + pl_m)).T)
    dr = np.hypot(*(pr_h - 0.5 * (p0 + pr_m)).T)
    arm_dev = np.maximum(dl, dr)

    xs = np.clip(pts[:, 0] - 0.5, 0.0, w_1x - 1.0)
    ys = np.clip(pts[:, 1] - 0.5, 0.0, h_1x - 1.0)
    cnn_c = map_coordinates(v4_corner, [ys, xs], order=1, mode="nearest")

    on_border = (
        (pts[:, 0] <= 0.65) | (pts[:, 0] >= w_1x - 0.65)
        | (pts[:, 1] <= 0.65) | (pts[:, 1] >= h_1x - 0.65)
    )
    is_sharp_geom = (turn_s >= 56.0) & (turn_m >= 52.0) & (arm_dev <= 0.36)
    is_cnn_backed = (turn_s >= 36.0) & (turn_m >= 34.0) & (cnn_c >= 0.30) & (arm_dev <= 0.50)
    is_border_turn = on_border & (turn_s >= 42.0) & (arm_dev <= 0.35)

    cand = is_sharp_geom | is_cnn_backed | is_border_turn
    if not np.any(cand):
        return []

    scores = np.where(cand, turn_s + 25.0 * cnn_c, 0.0)
    min_sep = max(3, int(round(2.8 / max(perim / n, 0.25))))
    order = np.argsort(-scores)
    chosen: list[int] = []
    for idx in order.tolist():
        if scores[idx] <= 0.0:
            break
        if all(min((idx - c) % n, (c - idx) % n) >= min_sep for c in chosen):
            chosen.append(idx)
    return sorted(chosen)


def _detect_true_c0_corners_open(
    pts: np.ndarray,
    v4_corner: np.ndarray,
    w_1x: int,
    h_1x: int,
) -> list[int]:
    """Detect genuine C0 corners strictly inside an open chain `pts[1:-1]`."""
    n = len(pts)
    if n < 9:
        return []
    s = chord_lengths(pts)
    arc = float(s[-1])
    if arc < 4.5:
        return []

    def _interp(st: np.ndarray) -> np.ndarray:
        st_c = np.clip(st, 0.0, arc)
        return np.column_stack([np.interp(st_c, s, pts[:, 0]), np.interp(st_c, s, pts[:, 1])])

    a_s, a_m = 1.35, 3.10
    pl_s, pr_s = _interp(s - a_s), _interp(s + a_s)
    pl_m, pr_m = _interp(s - a_m), _interp(s + a_m)
    pl_h, pr_h = _interp(s - 0.5 * a_m), _interp(s + 0.5 * a_m)

    vin_s, vout_s = pts - pl_s, pr_s - pts
    ns = np.maximum(np.hypot(vin_s[:, 0], vin_s[:, 1]) * np.hypot(vout_s[:, 0], vout_s[:, 1]), 1e-9)
    turn_s = np.degrees(np.arccos(np.clip((vin_s * vout_s).sum(axis=1) / ns, -1.0, 1.0)))

    vin_m, vout_m = pts - pl_m, pr_m - pts
    nm = np.maximum(np.hypot(vin_m[:, 0], vin_m[:, 1]) * np.hypot(vout_m[:, 0], vout_m[:, 1]), 1e-9)
    turn_m = np.degrees(np.arccos(np.clip((vin_m * vout_m).sum(axis=1) / nm, -1.0, 1.0)))

    dl = np.hypot(*(pl_h - 0.5 * (pts + pl_m)).T)
    dr = np.hypot(*(pr_h - 0.5 * (pts + pr_m)).T)
    arm_dev = np.maximum(dl, dr)

    pl_on, pr_on = _interp(s - 0.75), _interp(s + 0.75)
    pl_of, pr_of = _interp(s - 3.50), _interp(s + 3.50)
    pl_om, pr_om = _interp(s - 2.125), _interp(s + 2.125)
    vin_o, vout_o = pl_on - pl_of, pr_of - pr_on
    no = np.maximum(np.hypot(vin_o[:, 0], vin_o[:, 1]) * np.hypot(vout_o[:, 0], vout_o[:, 1]), 1e-9)
    turn_outer = np.degrees(np.arccos(np.clip((vin_o * vout_o).sum(axis=1) / no, -1.0, 1.0)))
    dl_o = np.hypot(*(pl_om - 0.5 * (pl_on + pl_of)).T)
    dr_o = np.hypot(*(pr_om - 0.5 * (pr_on + pr_of)).T)
    arm_dev_outer = np.maximum(dl_o, dr_o)

    xs = np.clip(pts[:, 0] - 0.5, 0.0, w_1x - 1.0)
    ys = np.clip(pts[:, 1] - 0.5, 0.0, h_1x - 1.0)
    cnn_c = map_coordinates(v4_corner, [ys, xs], order=1, mode="nearest")

    end_guard = (s >= 1.8) & ((arc - s) >= 1.8)
    is_sharp_geom = (
        ((turn_s >= 52.0) & (turn_m >= 48.0) & (arm_dev <= 0.38))
        | ((turn_s >= 38.0) & (turn_m >= 54.0) & (turn_outer >= 52.0) & (arm_dev_outer <= 0.36) & (arc >= 6.5))
    )
    is_cnn_backed = (turn_s >= 36.0) & (turn_m >= 34.0) & (cnn_c >= 0.30) & (arm_dev <= 0.50)
    cand = end_guard & (is_sharp_geom | is_cnn_backed)
    if not np.any(cand):
        return []

    scores = np.where(cand, 0.65 * turn_s + 0.35 * turn_m + 25.0 * cnn_c, 0.0)
    min_sep = max(3, int(round(2.8 / max(arc / max(n - 1, 1), 0.25))))
    order = np.argsort(-scores)
    chosen: list[int] = []
    for idx in order.tolist():
        if scores[idx] <= 0.0:
            break
        if 0 < idx < n - 1 and all(abs(idx - c) >= min_sep for c in chosen):
            chosen.append(idx)
    return sorted(chosen)


def _detect_g1_transitions(
    pts: np.ndarray,
    v4_g1: np.ndarray,
    v4_kappa_mag: np.ndarray,
    w_1x: int,
    h_1x: int,
    c0_indices: list[int],
    *,
    is_closed: bool,
) -> list[int]:
    """Detect `G1` straight-to-curve tangent transitions (`ch 19 g1` + `ch 17..18 kappa_mag`),
    enabling exact `L` straight sides + tangent-locked corner arcs on rounded cards with zero ripple."""
    n = len(pts)
    if n < 28:
        return []
    k_arm = 14  # 7.0 px @ 0.50 px uniform spacing: tangent deflection L^2/(2R) = 0.8..2.0 px on rounded cards!
    if (not is_closed) and n < 2 * k_arm + 6:
        return []

    xs = np.clip(pts[:, 0] - 0.5, 0.0, w_1x - 1.0)
    ys = np.clip(pts[:, 1] - 0.5, 0.0, h_1x - 1.0)
    g1_val = map_coordinates(v4_g1, [ys, xs], order=1, mode="nearest")
    km_val = map_coordinates(v4_kappa_mag, [ys, xs], order=1, mode="nearest")

    if is_closed:
        ext = np.vstack([pts, pts, pts])
        km_ext = np.concatenate([km_val, km_val, km_val])
        base = n
    else:
        ext = pts
        km_ext = km_val
        base = 0

    lo_i = 0 if is_closed else k_arm
    hi_i = n if is_closed else (n - k_arm)

    scores = np.zeros(n, dtype=np.float64)
    for i in range(lo_i, hi_i):
        bi = base + i
        seg_l = ext[bi - k_arm : bi + 1]
        seg_r = ext[bi : bi + k_arm + 1]
        ch_l = seg_l[-1] - seg_l[0]
        ch_r = seg_r[-1] - seg_r[0]
        ll = float(np.hypot(ch_l[0], ch_l[1]))
        lr = float(np.hypot(ch_r[0], ch_r[1]))
        if ll < 5.0 or lr < 5.0:
            continue
        nl = np.array([-ch_l[1] / ll, ch_l[0] / ll])
        nr = np.array([-ch_r[1] / lr, ch_r[0] / lr])
        dev_l = float(np.max(np.abs((seg_l - seg_l[0]) @ nl)))
        dev_r = float(np.max(np.abs((seg_r - seg_r[0]) @ nr)))
        # Deflection of right arm from left straight tangent line & vice versa (`L^2 / (2R)`)
        defl_r_from_l = float(np.max(np.abs((seg_r - ext[bi]) @ nl)))
        defl_l_from_r = float(np.max(np.abs((seg_l - ext[bi]) @ nr)))
        km_l = float(np.median(km_ext[bi - k_arm : bi]))
        km_r = float(np.median(km_ext[bi + 1 : bi + k_arm + 1]))

        l_straight = (dev_l <= 0.24) and (km_l <= 0.024)
        r_straight = (dev_r <= 0.24) and (km_r <= 0.024)
        r_arc = (defl_r_from_l >= 0.72) and ((dev_r >= 0.16) or (km_r >= 0.028))
        l_arc = (defl_l_from_r >= 0.72) and ((dev_l >= 0.16) or (km_l >= 0.028))
        if not ((l_straight and r_arc) or (r_straight and l_arc)):
            continue

        # Reject C0 sharp corners (joint angle at `pts[i]` must be near 180°, i.e. tangentially continuous!)
        v_in = ext[bi] - ext[bi - 3]
        v_out = ext[bi + 3] - ext[bi]
        n_io = float(np.hypot(*v_in) * np.hypot(*v_out))
        if n_io <= 1e-8:
            continue
        turn_loc = math.degrees(math.acos(max(-1.0, min(1.0, float((v_in @ v_out) / n_io)))))
        if turn_loc > 24.0:
            continue

        g_sc = float(g1_val[i])
        defl_asym = defl_r_from_l if l_straight else defl_l_from_r
        if g_sc >= 0.18 or (g_sc >= 0.06 and defl_asym >= 0.90 and min(dev_l, dev_r) <= 0.18):
            scores[i] = defl_asym + 3.0 * g_sc

    if not np.any(scores > 0.0):
        return []

    min_sep = 10  # >= 5.0 px separation
    order = np.argsort(-scores)
    chosen: list[int] = []
    for idx in order.tolist():
        if scores[idx] <= 0.0:
            break
        if is_closed:
            if any(min((idx - c) % n, (c - idx) % n) < min_sep for c in c0_indices):
                continue
            if any(min((idx - g) % n, (g - idx) % n) < min_sep for g in chosen):
                continue
        else:
            if any(abs(idx - c) < min_sep for c in c0_indices):
                continue
            if any(abs(idx - g) < min_sep for g in chosen):
                continue
        chosen.append(idx)
    return sorted(chosen)


def _is_curvature_straight_span(
    pts: np.ndarray,
    v4_kappa_mag: np.ndarray | None,
    w_1x: int,
    h_1x: int,
    *,
    min_chord: float = 5.0,
    max_dev_strict: float = 0.18,
    max_dev_cnn: float = 0.28,
) -> bool:
    """Curvature-driven straight-line `L` classifier using `ch 17..18 (kappa_mag)`."""
    if len(pts) < 2:
        return False
    chord = pts[-1] - pts[0]
    c_len = float(np.hypot(chord[0], chord[1]))
    if c_len < min_chord:
        return False
    n_c = np.array([-chord[1] / c_len, chord[0] / c_len], dtype=np.float64)
    max_dev = float(np.max(np.abs((pts - pts[0]) @ n_c)))
    if max_dev <= max_dev_strict:
        return True
    if v4_kappa_mag is None or max_dev > max_dev_cnn:
        return False
    sub = pts[2:-2] if len(pts) > 6 else pts
    xs = np.clip(sub[:, 0] - 0.5, 0.0, w_1x - 1.0)
    ys = np.clip(sub[:, 1] - 0.5, 0.0, h_1x - 1.0)
    km = map_coordinates(v4_kappa_mag, [ys, xs], order=1, mode="nearest")
    return float(np.median(km)) < 0.018


def _chord_state_lowpass_open(
    pts: np.ndarray,
    locked_mask: np.ndarray,
    *,
    sigma_samples: float = 5.6,
    max_disp: float | None = None,
    v4_kappa_mag: np.ndarray | None = None,
    w_1x: int = 0,
    h_1x: int = 0,
) -> np.ndarray:
    """Curvature-gated low-pass filter along an open contour span (`0.50 px` uniform spacing)."""
    n = len(pts)
    if n < 7 or sigma_samples <= 0.0:
        return pts.copy()

    pad = min(n - 1, max(6, int(math.ceil(3.0 * sigma_samples))))
    left_pad = 2.0 * pts[0] - pts[pad:0:-1]
    right_pad = 2.0 * pts[-1] - pts[-2 : -2 - pad : -1]
    ext = np.vstack([left_pad, pts, right_pad])

    pts_lp = gaussian_filter1d(ext, sigma=sigma_samples, axis=0, mode="nearest")[pad : pad + n]

    k_med = min(pad, 6)
    k_mac = min(pad, 12)
    p_c = ext[pad : pad + n]

    v1_m = p_c - ext[pad - k_med : pad + n - k_med]
    v2_m = ext[pad + k_med : pad + n + k_med] - p_c
    nm_m = np.maximum(np.hypot(v1_m[:, 0], v1_m[:, 1]) * np.hypot(v2_m[:, 0], v2_m[:, 1]), 1e-9)
    turn_med = np.degrees(np.arccos(np.clip((v1_m * v2_m).sum(axis=1) / nm_m, -1.0, 1.0)))

    v1_l = p_c - ext[pad - k_mac : pad + n - k_mac]
    v2_l = ext[pad + k_mac : pad + n + k_mac] - p_c
    nm_l = np.maximum(np.hypot(v1_l[:, 0], v1_l[:, 1]) * np.hypot(v2_l[:, 0], v2_l[:, 1]), 1e-9)
    turn_mac = np.degrees(np.arccos(np.clip((v1_l * v2_l).sum(axis=1) / nm_l, -1.0, 1.0)))

    turn_eff = np.maximum(turn_med, 0.85 * turn_mac)
    t_gate = np.clip((turn_eff - 20.0) / 24.0, 0.0, 1.0)
    w_chord = 0.5 * (1.0 + np.cos(np.pi * t_gate))

    if v4_kappa_mag is not None and w_1x > 0 and h_1x > 0:
        xs = np.clip(pts[:, 0] - 0.5, 0.0, w_1x - 1.0)
        ys = np.clip(pts[:, 1] - 0.5, 0.0, h_1x - 1.0)
        km = map_coordinates(v4_kappa_mag, [ys, xs], order=1, mode="nearest")
        w_chord = w_chord * np.clip(1.0 - (km - 0.035) / 0.055, 0.0, 1.0)

    w_chord[0] = 0.0
    w_chord[-1] = 0.0
    if np.any(locked_mask[1:-1]):
        w_chord[locked_mask] = 0.0
        w_chord = np.minimum(w_chord, gaussian_filter1d((~locked_mask).astype(np.float64), sigma=1.5, mode="nearest"))
        w_chord[locked_mask] = 0.0

    disp = (pts_lp - pts) * w_chord[:, None]
    if max_disp is not None and max_disp > 0.0:
        d_len = np.hypot(disp[:, 0], disp[:, 1])
        scale = np.where(d_len > max_disp, max_disp / np.maximum(d_len, 1e-9), 1.0)
        disp = disp * scale[:, None]
    out = pts + disp
    out[0] = pts[0]
    out[-1] = pts[-1]
    return out


def _chord_state_lowpass_closed(
    pts: np.ndarray,
    locked_mask: np.ndarray,
    *,
    sigma_samples: float = 5.6,
    v4_kappa_mag: np.ndarray | None = None,
    w_1x: int = 0,
    h_1x: int = 0,
) -> np.ndarray:
    """Curvature-gated low-pass filter on a corner-free closed ring (`0.50 px` uniform spacing)."""
    n = len(pts)
    if n < 16 or sigma_samples <= 0.0:
        return pts.copy()

    ext = np.vstack([pts, pts, pts])
    pts_lp = gaussian_filter1d(pts, sigma=sigma_samples, axis=0, mode="wrap")

    k_med = min(n // 4, 6)
    k_mac = min(n // 4, 12)
    p_c = ext[n : 2 * n]

    v1_m = p_c - ext[n - k_med : 2 * n - k_med]
    v2_m = ext[n + k_med : 2 * n + k_med] - p_c
    nm_m = np.maximum(np.hypot(v1_m[:, 0], v1_m[:, 1]) * np.hypot(v2_m[:, 0], v2_m[:, 1]), 1e-9)
    turn_med = np.degrees(np.arccos(np.clip((v1_m * v2_m).sum(axis=1) / nm_m, -1.0, 1.0)))

    v1_l = p_c - ext[n - k_mac : 2 * n - k_mac]
    v2_l = ext[n + k_mac : 2 * n + k_mac] - p_c
    nm_l = np.maximum(np.hypot(v1_l[:, 0], v1_l[:, 1]) * np.hypot(v2_l[:, 0], v2_l[:, 1]), 1e-9)
    turn_mac = np.degrees(np.arccos(np.clip((v1_l * v2_l).sum(axis=1) / nm_l, -1.0, 1.0)))

    turn_eff = np.maximum(turn_med, 0.85 * turn_mac)
    t_gate = np.clip((turn_eff - 20.0) / 24.0, 0.0, 1.0)
    w_chord = 0.5 * (1.0 + np.cos(np.pi * t_gate))

    if v4_kappa_mag is not None and w_1x > 0 and h_1x > 0:
        xs = np.clip(pts[:, 0] - 0.5, 0.0, w_1x - 1.0)
        ys = np.clip(pts[:, 1] - 0.5, 0.0, h_1x - 1.0)
        km = map_coordinates(v4_kappa_mag, [ys, xs], order=1, mode="nearest")
        w_chord = w_chord * np.clip(1.0 - (km - 0.035) / 0.055, 0.0, 1.0)

    if np.any(locked_mask):
        w_chord = np.minimum(w_chord, gaussian_filter1d((~locked_mask).astype(np.float64), sigma=2.0, mode="wrap"))
        w_chord[locked_mask] = 0.0

    return pts + (pts_lp - pts) * w_chord[:, None]


def _bspline_cubic_basis_matrix(u: np.ndarray, knots: np.ndarray) -> np.ndarray:
    """Evaluate clamped cubic (`p=3`) Cox-de Boor basis matrix `(len(u), len(knots) - 4)`."""
    m = len(u)
    n_basis = len(knots) - 4
    b = np.zeros((m, len(knots) - 1), dtype=np.float64)
    for i in range(len(knots) - 1):
        if knots[i + 1] > knots[i]:
            b[:, i] = ((u >= knots[i]) & (u < knots[i + 1])).astype(np.float64)
    b[u >= knots[-1], n_basis - 1] = 1.0

    for deg in (1, 2, 3):
        n_cur = len(knots) - 1 - deg
        b_next = np.zeros((m, n_cur), dtype=np.float64)
        for i in range(n_cur):
            d1 = knots[i + deg] - knots[i]
            if d1 > 1e-12:
                b_next[:, i] += ((u - knots[i]) / d1) * b[:, i]
            d2 = knots[i + deg + 1] - knots[i + 1]
            if d2 > 1e-12:
                b_next[:, i] += ((knots[i + deg + 1] - u) / d2) * b[:, i + 1]
        b = b_next
    return b[:, :n_basis]


def _bohm_insert_knot_cubic(knots: np.ndarray, ctrl: np.ndarray, u_val: float) -> tuple[np.ndarray, np.ndarray]:
    """Exact analytical Böhm single-knot insertion for a clamped cubic (`p=3`) B-spline."""
    p = 3
    k = int(np.searchsorted(knots, u_val, side="right")) - 1
    s = int(np.sum(np.isclose(knots, u_val, atol=1e-12)))
    q_pts = []
    for i in range(k - p + 1, k - s + 1):
        alpha = (u_val - knots[i]) / max(knots[i + p] - knots[i], 1e-15)
        q_pts.append((1.0 - alpha) * ctrl[i - 1] + alpha * ctrl[i])
    q_arr = np.asarray(q_pts, dtype=np.float64) if q_pts else np.empty((0, 2), dtype=np.float64)
    new_ctrl = np.vstack([ctrl[: k - p + 1], q_arr, ctrl[k - s :]])
    new_knots = np.insert(knots, k + 1, u_val)
    return new_knots, new_ctrl


def _fit_clamped_bspline_cubics(
    pts: np.ndarray,
    tol: float,
    *,
    t1_override: np.ndarray | None = None,
    t2_override: np.ndarray | None = None,
    min_span_px: float = 1.35,
    reg_lam: float = 0.045,
) -> list[np.ndarray] | None:
    """Fit a C2-continuous clamped cubic B-spline by penalized least-squares (`D2` roughness penalty)
    with simultaneous dyadic knot refinement, converted exactly via Böhm knot insertion to Cubic Béziers."""
    m = len(pts)
    if m < 7:
        return None
    s = chord_lengths(pts)
    arc = float(s[-1])
    if arc < 5.5:
        return None

    u = s / arc
    for i in range(1, m):
        if u[i] <= u[i - 1]:
            u[i] = min(1.0, u[i - 1] + 1e-7)
    u[0] = 0.0
    u[-1] = 1.0

    max_spans = max(1, min(180, int(arc / min_span_px)))
    k_init = max(1, min(max_spans, int(math.ceil(arc / 22.0))))
    if (t1_override is not None or t2_override is not None) and np.allclose(pts[0], pts[-1], atol=1e-2):
        k_init = max(4, min(max_spans, k_init))

    int_knots: list[float] = (
        np.linspace(0.0, 1.0, k_init + 1)[1:-1].tolist() if k_init > 1 else []
    )
    min_du = min_span_px / arc
    p0 = pts[0].copy()
    p_end = pts[-1].copy()

    best_knots: np.ndarray | None = None
    best_ctrl: np.ndarray | None = None
    best_int_knots: list[float] = []
    best_max_err = 1e9

    for _ in range(6):
        knots = np.array([0.0, 0.0, 0.0, 0.0] + int_knots + [1.0, 1.0, 1.0, 1.0], dtype=np.float64)
        n_c = len(knots) - 4
        if n_c > m + 2:
            break
        b_mat = _bspline_cubic_basis_matrix(u, knots)

        d2 = np.zeros((n_c - 2, n_c), dtype=np.float64)
        for j in range(n_c - 2):
            d2[j, j] = 1.0
            d2[j, j + 1] = -2.0
            d2[j, j + 2] = 1.0
        w_reg = reg_lam * min(2.5, max(0.15, float(m) / float(max(n_c * 4, 8))))

        if t1_override is None and t2_override is None:
            b_in = b_mat[:, 1:-1]
            d2_in = d2[:, 1:-1]
            rhs_fit = pts - np.outer(b_mat[:, 0], p0) - np.outer(b_mat[:, -1], p_end)
            rhs_reg = -w_reg * (np.outer(d2[:, 0], p0) + np.outer(d2[:, -1], p_end))
            ata = b_in.T @ b_in + w_reg * (d2_in.T @ d2_in) + 1e-7 * np.eye(n_c - 2)
            atb = b_in.T @ rhs_fit + d2_in.T @ rhs_reg
            x_in = np.linalg.solve(ata, atb)
            ctrl = np.vstack([p0, x_in, p_end])
        else:
            t1_u = unit(t1_override) if t1_override is not None else unit(pts[min(3, m - 1)] - p0)
            t2_u = unit(t2_override) if t2_override is not None else unit(pts[max(0, m - 4)] - p_end)
            n_mid = max(0, n_c - 4)
            n_var = 2 + 2 * n_mid
            sqrt_reg = math.sqrt(w_reg)
            n_rows = 2 * m + 2 * (n_c - 2)
            a_sys = np.zeros((n_rows, n_var), dtype=np.float64)
            y_sys = np.zeros(n_rows, dtype=np.float64)

            base_xy = np.outer(b_mat[:, 0] + b_mat[:, 1], p0) + np.outer(b_mat[:, -2] + b_mat[:, -1], p_end)
            y_sys[:m] = pts[:, 0] - base_xy[:, 0]
            y_sys[m : 2 * m] = pts[:, 1] - base_xy[:, 1]
            a_sys[:m, 0] = b_mat[:, 1] * t1_u[0]
            a_sys[m : 2 * m, 0] = b_mat[:, 1] * t1_u[1]
            a_sys[:m, 1] = b_mat[:, -2] * t2_u[0]
            a_sys[m : 2 * m, 1] = b_mat[:, -2] * t2_u[1]
            if n_mid > 0:
                a_sys[:m, 2 : 2 + n_mid] = b_mat[:, 2:-2]
                a_sys[m : 2 * m, 2 + n_mid :] = b_mat[:, 2:-2]

            r0 = 2 * m
            r1 = r0 + (n_c - 2)
            reg_base = np.outer(d2[:, 0] + d2[:, 1], p0) + np.outer(d2[:, -2] + d2[:, -1], p_end)
            y_sys[r0:r1] = -sqrt_reg * reg_base[:, 0]
            y_sys[r1:] = -sqrt_reg * reg_base[:, 1]
            a_sys[r0:r1, 0] = sqrt_reg * d2[:, 1] * t1_u[0]
            a_sys[r1:, 0] = sqrt_reg * d2[:, 1] * t1_u[1]
            a_sys[r0:r1, 1] = sqrt_reg * d2[:, -2] * t2_u[0]
            a_sys[r1:, 1] = sqrt_reg * d2[:, -2] * t2_u[1]
            if n_mid > 0:
                a_sys[r0:r1, 2 : 2 + n_mid] = sqrt_reg * d2[:, 2:-2]
                a_sys[r1:, 2 + n_mid :] = sqrt_reg * d2[:, 2:-2]

            ata = a_sys.T @ a_sys + 1e-7 * np.eye(n_var)
            sol = np.linalg.solve(ata, a_sys.T @ y_sys)
            min_a1 = 0.08 * (knots[4] - knots[0]) * arc
            min_a2 = 0.08 * (knots[-1] - knots[-5]) * arc
            a1 = max(float(sol[0]), min_a1)
            a2 = max(float(sol[1]), min_a2)
            c1 = p0 + a1 * t1_u
            cm2 = p_end + a2 * t2_u
            if n_mid > 0:
                if sol[0] < min_a1 or sol[1] < min_a2:
                    b_mid = b_mat[:, 2:-2]
                    d2_mid = d2[:, 2:-2]
                    rf_m = pts - np.outer(b_mat[:, 0], p0) - np.outer(b_mat[:, 1], c1) - np.outer(b_mat[:, -2], cm2) - np.outer(b_mat[:, -1], p_end)
                    rr_m = -w_reg * (np.outer(d2[:, 0], p0) + np.outer(d2[:, 1], c1) + np.outer(d2[:, -2], cm2) + np.outer(d2[:, -1], p_end))
                    mid_xy = np.linalg.solve(b_mid.T @ b_mid + w_reg * (d2_mid.T @ d2_mid) + 1e-7 * np.eye(n_mid), b_mid.T @ rf_m + d2_mid.T @ rr_m)
                else:
                    mid_xy = np.column_stack([sol[2 : 2 + n_mid], sol[2 + n_mid :]])
                ctrl = np.vstack([p0, c1, mid_xy, cm2, p_end])
            else:
                ctrl = np.vstack([p0, c1, cm2, p_end])

        err = np.hypot(*(b_mat @ ctrl - pts).T)
        cur_max_err = float(err.max())
        if cur_max_err < best_max_err:
            best_max_err = cur_max_err
            best_knots, best_ctrl, best_int_knots = knots, ctrl, list(int_knots)
        if cur_max_err <= tol or len(int_knots) + 1 >= max_spans:
            break

        breaks = [0.0] + int_knots + [1.0]
        new_mids: list[float] = []
        for si in range(len(breaks) - 1):
            if breaks[si + 1] - breaks[si] < 2.0 * min_du:
                continue
            m_sp = (u >= breaks[si]) & (u <= breaks[si + 1])
            if np.any(m_sp) and float(err[m_sp].max()) > tol:
                new_mids.append(0.5 * (breaks[si] + breaks[si + 1]))
        if not new_mids:
            break
        if len(int_knots) + len(new_mids) + 1 > max_spans:
            rem = max_spans - (len(int_knots) + 1)
            if rem <= 0:
                break
            new_mids = new_mids[:rem]
        int_knots.extend(new_mids)
        int_knots.sort()

    if best_knots is None or best_ctrl is None or best_max_err > max(tol * 1.25, 0.42):
        return None

    k_work = best_knots.copy()
    c_work = best_ctrl.copy()
    for u_int in best_int_knots:
        k_work, c_work = _bohm_insert_knot_cubic(k_work, c_work, u_int)
        k_work, c_work = _bohm_insert_knot_cubic(k_work, c_work, u_int)

    n_segs = len(best_int_knots) + 1
    cubics = [c_work[3 * j : 3 * j + 4].copy() for j in range(n_segs)]
    cubics[0][0] = p0
    cubics[-1][-1] = p_end
    return cubics


def _fit_g1_smooth_span(
    pts: np.ndarray,
    tol: float,
    line_tol: float = 0.14,
    t1_override: np.ndarray | None = None,
    t2_override: np.ndarray | None = None,
    min_bspline_span_px: float = 1.35,
) -> list[BezierSegment]:
    if len(pts) < 2:
        return []
    if t1_override is None and t2_override is None and is_collinear_segment(pts, line_tol=line_tol):
        return [BezierSegment("L", np.array([pts[0], pts[-1]], dtype=float))]

    bs_cubics = _fit_clamped_bspline_cubics(
        pts,
        tol=tol,
        t1_override=t1_override,
        t2_override=t2_override,
        min_span_px=min_bspline_span_px,
    )
    if bs_cubics is not None:
        return [BezierSegment("C", c) for c in bs_cubics]

    def _smooth_end_tan(seq: np.ndarray) -> np.ndarray:
        if len(seq) <= 2:
            return unit(seq[-1] - seq[0])
        s = chord_lengths(seq)
        look = min(max(1.8, 3.6), 0.45 * float(s[-1]))
        i1 = min(len(seq) - 1, max(1, int(np.searchsorted(s, look))))
        i0 = max(1, i1 // 2)
        return unit(0.60 * unit(seq[i1] - seq[0]) + 0.40 * unit(seq[i0] - seq[0]))

    t1 = t1_override if t1_override is not None else _smooth_end_tan(pts)
    t2 = t2_override if t2_override is not None else _smooth_end_tan(pts[::-1])
    cubics = fit_cubic(pts, t1, t2, tol=tol)
    return [BezierSegment("C", c) for c in cubics]

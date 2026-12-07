"""Closed Ring & Shared Half-Edge Planar Bézier Compiler (`core/layered/halfedge_compiler.py`)."""
from __future__ import annotations

import math
import os

import cv2
import numpy as np
from scipy.ndimage import map_coordinates
from skimage.measure import find_contours

from . import LayeredShapeRecord, _point_in_ring, _shoelace_area, _signed_area_pts
from ..bezier import BezierPath, BezierSegment, chord_lengths, fit_closed_circle_or_ellipse, is_collinear_segment, unit
from ..field_tracer_cpp import compile_component_rings_cpp, compile_planar_color_shapes_cpp
from ..v4_schema import DecodedV4Field
from .curve_fit import (
    _chord_state_lowpass_closed,
    _chord_state_lowpass_open,
    _detect_g1_transitions,
    _detect_true_c0_corners_open,
    _detect_true_c0_corners_ring,
    _fit_g1_smooth_span,
    _is_curvature_straight_span,
    _taubin_fair_closed,
    _taubin_fair_open,
)
from .vector_snap import _pin_planar_junctions_subpixel, _project_samples_onto_v4_crest


def _sample_bilinear(field: np.ndarray, w: int, h: int, x: float, y: float) -> float:
    fx = min(max(float(x), 0.0), float(w - 1))
    fy = min(max(float(y), 0.0), float(h - 1))
    x0 = int(math.floor(fx))
    y0 = int(math.floor(fy))
    x1 = min(x0 + 1, w - 1)
    y1 = min(y0 + 1, h - 1)
    dx = fx - x0
    dy = fy - y0
    return float(
        (1.0 - dx) * (1.0 - dy) * field[y0, x0]
        + dx * (1.0 - dy) * field[y0, x1]
        + (1.0 - dx) * dy * field[y1, x0]
        + dx * dy * field[y1, x1]
    )


def _compile_breakpoint_spans(
    pts_loop_or_open: np.ndarray,
    locked_mask: np.ndarray,
    brks: list[tuple[int, str]],
    v4: DecodedV4Field | None,
    w_1x: int,
    h_1x: int,
    *,
    is_closed: bool,
    tol: float,
    chord_lp_sigma: float,
    max_lp_disp: float | None = None,
    min_bspline_span_px: float = 1.35,
    hm_1x: np.ndarray | None = None,
    raw_ref_pts: np.ndarray | None = None,
) -> list[BezierSegment]:
    """Compile spans between `(idx, 'c0'|'g1')` breakpoints with `kappa_mag` straight `L` detection
    and exact `G1` tangent locks between straight `L` sides and rounded `C` arcs."""
    km_map = v4.kappa_mag if v4 is not None else None
    n_spans = len(brks) - 1
    if n_spans <= 0:
        return []

    is_straight = [False] * n_spans
    span_dirs: list[np.ndarray] = [np.zeros(2, dtype=np.float64) for _ in range(n_spans)]

    for si in range(n_spans):
        a = brks[si][0]
        b = brks[si + 1][0]
        ref_s = raw_ref_pts[a : b + 1] if raw_ref_pts is not None else pts_loop_or_open[a : b + 1]
        cur_s = pts_loop_or_open[a : b + 1]
        c_len = float(np.hypot(*(cur_s[-1] - cur_s[0])))
        if c_len >= 4.5 and (
            is_collinear_segment(ref_s, line_tol=0.22)
            or _is_curvature_straight_span(cur_s, km_map, w_1x, h_1x, min_chord=5.0)
        ):
            is_straight[si] = True
            span_dirs[si] = unit(cur_s[-1] - cur_s[0])

    segs_all: list[BezierSegment] = []
    for si in range(n_spans):
        a, kind_a = brks[si]
        b, kind_b = brks[si + 1]
        cur_s = pts_loop_or_open[a : b + 1]
        if len(cur_s) < 2:
            continue

        if is_straight[si]:
            segs_all.append(BezierSegment("L", np.array([cur_s[0], cur_s[-1]], dtype=float)))
            continue

        t1_ov: np.ndarray | None = None
        t2_ov: np.ndarray | None = None
        ch_v = cur_s[-1] - cur_s[0]
        c_len = float(np.hypot(ch_v[0], ch_v[1]))

        prev_si = (si - 1) % n_spans if is_closed else (si - 1)
        next_si = (si + 1) % n_spans if is_closed else (si + 1)
        if kind_a == "g1" and 0 <= prev_si < n_spans and is_straight[prev_si] and c_len > 1.0:
            if float(span_dirs[prev_si] @ (ch_v / c_len)) > 0.15:
                t1_ov = span_dirs[prev_si].copy()
        if kind_b == "g1" and 0 <= next_si < n_spans and is_straight[next_si] and c_len > 1.0:
            if float(span_dirs[next_si] @ (ch_v / c_len)) > 0.15:
                t2_ov = -span_dirs[next_si].copy()

        span_lp = _chord_state_lowpass_open(
            cur_s,
            locked_mask[a : b + 1],
            sigma_samples=chord_lp_sigma,
            max_disp=max_lp_disp,
            v4_kappa_mag=km_map,
            w_1x=w_1x,
            h_1x=h_1x,
        )
        lt = 0.16 if (c_len >= 4.0 and t1_ov is None and t2_ov is None) else -1.0
        span_segs = _fit_g1_smooth_span(
            span_lp,
            tol=tol,
            line_tol=lt,
            t1_override=t1_ov,
            t2_override=t2_ov,
            min_bspline_span_px=min_bspline_span_px,
        )

        raw_span = raw_ref_pts[a : b + 1] if raw_ref_pts is not None else cur_s
        if hm_1x is not None and span_segs and len(raw_span) >= 5:
            rx = np.clip(raw_span[:, 0] - 0.5, 0.0, w_1x - 1.0)
            ry = np.clip(raw_span[:, 1] - 0.5, 0.0, h_1x - 1.0)
            raw_h = map_coordinates(hm_1x, [ry, rx], order=1, mode="nearest")
            if float(np.percentile(raw_h, 15)) >= 0.42:
                fp = BezierPath(span_segs[0].ctrl[0].copy(), span_segs, False).sample(step=0.40)
                fx = np.clip(fp[:, 0] - 0.5, 0.0, w_1x - 1.0)
                fy = np.clip(fp[:, 1] - 0.5, 0.0, h_1x - 1.0)
                fit_h = map_coordinates(hm_1x, [fy, fx], order=1, mode="nearest")
                if float(np.min(fit_h)) < min(0.36, float(np.min(raw_h)) - 0.08):
                    tight_span = _taubin_fair_open(raw_span, locked_mask[a : b + 1], iters=1, lam=0.20, mu=-0.205)
                    span_segs = _fit_g1_smooth_span(tight_span, tol=0.10, line_tol=0.08, min_bspline_span_px=1.2)

        segs_all.extend(span_segs)

    return segs_all


def _hex_luma(hx: str) -> float:
    s = hx.lstrip("#")
    if len(s) != 6:
        return 128.0
    r = int(s[0:2], 16)
    g = int(s[2:4], 16)
    b = int(s[4:6], 16)
    return 0.299 * r + 0.587 * g + 0.114 * b


def _compile_ring_smooth_g1(
    raw_pts_1x: np.ndarray,
    v4_corner: np.ndarray,
    w_1x: int,
    h_1x: int,
    *,
    tol: float = 0.34,
    fair_iters: int = 4,
    chord_lp_sigma: float = 5.8,
    v4: DecodedV4Field | None = None,
    is_ink_layer: bool = False,
    is_outer_ring: bool = True,
    touches_bg: bool = False,
    rf_luma: float = 128.0,
    lf_luma: float = 128.0,
    head_ink_valid: bool = True,
) -> tuple[BezierPath | None, bool]:
    """Compile a 1x float closed contour into a G1/C2 Cubic Bézier + exact `L` `BezierPath`."""
    pts = np.asarray(raw_pts_1x, dtype=np.float64)
    if len(pts) > 2 and np.allclose(pts[0], pts[-1], atol=1e-3):
        pts = pts[:-1]
    if len(pts) < 4:
        return None, False

    loop_in = np.vstack([pts, pts[0]])
    s = chord_lengths(loop_in)
    perim = float(s[-1])
    if perim < 1.8:
        return None, False

    n_u = max(8, int(round(perim / 0.50)))
    u_st = np.linspace(0.0, perim, n_u, endpoint=False)
    uni = np.column_stack([np.interp(u_st, s, loop_in[:, 0]), np.interp(u_st, s, loop_in[:, 1])])
    uni[:, 0] = np.clip(uni[:, 0], 0.0, float(w_1x))
    uni[:, 1] = np.clip(uni[:, 1], 0.0, float(h_1x))

    corners = _detect_true_c0_corners_ring(uni, v4_corner, w_1x, h_1x)
    g1_pts: list[int] = []
    if v4 is not None and perim >= 24.0:
        g1_pts = _detect_g1_transitions(uni, v4.g1, v4.kappa_mag, w_1x, h_1x, corners, is_closed=True)
        if not corners and len(g1_pts) < 2:
            g1_pts = []

    if perim >= 24.0:
        all_brks = sorted(set(corners) | set(g1_pts))
        m_b = len(all_brks)
        if m_b >= 2:
            drop_brk = np.zeros(n_u, dtype=bool)
            for k in range(m_b):
                ia = all_brks[k]
                ib = all_brks[(k + 1) % m_b]
                span_px = float((ib - ia + n_u) % n_u) * (perim / float(n_u))
                if span_px <= 10.0:
                    ca = float(_sample_bilinear(v4_corner, w_1x, h_1x, uni[ia, 0] - 0.5, uni[ia, 1] - 0.5)) if v4_corner is not None else 0.0
                    cb = float(_sample_bilinear(v4_corner, w_1x, h_1x, uni[ib, 0] - 0.5, uni[ib, 1] - 0.5)) if v4_corner is not None else 0.0
                    if ca < 0.55:
                        drop_brk[ia] = True
                    if cb < 0.55:
                        drop_brk[ib] = True
                ip = all_brks[(k - 1 + m_b) % m_b]
                inxt = all_brks[(k + 2) % m_b]
                sp_in = float((ia - ip + n_u) % n_u) * (perim / float(n_u))
                sp_out = float((inxt - ib + n_u) % n_u) * (perim / float(n_u))
                if sp_in >= 4.0 and sp_out >= 4.0 and span_px <= 28.0:
                    ka = min(12, max(3, (ia - ip + n_u) % n_u))
                    kb = min(12, max(3, (inxt - ib + n_u) % n_u))
                    d_in = uni[ia] - uni[(ia - ka) % n_u]
                    d_out = uni[(ib + kb) % n_u] - uni[ib]
                    v_in = d_in / max(float(np.hypot(d_in[0], d_in[1])), 1e-9)
                    v_out = d_out / max(float(np.hypot(d_out[0], d_out[1])), 1e-9)
                    d_mid = uni[ib] - uni[ia]
                    l_mid = float(np.hypot(d_mid[0], d_mid[1]))
                    if l_mid > 1e-4 and float(np.dot(v_in, v_out)) > 0.35 and float(np.dot(v_in, d_mid / l_mid)) < -0.35:
                        perp_dist = abs(float(d_mid[0] * (-v_in[1]) + d_mid[1] * v_in[0]))
                        if perp_dist <= 10.0:
                            drop_brk[ia] = True
                            drop_brk[ib] = True
                            seg_n = (ib - ia + n_u) % n_u
                            p_s, p_e = uni[ia].copy(), uni[ib].copy()
                            for s_i in range(1, seg_n):
                                t = float(s_i) / float(max(seg_n, 1))
                                uni[(ia + s_i) % n_u] = p_s + t * (p_e - p_s)
            corners = [c for c in corners if not drop_brk[c]]
            g1_pts = [g for g in g1_pts if not drop_brk[g]]

    locked = np.zeros(len(uni), dtype=bool)
    if corners:
        locked[corners] = True
    if g1_pts:
        locked[g1_pts] = True
    on_frame = (
        (uni[:, 0] <= 0.15) | (uni[:, 0] >= w_1x - 0.15)
        | (uni[:, 1] <= 0.15) | (uni[:, 1] >= h_1x - 0.15)
    )
    locked |= on_frame

    uni_proj, snapped = _project_samples_onto_v4_crest(
        uni, locked, v4, w_1x, h_1x,
        is_closed=True, is_ink_layer=is_ink_layer, is_outer_ring=is_outer_ring,
        touches_bg=touches_bg, rf_luma=rf_luma, lf_luma=lf_luma, head_ink_valid=head_ink_valid,
    )
    if is_ink_layer and perim >= 24.0 and n_u >= 48:
        for _ in range(2):
            i = 0
            while i < n_u:
                if locked[i]:
                    i += 2
                    continue
                p_i = uni_proj[i]
                dv_in = p_i - uni_proj[(i - 8) % n_u]
                v_in = dv_in / max(float(np.hypot(dv_in[0], dv_in[1])), 1e-9)
                best_j = -1
                max_d = min(36, n_u // 4)
                for d_len in range(4, max_d + 1, 2):
                    j = (i + d_len) % n_u
                    if locked[j]:
                        break
                    p_j = uni_proj[j]
                    d_mid = p_j - p_i
                    l_mid = float(np.hypot(d_mid[0], d_mid[1]))
                    if l_mid < 0.8:
                        continue
                    if float(np.dot(v_in, d_mid / l_mid)) >= -0.40:
                        continue
                    dv_out = uni_proj[(j + 8) % n_u] - p_j
                    v_out = dv_out / max(float(np.hypot(dv_out[0], dv_out[1])), 1e-9)
                    if float(np.dot(v_in, v_out)) <= 0.55:
                        continue
                    perp_dist = abs(float(d_mid[0] * (-v_in[1]) + d_mid[1] * v_in[0]))
                    if perp_dist <= 10.0:
                        best_j = j
                if best_j >= 0:
                    seg_n = (best_j - i) % n_u
                    p_s, p_e = uni_proj[i].copy(), uni_proj[best_j].copy()
                    for s_i in range(1, seg_n):
                        t = float(s_i) / float(max(seg_n, 1))
                        uni_proj[(i + s_i) % n_u] = p_s + t * (p_e - p_s)
                    i += seg_n + 2
                else:
                    i += 2
    faired = _taubin_fair_closed(uni_proj, locked, iters=fair_iters)
    km_map = v4.kappa_mag if v4 is not None else None
    if is_ink_layer and n_u >= 48:
        k1 = min(8, n_u // 6)
        k2 = min(16, n_u // 3)
        for _ in range(2):
            next_f = faired.copy()
            for i in range(n_u):
                if locked[i]:
                    continue
                if any(locked[(i + d) % n_u] for d in range(-k1, k1 + 1)):
                    continue
                a1, b1 = faired[(i - k1) % n_u], faired[(i + k1) % n_u]
                a2, b2 = faired[(i - k2) % n_u], faired[(i + k2) % n_u]
                vl = a1 - a2
                vr = b2 - b1
                cs = float(np.dot(vl, vr)) / max(float(np.hypot(vl[0], vl[1]) * np.hypot(vr[0], vr[1])), 1e-6)
                if cs < 0.70:
                    continue
                m1 = 0.5 * (a1 + b1)
                m2 = 0.5 * (a2 + b2)
                m_exp = (4.0 * m1 - m2) / 3.0
                dev = float(np.hypot(faired[i, 0] - m_exp[0], faired[i, 1] - m_exp[1]))
                if 0.30 <= dev <= 4.5:
                    next_f[i] = 0.15 * faired[i] + 0.85 * m_exp
            faired = next_f
        faired = _taubin_fair_closed(faired, locked, iters=4)
    elif not corners and not g1_pts:
        faired = _chord_state_lowpass_closed(faired, locked, sigma_samples=chord_lp_sigma, v4_kappa_mag=km_map, w_1x=w_1x, h_1x=h_1x)

    if not corners and not g1_pts:
        analytic = fit_closed_circle_or_ellipse(faired, tol=max(tol, 0.32))
        if analytic is not None:
            return BezierPath(analytic[0][0], [BezierSegment("C", c) for c in analytic], True), snapped

        n = len(faired)
        k_arm = max(2, min(6, n // 6))
        v_prev = faired - np.roll(faired, k_arm, axis=0)
        v_next = np.roll(faired, -k_arm, axis=0) - faired
        denom = np.maximum(np.hypot(v_prev[:, 0], v_prev[:, 1]) * np.hypot(v_next[:, 0], v_next[:, 1]), 1e-9)
        cos_b = np.clip((v_prev * v_next).sum(axis=1) / denom, -1.0, 1.0)
        seam_idx = int(np.argmax(cos_b))
        rolled = np.roll(faired, -seam_idx, axis=0)
        k_t = max(1, min(4, n // 8))
        seam_tan = unit(rolled[k_t] - rolled[-k_t])
        if n <= 24:
            mid = n // 2
            mid_tan = unit(rolled[min(n - 1, mid + k_t)] - rolled[max(0, mid - k_t)])
            s1 = _fit_g1_smooth_span(rolled[: mid + 1], tol=tol, t1_override=seam_tan, t2_override=-mid_tan)
            s2 = _fit_g1_smooth_span(np.vstack([rolled[mid:], rolled[0]]), tol=tol, t1_override=mid_tan, t2_override=-seam_tan)
            return BezierPath(rolled[0], s1 + s2, True), snapped

        loop_f = np.vstack([rolled, rolled[0]])
        segs = _fit_g1_smooth_span(loop_f, tol=tol, t1_override=seam_tan, t2_override=-seam_tan)
        return BezierPath(loop_f[0], segs, True), snapped

    all_brks = sorted([(idx, "c0") for idx in corners] + [(idx, "g1") for idx in g1_pts], key=lambda t: t[0])
    first_idx, first_kind = all_brks[0]
    rolled = np.roll(faired, -first_idx, axis=0)
    raw_rolled = np.roll(uni_proj, -first_idx, axis=0)
    locked_r = np.roll(locked, -first_idx)
    rel_brks = [(idx - first_idx, kd) for idx, kd in all_brks] + [(len(faired), first_kind)]
    loop_f = np.vstack([rolled, rolled[0]])
    loop_raw = np.vstack([raw_rolled, raw_rolled[0]])
    loop_lk = np.append(locked_r, locked_r[0])

    segs_all = _compile_breakpoint_spans(
        loop_f, loop_lk, rel_brks, v4, w_1x, h_1x,
        is_closed=True, tol=tol, chord_lp_sigma=chord_lp_sigma, raw_ref_pts=loop_raw,
    )
    if not segs_all:
        return None, False
    segs_all[0].ctrl[0] = loop_f[0].copy()
    segs_all[-1].ctrl[-1] = loop_f[0].copy()
    return BezierPath(loop_f[0], segs_all, True), snapped


def _smooth_local_chord_bumps_1x(
    pts_1x: np.ndarray,
    v4_corner: np.ndarray,
    w_1x: int,
    h_1x: int,
) -> np.ndarray:
    """Suppress localized 3-6px lateral bumps on smooth closed contours using 4th-order arc prediction,
    leaving sharp corners and genuine curved arcs untouched.
    """
    n = len(pts_1x)
    if n < 48:
        return pts_1x
    out = pts_1x.copy()
    k1 = 8
    k2 = 16
    idx = np.arange(n)
    a1 = pts_1x[(idx - k1) % n]
    b1 = pts_1x[(idx + k1) % n]
    a2 = pts_1x[(idx - k2) % n]
    b2 = pts_1x[(idx + k2) % n]

    v_l = a1 - a2
    v_r = b2 - b1
    nl = np.maximum(np.hypot(v_l[:, 0], v_l[:, 1]), 1e-6)
    nr = np.maximum(np.hypot(v_r[:, 0], v_r[:, 1]), 1e-6)
    cos_outer = (v_l[:, 0] * v_r[:, 0] + v_l[:, 1] * v_r[:, 1]) / (nl * nr)

    m1 = 0.5 * (a1 + b1)
    m2 = 0.5 * (a2 + b2)
    m_exp = (4.0 * m1 - m2) / 3.0
    dev = np.hypot(pts_1x[:, 0] - m_exp[:, 0], pts_1x[:, 1] - m_exp[:, 1])

    cx = np.clip(np.rint(pts_1x[:, 0] - 0.5).astype(np.intp), 0, v4_corner.shape[1] - 1)
    cy = np.clip(np.rint(pts_1x[:, 1] - 0.5).astype(np.intp), 0, v4_corner.shape[0] - 1)
    is_c = v4_corner[cy, cx] >= 0.30

    bump = (~is_c) & (cos_outer >= 0.72) & (dev >= 0.42) & (dev <= 3.8)
    if np.any(bump):
        out[bump] = 0.15 * pts_1x[bump] + 0.85 * m_exp[bump]
        out[:, 0] = np.clip(out[:, 0], 0.0, float(w_1x))
        out[:, 1] = np.clip(out[:, 1], 0.0, float(h_1x))
    return out


def _extract_component_bezier_shapes(
    field_sub: np.ndarray,
    x0_2x: int,
    y0_2x: int,
    v4_corner: np.ndarray,
    w_1x: int,
    h_1x: int,
    *,
    level: float = 0.50,
    min_outer_area_1x: float = 1.6,
    min_hole_area_1x: float = 4.5,
    tol: float = 0.34,
    fair_iters: int = 4,
    ink_hole_check_sub: np.ndarray | None = None,
    v4: DecodedV4Field | None = None,
    head_ink_valid: bool = True,
    use_cpp: bool = True,
) -> tuple[list[tuple[BezierPath, list[BezierPath], float]], int]:
    """Extract sub-pixel iso-contours at `level` from `field_sub` (`2x` patch) and compile outer+holes."""
    pad_f = np.pad(field_sub.astype(np.float32), 1, mode="constant", constant_values=0.0)
    raw_cnts = find_contours(pad_f, level)
    if not raw_cnts:
        return [], 0

    rings: list[tuple[np.ndarray, float]] = []
    off_xy = np.array([x0_2x, y0_2x], dtype=np.float64)
    for cnt in raw_cnts:
        if len(cnt) < 4:
            continue
        pts_1x = (cnt[:, ::-1] - 0.5 + off_xy) * 0.5
        pts_1x[:, 0] = np.clip(pts_1x[:, 0], 0.0, float(w_1x))
        pts_1x[:, 1] = np.clip(pts_1x[:, 1], 0.0, float(h_1x))
        area = _shoelace_area(pts_1x)
        if area >= min(min_outer_area_1x, min_hole_area_1x, 0.75):
            rings.append((pts_1x, area))

    if not rings:
        return [], 0

    rings.sort(key=lambda item: -item[1])
    n_r = len(rings)

    if use_cpp and os.environ.get("LBVEC_USE_CPP", "1") != "0":
        solid_skip = np.zeros(n_r, dtype=np.uint8)
        if ink_hole_check_sub is not None:
            mh, mw = ink_hole_check_sub.shape
            for i in range(n_r):
                if min_hole_area_1x <= rings[i][1] < 2.5:
                    hr_2x = np.rint(rings[i][0] * 2.0 - off_xy).astype(np.int32)
                    hm = np.zeros((mh, mw), dtype=np.uint8)
                    cv2.fillPoly(hm, [np.clip(hr_2x, [0, 0], [mw - 1, mh - 1])], 1)
                    if np.any(hm > 0) and float(np.min(ink_hole_check_sub[hm > 0])) >= 0.44:
                        solid_skip[i] = 1
        return compile_component_rings_cpp(
            rings, solid_skip, v4_corner, w_1x, h_1x,
            min_outer_area_1x=min_outer_area_1x, min_hole_area_1x=min_hole_area_1x,
            tol=tol, fair_iters=fair_iters, v4=v4, head_ink_valid=head_ink_valid,
        )
    parent = [-1] * n_r
    depth = [0] * n_r
    for i in range(n_r):
        ri_pts = rings[i][0]
        m_len = len(ri_pts)
        probes = (ri_pts[0], ri_pts[m_len // 3], ri_pts[(2 * m_len) // 3])
        for j in range(i - 1, -1, -1):
            rj_pts = rings[j][0]
            votes = int(_point_in_ring(probes[0], rj_pts)) + int(_point_in_ring(probes[1], rj_pts)) + int(_point_in_ring(probes[2], rj_pts))
            if votes >= 2:
                parent[i] = j
                depth[i] = depth[j] + 1
                break

    holes_by_outer: dict[int, list[np.ndarray]] = {}
    for i in range(n_r):
        if depth[i] % 2 == 1 and parent[i] >= 0:
            if rings[i][1] < min_hole_area_1x:
                continue
            if ink_hole_check_sub is not None and rings[i][1] < 2.5:
                hr_2x = np.rint(rings[i][0] * 2.0 - off_xy).astype(np.int32)
                mh, mw = ink_hole_check_sub.shape
                hm = np.zeros((mh, mw), dtype=np.uint8)
                cv2.fillPoly(hm, [np.clip(hr_2x, [0, 0], [mw - 1, mh - 1])], 1)
                if np.any(hm > 0) and float(np.min(ink_hole_check_sub[hm > 0])) >= 0.44:
                    continue
            holes_by_outer.setdefault(parent[i], []).append(rings[i][0])

    results: list[tuple[BezierPath, list[BezierPath], float]] = []
    n_snapped = 0
    for i in range(n_r):
        if depth[i] % 2 != 0 or rings[i][1] < min_outer_area_1x:
            continue
        outer_bp, sn_o = _compile_ring_smooth_g1(
            rings[i][0], v4_corner, w_1x, h_1x,
            tol=tol, fair_iters=fair_iters, v4=v4, is_ink_layer=True, is_outer_ring=True,
            head_ink_valid=head_ink_valid,
        )
        if outer_bp is None:
            continue
        if sn_o:
            n_snapped += 1
        hole_bps: list[BezierPath] = []
        for h_pts in holes_by_outer.get(i, ()):
            h_bp, sn_h = _compile_ring_smooth_g1(
                h_pts, v4_corner, w_1x, h_1x,
                tol=tol, fair_iters=fair_iters, v4=v4, is_ink_layer=True, is_outer_ring=False,
                head_ink_valid=head_ink_valid,
            )
            if h_bp is not None:
                hole_bps.append(h_bp)
                if sn_h:
                    n_snapped += 1
        results.append((outer_bp, hole_bps, rings[i][1]))
    return results, n_snapped


def _fit_shared_open_chain(
    pts_1x: np.ndarray,
    v4_corner: np.ndarray,
    w_1x: int,
    h_1x: int,
    tol: float,
    hm_1x: np.ndarray | None = None,
    *,
    v4: DecodedV4Field | None = None,
    touches_bg: bool = False,
    rf_luma: float = 128.0,
    lf_luma: float = 128.0,
    head_ink_valid: bool = True,
) -> tuple[list[BezierSegment], bool]:
    """Fit an open boundary chain (`pts_1x[0] -> pts_1x[-1]`) ONCE with exact locked junction endpoints."""
    p_start = pts_1x[0].copy()
    p_end = pts_1x[-1].copy()

    eps = 1e-4
    on_left = bool(np.all(pts_1x[:, 0] <= eps))
    on_right = bool(np.all(pts_1x[:, 0] >= w_1x - eps))
    on_top = bool(np.all(pts_1x[:, 1] <= eps))
    on_bot = bool(np.all(pts_1x[:, 1] >= h_1x - eps))
    if (on_left or on_right or on_top or on_bot) and not np.allclose(p_start, p_end, atol=1e-5):
        return [BezierSegment("L", np.array([p_start, p_end], dtype=float))], False

    s = chord_lengths(pts_1x)
    arc = float(s[-1])
    is_teardrop = bool(np.allclose(p_start, p_end, atol=1e-4))

    if (not is_teardrop) and arc <= 1.35:
        c_lin = np.array([
            p_start,
            (2.0 * p_start + p_end) / 3.0,
            (p_start + 2.0 * p_end) / 3.0,
            p_end,
        ], dtype=float)
        return [BezierSegment("C", c_lin)], False

    n_u = max(5, int(round(arc / 0.50)) + 1)
    u_st = np.linspace(0.0, arc, n_u)
    uni = np.column_stack([np.interp(u_st, s, pts_1x[:, 0]), np.interp(u_st, s, pts_1x[:, 1])])
    uni[0] = p_start
    uni[-1] = p_end
    uni[:, 0] = np.clip(uni[:, 0], 0.0, float(w_1x))
    uni[:, 1] = np.clip(uni[:, 1], 0.0, float(h_1x))

    on_frame = (
        (uni[:, 0] <= 0.05) | (uni[:, 0] >= w_1x - 0.05)
        | (uni[:, 1] <= 0.05) | (uni[:, 1] >= h_1x - 0.05)
    )
    pre_lk = on_frame.copy()
    pre_lk[0] = True
    pre_lk[-1] = True
    uni_pre = _taubin_fair_open(uni, pre_lk, iters=1, lam=0.24, mu=-0.246)
    corners = _detect_true_c0_corners_open(uni_pre, v4_corner, w_1x, h_1x)
    g1_pts: list[int] = []
    if v4 is not None and arc >= 16.0:
        g1_pts = _detect_g1_transitions(uni_pre, v4.g1, v4.kappa_mag, w_1x, h_1x, corners, is_closed=False)

    locked = pre_lk.copy()
    if corners:
        locked[corners] = True
    if g1_pts:
        locked[g1_pts] = True

    uni_proj, snapped = _project_samples_onto_v4_crest(
        uni, locked, v4, w_1x, h_1x,
        is_closed=False, is_ink_layer=False, touches_bg=touches_bg,
        rf_luma=rf_luma, lf_luma=lf_luma, head_ink_valid=head_ink_valid,
    )
    # Pure trajectory-direction double-corner & parallel-offset oscillation smoother (Python parity)
    try:
        osc_span = max(0.0, min(30.0, float(os.environ.get("LBVEC_OSC_SPAN_PX", "10.0"))))
    except ValueError:
        osc_span = 10.0
    osc_burst_cap = max(osc_span * 2.4, osc_span + 4.0)
    osc_par_cap = max(osc_span * 2.8, osc_span + 6.0)
    n_op = len(uni_proj)
    step_op = arc / float(max(n_op - 1, 1))
    if osc_span > 0.05 and n_op >= 16 and arc >= 12.0:
        arm_op = 5
        d_prev = uni_proj[arm_op : n_op - arm_op] - uni_proj[: n_op - 2 * arm_op]
        d_next = uni_proj[2 * arm_op :] - uni_proj[arm_op : n_op - arm_op]
        va_n = d_prev / np.maximum(np.hypot(d_prev[:, 0], d_prev[:, 1])[:, None], 1e-9)
        vb_n = d_next / np.maximum(np.hypot(d_next[:, 0], d_next[:, 1])[:, None], 1e-9)
        t_deg = np.zeros(n_op, dtype=np.float64)
        t_sgn = np.zeros(n_op, dtype=np.float64)
        t_deg[arm_op : n_op - arm_op] = np.degrees(np.arccos(np.clip(np.sum(va_n * vb_n, axis=1), -1.0, 1.0)))
        t_sgn[arm_op : n_op - arm_op] = np.sign(va_n[:, 0] * vb_n[:, 1] - va_n[:, 1] * vb_n[:, 0])
        bends_raw = [
            i for i in range(arm_op, n_op - arm_op)
            if t_deg[i] >= 26.0 and t_deg[i] >= float(np.max(t_deg[max(arm_op, i - 3) : min(n_op - arm_op, i + 4)]))
        ]
        bends_raw.extend(c for c in corners if arm_op <= c < n_op - arm_op)
        bends_raw.extend(g for g in g1_pts if arm_op <= g < n_op - arm_op)
        bends_raw.sort()
        ubends: list[int] = []
        for b in bends_raw:
            if not ubends or b - ubends[-1] > 2:
                ubends.append(b)
        if len(ubends) >= 2:
            drop_op = np.zeros(n_op, dtype=bool)
            k_b = 0
            m_b = len(ubends)
            while k_b + 1 < m_b:
                ia, ib = ubends[k_b], ubends[k_b + 1]
                sp_px = float(ib - ia) * step_op
                did_smooth = False
                if sp_px <= osc_span:
                    end_k = k_b + 1
                    has_flip = (t_sgn[ia] * t_sgn[ib]) < 0.0
                    while (
                        end_k + 1 < m_b
                        and float(ubends[end_k + 1] - ubends[end_k]) * step_op <= osc_span
                        and float(ubends[end_k + 1] - ia) * step_op <= osc_burst_cap
                    ):
                        if (t_sgn[ubends[end_k]] * t_sgn[ubends[end_k + 1]]) < 0.0:
                            has_flip = True
                        end_k += 1
                    ib = ubends[end_k]
                    burst_px = float(ib - ia) * step_op
                    if has_flip:
                        s_i, e_i = max(1, ia - 4), min(n_op - 2, ib + 4)
                        v_in = unit(uni_proj[s_i] - uni_proj[max(0, s_i - max(2, min(10, s_i)))])
                        v_out = unit(uni_proj[min(n_op - 1, e_i + max(2, min(10, (n_op - 1) - e_i)))] - uni_proj[e_i])
                        ch_dir = unit(uni_proj[e_i] - uni_proj[s_i])
                        d_rel_b = uni_proj[s_i : e_i + 1] - uni_proj[s_i]
                        max_p_b = float(np.max(np.abs(d_rel_b[:, 0] * (-ch_dir[1]) + d_rel_b[:, 1] * ch_dir[0])))
                        if float(np.dot(v_in, v_out)) >= 0.35 and max_p_b <= 2.2:
                            drop_op[s_i : e_i + 1] = True
                            p0_h, p1_h = uni_proj[s_i].copy(), uni_proj[e_i].copy()
                            hl = max(0.5, float(np.hypot(*(p1_h - p0_h))) * 0.35)
                            u_h = np.linspace(0.0, 1.0, e_i - s_i + 1)[1:-1, None]
                            u2, u3 = u_h * u_h, u_h * u_h * u_h
                            uni_proj[s_i + 1 : e_i] = (
                                (2 * u3 - 3 * u2 + 1) * p0_h + (u3 - 2 * u2 + u_h) * (hl * v_in)
                                + (-2 * u3 + 3 * u2) * p1_h + (u3 - u2) * (hl * v_out)
                            )
                            locked[s_i + 1 : e_i] = False
                            k_b = end_k + 1
                            did_smooth = True
                    if (not did_smooth) and burst_px <= osc_span:
                        s_i, e_i = max(1, ia - 3), min(n_op - 2, ib + 3)
                        if e_i - s_i >= 4:
                            drop_op[ia : ib + 1] = True
                            locked[ia : ib + 1] = False
                            for _it in range(3):
                                for w_t in (0.30, -0.30):
                                    sub = uni_proj[s_i : e_i + 1].copy()
                                    avg = 0.5 * (sub[:-2] + sub[2:])
                                    upd = sub[1:-1] + w_t * (avg - sub[1:-1])
                                    keep_f = on_frame[s_i + 1 : e_i]
                                    uni_proj[s_i + 1 : e_i] = np.where(keep_f[:, None], sub[1:-1], upd)
                            k_b = end_k + 1
                            did_smooth = True
                if (not did_smooth) and sp_px <= osc_par_cap and (t_sgn[ia] * t_sgn[ib]) < 0.0:
                    s_i, e_i = max(1, ia - 3), min(n_op - 2, ib + 3)
                    if float(s_i) * step_op >= 3.0 and float((n_op - 1) - e_i) * step_op >= 3.0:
                        ka_o, kb_o = min(12, max(4, s_i)), min(12, max(4, (n_op - 1) - e_i))
                        v_in = unit(uni_proj[s_i] - uni_proj[s_i - ka_o])
                        v_out = unit(uni_proj[e_i + kb_o] - uni_proj[e_i])
                        if float(np.dot(v_in, v_out)) >= 0.45:
                            v_avg = unit(v_in + v_out)
                            d_rel = uni_proj[ia : ib + 1] - uni_proj[s_i]
                            max_perp = float(np.max(np.abs(d_rel[:, 0] * (-v_avg[1]) + d_rel[:, 1] * v_avg[0])))
                            if max_perp <= 2.2:
                                drop_op[s_i : e_i + 1] = True
                                p0_h, p1_h = uni_proj[s_i].copy(), uni_proj[e_i].copy()
                                hl = max(0.5, float(np.hypot(*(p1_h - p0_h))) * 0.35)
                                u_h = np.linspace(0.0, 1.0, e_i - s_i + 1)[1:-1, None]
                                u2, u3 = u_h * u_h, u_h * u_h * u_h
                                uni_proj[s_i + 1 : e_i] = (
                                    (2 * u3 - 3 * u2 + 1) * p0_h + (u3 - 2 * u2 + u_h) * (hl * v_in)
                                    + (-2 * u3 + 3 * u2) * p1_h + (u3 - u2) * (hl * v_out)
                                )
                                locked[s_i + 1 : e_i] = False
                                k_b += 2
                                did_smooth = True
                if not did_smooth:
                    k_b += 1
            corners = [c for c in corners if not drop_op[c]]
            g1_pts = [g for g in g1_pts if not drop_op[g]]
            locked[1 : n_op - 1] &= ~drop_op[1 : n_op - 1]
    faired = _taubin_fair_open(uni_proj, locked, iters=4)
    faired[0] = p_start
    faired[-1] = p_end

    tol_c = min(tol, 0.22)
    km_map = v4.kappa_mag if v4 is not None else None
    if is_teardrop and not corners and not g1_pts:
        faired = _chord_state_lowpass_open(faired, locked, sigma_samples=2.6, max_disp=0.14, v4_kappa_mag=km_map, w_1x=w_1x, h_1x=h_1x)
        mid = len(faired) // 2
        k_t = max(1, min(3, len(faired) // 8))
        mid_tan = unit(faired[min(len(faired) - 1, mid + k_t)] - faired[max(0, mid - k_t)])
        s1 = _fit_g1_smooth_span(faired[: mid + 1], tol=tol_c, line_tol=-1.0, t2_override=-mid_tan, min_bspline_span_px=1.6)
        s2 = _fit_g1_smooth_span(faired[mid:], tol=tol_c, line_tol=-1.0, t1_override=mid_tan, min_bspline_span_px=1.6)
        segs = s1 + s2
    else:
        inner_brks = sorted([(idx, "c0") for idx in corners] + [(idx, "g1") for idx in g1_pts], key=lambda t: t[0])
        brks = [(0, "c0")] + inner_brks + [(len(faired) - 1, "c0")]
        segs = _compile_breakpoint_spans(
            faired, locked, brks, v4, w_1x, h_1x,
            is_closed=False, tol=tol_c, chord_lp_sigma=2.6, max_lp_disp=0.14,
            min_bspline_span_px=1.6, hm_1x=hm_1x, raw_ref_pts=uni_proj,
        )

    if segs:
        segs[0].ctrl[0] = p_start.copy()
        segs[-1].ctrl[-1] = p_end.copy()
    return segs, snapped


def _compile_disjoint_planar_color_shapes(
    planar_reg: np.ndarray,
    reg_hexes: list[str],
    v4_corner: np.ndarray,
    w_1x: int,
    h_1x: int,
    *,
    tol: float = 0.28,
    hm_1x: np.ndarray | None = None,
    v4: DecodedV4Field | None = None,
    bg_luma: float = 255.0,
    head_ink_valid: bool = True,
    use_cpp: bool = True,
) -> tuple[list[LayeredShapeRecord], int]:
    """Compile a single-valued `2x` planar label map (`-1` = bg, `0..R-1` = fg blocks) into
    strictly zero-overlap, edge-flush `LayeredShapeRecord`s via a shared half-edge boundary graph."""
    h2, w2 = planar_reg.shape
    n_reg = len(reg_hexes)
    if n_reg <= 0 or not np.any(planar_reg >= 0):
        return [], 0

    if use_cpp and os.environ.get("LBVEC_USE_CPP", "1") != "0":
        reg_lumas_cpp = [_hex_luma(hx) for hx in reg_hexes]
        raw_shapes, n_snapped_cpp = compile_planar_color_shapes_cpp(
            planar_reg, reg_lumas_cpp, bg_luma, v4_corner, w_1x, h_1x,
            tol=tol, hm_1x=hm_1x, v4=v4, head_ink_valid=head_ink_valid,
        )
        out_recs = [
            LayeredShapeRecord(
                shape_id="",
                layer="color",
                fill_hex=reg_hexes[f_id],
                outer_path=o_bp,
                hole_paths=h_bps,
                area_px=round(net_area, 3),
            )
            for f_id, net_area, o_bp, h_bps in raw_shapes
        ]
        return out_recs, n_snapped_cpp

    stride = w2 + 1
    pad = np.pad(planar_reg, 1, mode="constant", constant_values=-1)

    ys_h, xs_h = np.where(pad[:-1, 1:-1] != pad[1:, 1:-1])
    u_h = ys_h * stride + xs_h
    v_h = ys_h * stride + (xs_h + 1)
    r_h = pad[ys_h + 1, xs_h + 1]
    l_h = pad[ys_h, xs_h + 1]

    ys_v, xs_v = np.where(pad[1:-1, :-1] != pad[1:-1, 1:])
    u_v = ys_v * stride + xs_v
    v_v = (ys_v + 1) * stride + xs_v
    r_v = pad[ys_v + 1, xs_v]
    l_v = pad[ys_v + 1, xs_v + 1]

    u_all = np.concatenate([u_h, u_v]).astype(np.int32)
    v_all = np.concatenate([v_h, v_v]).astype(np.int32)
    r_all = np.concatenate([r_h, r_v]).astype(np.int32)
    l_all = np.concatenate([l_h, l_v]).astype(np.int32)

    fg_edge = (r_all >= 0) | (l_all >= 0)
    u_all = u_all[fg_edge]
    v_all = v_all[fg_edge]
    r_all = r_all[fg_edge]
    l_all = l_all[fg_edge]
    n_edges = len(u_all)
    if n_edges == 0:
        return [], 0

    n_verts = (h2 + 1) * stride
    deg = np.bincount(np.concatenate([u_all, v_all]), minlength=n_verts)
    is_junc = deg != 2
    for cv in (0, w2, h2 * stride, h2 * stride + w2):
        if deg[cv] > 0:
            is_junc[cv] = True

    vert_adj: dict[int, list[int]] = {}
    u_list = u_all.tolist()
    v_list = v_all.tolist()
    r_list = r_all.tolist()
    l_list = l_all.tolist()
    for ei in range(n_edges):
        uu, vv = u_list[ei], v_list[ei]
        vert_adj.setdefault(uu, []).append(ei)
        vert_adj.setdefault(vv, []).append(ei)

    used_e = bytearray(n_edges)
    chains: list[tuple[list[int], int, int, bool]] = []

    junc_vids = np.flatnonzero(is_junc & (deg > 0)).tolist()
    for jv in junc_vids:
        for e0 in vert_adj.get(jv, ()):
            if used_e[e0]:
                continue
            used_e[e0] = 1
            if u_list[e0] == jv:
                nxt = v_list[e0]
                rf, lf = r_list[e0], l_list[e0]
            else:
                nxt = u_list[e0]
                rf, lf = l_list[e0], r_list[e0]
            seq = [jv, nxt]
            cur = nxt
            while not is_junc[cur]:
                inc = vert_adj[cur]
                e_nxt = inc[0] if not used_e[inc[0]] else (inc[1] if len(inc) > 1 and not used_e[inc[1]] else -1)
                if e_nxt < 0:
                    break
                used_e[e_nxt] = 1
                cur = v_list[e_nxt] if u_list[e_nxt] == cur else u_list[e_nxt]
                seq.append(cur)
            chains.append((seq, rf, lf, False))

    for e0 in range(n_edges):
        if used_e[e0]:
            continue
        used_e[e0] = 1
        sv = u_list[e0]
        cur = v_list[e0]
        rf, lf = r_list[e0], l_list[e0]
        seq = [sv, cur]
        while cur != sv:
            inc = vert_adj[cur]
            e_nxt = inc[0] if not used_e[inc[0]] else (inc[1] if len(inc) > 1 and not used_e[inc[1]] else -1)
            if e_nxt < 0:
                break
            used_e[e_nxt] = 1
            cur = v_list[e_nxt] if u_list[e_nxt] == cur else u_list[e_nxt]
            seq.append(cur)
        chains.append((seq, rf, lf, cur == sv))

    junc_xy, pinned_vids = _pin_planar_junctions_subpixel(junc_vids, chains, stride, w_1x, h_1x, v4)
    n_vec_snapped = 0
    reg_lumas = [_hex_luma(hx) for hx in reg_hexes]

    face_hedges: list[list[tuple[int, int, int, int, int, int, list[BezierSegment], bool]]] = [
        [] for _ in range(n_reg)
    ]

    for vids, rf, lf, is_free_loop in chains:
        if len(vids) < 2:
            continue
        arr_v = np.asarray(vids, dtype=np.int32)
        xs_2 = arr_v % stride
        ys_2 = arr_v // stride
        pts_1x = np.column_stack([xs_2, ys_2]).astype(np.float64) * 0.5
        touches_bg = (rf < 0) or (lf < 0)
        rf_lum = reg_lumas[rf] if rf >= 0 else bg_luma
        lf_lum = reg_lumas[lf] if lf >= 0 else bg_luma

        if is_free_loop:
            bp, sn_l = _compile_ring_smooth_g1(
                pts_1x[:-1], v4_corner, w_1x, h_1x,
                tol=tol, fair_iters=5, v4=v4, is_ink_layer=False,
                is_outer_ring=(lf < 0 or rf >= 0), touches_bg=touches_bg,
                rf_luma=rf_lum, lf_luma=lf_lum, head_ink_valid=head_ink_valid,
            )
            if bp is None or not bp.segments:
                continue
            fwd_segs = bp.segments
            if sn_l:
                n_vec_snapped += 1
        else:
            if vids[0] in junc_xy:
                pts_1x[0] = junc_xy[vids[0]]
            if vids[-1] in junc_xy:
                pts_1x[-1] = junc_xy[vids[-1]]
            fwd_segs, sn_c = _fit_shared_open_chain(
                pts_1x, v4_corner, w_1x, h_1x, tol=tol, hm_1x=hm_1x, v4=v4,
                touches_bg=touches_bg, rf_luma=rf_lum, lf_luma=lf_lum,
                head_ink_valid=head_ink_valid,
            )
            if not fwd_segs:
                continue
            if sn_c or (vids[0] in pinned_vids) or (vids[-1] in pinned_vids):
                n_vec_snapped += 1

        rev_segs = [BezierSegment(s.kind, s.ctrl[::-1].copy()) for s in reversed(fwd_segs)]

        out_dx = int(xs_2[1] - xs_2[0])
        out_dy = int(ys_2[1] - ys_2[0])
        in_dx = int(xs_2[-1] - xs_2[-2])
        in_dy = int(ys_2[-1] - ys_2[-2])

        if rf >= 0:
            face_hedges[rf].append((vids[0], vids[-1], out_dx, out_dy, in_dx, in_dy, fwd_segs, is_free_loop))
        if lf >= 0:
            face_hedges[lf].append((vids[-1], vids[0], -in_dx, -in_dy, -out_dx, -out_dy, rev_segs, is_free_loop))

    records_with_area: list[tuple[float, LayeredShapeRecord]] = []
    min_cycle_area = 1.5

    for f_id in range(n_reg):
        hedges = face_hedges[f_id]
        if not hedges:
            continue

        used_h = bytearray(len(hedges))
        out_at: dict[int, list[int]] = {}
        for hi, he in enumerate(hedges):
            if not he[7]:
                out_at.setdefault(he[0], []).append(hi)

        cycles_segs: list[list[BezierSegment]] = []

        for hi, he in enumerate(hedges):
            if he[7]:
                used_h[hi] = 1
                cycles_segs.append(he[6])

        for hi0 in range(len(hedges)):
            if used_h[hi0]:
                continue
            used_h[hi0] = 1
            pending: list[int] = [hi0]
            pos_at_vert: dict[int, int] = {hedges[hi0][0]: 0}
            cur_hi = hi0

            while True:
                _, end_v, _, _, in_dx, in_dy, _, _ = hedges[cur_hi]
                if end_v in pos_at_vert:
                    cut = pos_at_vert[end_v]
                    cyc_ids = pending[cut:]
                    segs_c: list[BezierSegment] = []
                    for cid_h in cyc_ids:
                        segs_c.extend(hedges[cid_h][6])
                    if segs_c:
                        cycles_segs.append(segs_c)
                    del pending[cut:]
                    pos_at_vert = {hedges[idx_p][0]: idx_i for idx_i, idx_p in enumerate(pending)}
                    if not pending:
                        break
                    cur_hi = pending[-1]
                    continue

                cands = [ci for ci in out_at.get(end_v, ()) if not used_h[ci]]
                if not cands:
                    break
                if len(cands) == 1:
                    nxt_hi = cands[0]
                else:
                    best_ang = -1e9
                    nxt_hi = cands[0]
                    for ci in cands:
                        odx, ody = hedges[ci][2], hedges[ci][3]
                        cross = float(in_dx * ody - in_dy * odx)
                        dot = float(in_dx * odx + in_dy * ody)
                        ang = math.atan2(cross, dot)
                        if ang > best_ang:
                            best_ang = ang
                            nxt_hi = ci
                used_h[nxt_hi] = 1
                pos_at_vert[end_v] = len(pending)
                pending.append(nxt_hi)
                cur_hi = nxt_hi

        if not cycles_segs:
            continue

        outers: list[tuple[BezierPath, np.ndarray, float]] = []
        holes: list[tuple[BezierPath, np.ndarray, float]] = []
        for segs_c in cycles_segs:
            bp = BezierPath(segs_c[0].ctrl[0].copy(), segs_c, True)
            samp = bp.sample(step=0.45)
            sa = _signed_area_pts(samp[:-1] if len(samp) > 2 and np.allclose(samp[0], samp[-1]) else samp)
            if sa >= min_cycle_area:
                outers.append((bp, samp, sa))
            elif sa <= -min_cycle_area:
                holes.append((bp, samp, -sa))

        if not outers:
            continue

        outers.sort(key=lambda it: it[2])
        holes_for_outer: dict[int, list[tuple[BezierPath, float]]] = {oi: [] for oi in range(len(outers))}
        for h_bp, h_pts, h_area in holes:
            m_len = len(h_pts)
            probes = (h_pts[0], h_pts[m_len // 3], h_pts[(2 * m_len) // 3])
            assigned_oi = -1
            for oi, (_, o_pts, o_area) in enumerate(outers):
                if o_area <= h_area:
                    continue
                votes = (
                    int(_point_in_ring(probes[0], o_pts))
                    + int(_point_in_ring(probes[1], o_pts))
                    + int(_point_in_ring(probes[2], o_pts))
                )
                if votes >= 2:
                    assigned_oi = oi
                    break
            if assigned_oi < 0:
                assigned_oi = len(outers) - 1
            holes_for_outer[assigned_oi].append((h_bp, h_area))

        hx = reg_hexes[f_id]
        for oi, (o_bp, _, o_area) in enumerate(outers):
            h_list = [it[0] for it in holes_for_outer[oi]]
            net_area = max(0.1, o_area - sum(it[1] for it in holes_for_outer[oi]))
            records_with_area.append((net_area, LayeredShapeRecord(
                shape_id="",
                layer="color",
                fill_hex=hx,
                outer_path=o_bp,
                hole_paths=h_list,
                area_px=round(net_area, 3),
            )))

    records_with_area.sort(key=lambda it: -it[0])
    return [rec for _, rec in records_with_area], n_vec_snapped
